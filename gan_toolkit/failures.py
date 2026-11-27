"""Record a failing numerical update and replay it from its captured inputs and state."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .training import _digest, _json, _resolve_models, _step_inputs, _update_functions


class NonfiniteUpdate(ValueError):
    def __init__(self, key):
        self.key = key
        super().__init__(f"Nonfinite value at {key}")


def _number(value):
    number = float(value)
    # Preserve which nonfinite value occurred while keeping strict JSON.
    return number if math.isfinite(number) else str(number)


class StepDiagnostics:
    def __init__(self, tf):
        self.tf = tf
        self.reset()

    def reset(self):
        self.components = {}
        self.gradients = []
        self.tensorflow_error = None

    @contextmanager
    def check_model_ops(self):
        """A custom layer can check for NaN/Inf before the toolkit receives its output."""
        try:
            yield
        except self.tf.errors.InvalidArgumentError as exc:
            if "CheckNumerics" not in str(exc):
                raise
            self.tensorflow_error = str(exc)
            raise NonfiniteUpdate("tensorflow/CheckNumerics") from exc

    def inspect_update(self, components, variables, gradients):
        self.components = {key: _number(value.numpy()) for key, value in components.items()}
        tf = self.tf
        self.gradients = []
        for variable, grad in zip(variables, gradients):
            norm = None
            if grad is not None:
                values = grad.values if isinstance(grad, tf.IndexedSlices) else grad
                norm = _number(tf.linalg.norm(tf.cast(values, tf.float64)).numpy())
            self.gradients.append(dict(variable=getattr(variable, "path", variable.name), norm=norm))
        for key, value in self.components.items():
            if isinstance(value, str):
                raise NonfiniteUpdate(f"component/{key}")
        for i, entry in enumerate(self.gradients):
            if isinstance(entry["norm"], str):
                raise NonfiniteUpdate(f"gradient/{i}")

    def inspect_state(self, groups):
        for group, variables in groups.items():
            for i, variable in enumerate(variables):
                if self.tf.as_dtype(variable.dtype).is_floating:
                    finite = self.tf.reduce_all(self.tf.math.is_finite(variable))
                    if not bool(finite.numpy()):
                        raise NonfiniteUpdate(f"post_update/{group}/{i}")

    def report(self):
        return dict(components=self.components, gradients=self.gradients, tensorflow_error=self.tensorflow_error)


def _variable_groups(generator, critic, g_opt, c_opt):
    # model.variables includes Keras random seed counters as well as trainable
    # and non-trainable layer weights (e.g. BatchNormalization moving moments).
    return dict(generator=generator.variables, critic=critic.variables,
                generator_optimizer=g_opt.variables, critic_optimizer=c_opt.variables)


class FailureRecorder:
    def __init__(self, tf, output, config, generator, critic, g_opt, c_opt, rng):
        self.tf, self.rng = tf, rng
        self.target = output / "first-failure"
        self.config = config
        self.models = {"generator": generator, "critic": critic}
        self.groups = _variable_groups(generator, critic, g_opt, c_opt)
        self.diagnostics = StepDiagnostics(tf)

    def set_batch(self, epoch, batch, indices, ids, real):
        self.batch = dict(epoch=epoch, batch=batch, dataset_indices=indices.tolist(), image_ids=ids)
        self.real = self.tf.convert_to_tensor(real, dtype=self.tf.float32)

    def wrap(self, critic_update, generator_update):
        def critic_step(real):
            return self.attempt("critic", critic_update, len(real))

        def generator_step(size):
            return self.attempt("generator", generator_update, size)

        return critic_step, generator_step

    def attempt(self, stage, update, size):
        # Capture before the forward pass: it can mutate BN, Dropout or other
        # non-trainable state, even when the optimizer never applies the update.
        tf = self.tf
        snapshot = {f"{group}_{i}": tf.identity(v) for group, vs in self.groups.items() for i, v in enumerate(vs)}
        snapshot["training_rng_state"] = tf.identity(self.rng.state)
        noise, alpha = _step_inputs(self.rng, stage, size, self.config["latent_dim"], self.config["objective"])
        self.diagnostics.reset()
        try:
            with self.diagnostics.check_model_ops():
                result = update(self.real, noise, alpha) if stage == "critic" else update(noise)
                self.diagnostics.inspect_state(self.groups)
        except NonfiniteUpdate as exc:
            if not self.target.exists():
                self.save(stage, exc.key, snapshot, noise, alpha)
            raise ValueError(f"{exc} at epoch {self.batch['epoch']}, batch {self.batch['batch']}, "
                             f"{stage} update. First recorded failure: {self.target}") from exc
        return result

    def save(self, stage, failure, snapshot, noise, alpha):
        with tempfile.TemporaryDirectory(prefix=".failure-", dir=self.target.parent) as directory:
            dest = Path(directory)
            np.savez(dest / "state.npz", **{name: value.numpy() for name, value in snapshot.items()})
            inputs = dict(real=self.real.numpy(), noise=noise.numpy())
            if alpha is not None:
                inputs["alpha"] = alpha.numpy()
            np.savez(dest / "inputs.npz", **inputs)
            schemas = {}
            for name, model in self.models.items():
                try:
                    schemas[name] = json.loads(model.to_json())
                except (TypeError, ValueError, NotImplementedError):
                    # The original Python factory can rebuild subclassed models.
                    schemas[name] = None
            _json(dest / "models.json", schemas)
            meta = dict(format_version=1, stage=stage, failure=failure, **self.batch,
                        tensorflow_version=self.tf.__version__, config=self.config,
                        rng_algorithm=int(self.rng.algorithm), diagnostics=self.diagnostics.report())
            _json(dest / "failure.json", meta)
            dest.rename(self.target)


def _restore(groups, state):
    expected = {f"{group}_{i}" for group, vs in groups.items() for i in range(len(vs))}
    if set(state.files) != expected | {"training_rng_state"}:
        raise ValueError("Model or optimizer variables differ from the recorded failure state.")
    for group, variables in groups.items():
        for i, variable in enumerate(variables):
            array = state[f"{group}_{i}"]
            if tuple(variable.shape) != array.shape or np.dtype(variable.dtype) != array.dtype:
                raise ValueError(f"Incompatible shape or dtype restoring {group} variable {i}.")
            variable.assign(array)


def replay(bundle, *, model_file=None):
    """Re-execute just the recorded update using fresh in-memory model objects."""
    import tensorflow as tf

    bundle = Path(bundle)
    meta = json.loads((bundle / "failure.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != 1 or meta.get("stage") not in {"critic", "generator"}:
        raise ValueError("Unsupported numerical failure bundle.")
    config = meta["config"]
    tf.keras.utils.set_random_seed(config["seed"])
    if model_file:
        if config.get("model_file_sha256") and _digest(model_file) != config["model_file_sha256"]:
            raise ValueError("--model-file differs from the original training factory.")
        height, width, channels = config["image_shape"]
        size = height if height == width else None
        generator, critic, _, _ = _resolve_models(tf, model_file, None, None, "dcgan", size,
                                                  channels, config["latent_dim"])
    else:
        schemas = json.loads((bundle / "models.json").read_text(encoding="utf-8"))
        try:
            generator, critic = [tf.keras.models.model_from_json(json.dumps(schemas[name]))
                                 for name in ("generator", "critic")]
        except (KeyError, TypeError, ValueError, NotImplementedError) as exc:
            raise ValueError("Could not reconstruct model architectures. Supply --definitions for custom layers "
                             "or --model-file for the original trusted factories.") from exc
        if not all(isinstance(m, tf.keras.Model) for m in (generator, critic)):
            raise ValueError("This bundle requires the original trusted Python factories via --model-file.")
    opts = [tf.keras.optimizers.Adam(config["learning_rate"], beta_1=0.5, beta_2=0.999) for _ in range(2)]
    for opt, model in zip(opts, (generator, critic)):
        opt.build(model.trainable_variables)
    groups = _variable_groups(generator, critic, *opts)
    with np.load(bundle / "state.npz", allow_pickle=False) as state:
        _restore(groups, state)
    diagnostics = StepDiagnostics(tf)
    critic_update, generator_update = _update_functions(tf, generator, critic, *opts, config["objective"],
                                                        config["gp_weight"], config["score_reduction"], diagnostics)
    observed = None
    with np.load(bundle / "inputs.npz", allow_pickle=False) as inputs:
        noise = tf.convert_to_tensor(inputs["noise"])
        try:
            with diagnostics.check_model_ops():
                if meta["stage"] == "critic":
                    alpha = tf.convert_to_tensor(inputs["alpha"]) if config["objective"] == "wgan-gp" else None
                    critic_update(tf.convert_to_tensor(inputs["real"]), noise, alpha)
                else:
                    generator_update(noise)
                diagnostics.inspect_state(groups)
        except NonfiniteUpdate as exc:
            observed = exc.key
    return dict(reproduced=observed == meta["failure"], expected_failure=meta["failure"],
                observed_failure=observed, epoch=meta["epoch"], batch=meta["batch"], stage=meta["stage"],
                image_ids=meta["image_ids"], recorded=meta["diagnostics"], replayed=diagnostics.report(),
                recorded_tensorflow_version=meta["tensorflow_version"], tensorflow_version=tf.__version__)


def register(subparsers):
    parser = subparsers.add_parser("replay", help="Replay one saved nonfinite training update")
    parser.add_argument("bundle", type=Path, help="Training run's first-failure directory")
    parser.add_argument("--model-file", type=Path, help="Original trusted Python factories for custom models")
    parser.add_argument("--definitions", type=Path, help="Trusted Python module registering custom Keras layers")
    parser.add_argument("--out", type=Path, help="Write JSON report (default: stdout)")


def run(args):
    from .cli import json_report

    if args.out and (args.out.resolve().is_relative_to(args.bundle.resolve()) or
                     (args.model_file and args.out.resolve() == args.model_file.resolve())):
        raise ValueError("Choose a replay report path outside the captured bundle and distinct from the model file.")
    json_report(replay(args.bundle, model_file=args.model_file), args.out)
