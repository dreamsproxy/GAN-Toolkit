"""Train image GANs with Keras factories or saved .keras models.

The generator takes (batch, latent_dim) and emits NHWC images in [-1, 1].
The critic emits raw scores with a batch axis and higher scores for real data.
For WGAN-GP, use a sample-independent critic (no batch normalization).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from .features import image_paths, load_image_batch
from .models import build_models


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


@contextmanager
def _factory_module(path):
    """Load user-supplied Python code and make its sibling imports available."""
    path = Path(path).resolve()
    name = "_gan_toolkit_factory_" + _digest(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected a Python model definition file, got {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(path.parent))


def _model_shape(model, attr, rank):
    shape = getattr(model, attr, None)
    if shape is None:
        return None
    if isinstance(shape, (dict, list)) or len(shape) != rank:
        raise ValueError(f"{model.name}.{attr} must be one rank-{rank} tensor, got {shape}.")
    return tuple(shape[1:])


def _shape_args(size, channels, latent, module=None):
    default_shape = tuple(getattr(module, "IMG_SHAPE", (64, 64, 3)))
    if len(default_shape) != 3:
        raise ValueError("IMG_SHAPE must be (height, width, channels).")
    return (
        (size or default_shape[0], size or default_shape[1], channels or default_shape[2]),
        latent or getattr(module, "LD", 128),
    )


def _resolve_models(tf, model_file, generator_path, critic_path, template, image_size, channels, latent_dim):
    if (generator_path is None) != (critic_path is None):
        raise ValueError("Supply both generator_path and critic_path.")
    if model_file and generator_path:
        raise ValueError("Choose a model file or a pair of .keras models.")
    image_shape, latent = _shape_args(image_size, channels, latent_dim)
    if model_file:
        with _factory_module(model_file) as module:
            image_shape, latent = _shape_args(image_size, channels, latent_dim, module)
            if callable(getattr(module, "generator", None)) and callable(getattr(module, "critic", None)):
                generator, critic = module.generator(), module.critic()
            elif hasattr(module, "build_models"):
                generator, critic = module.build_models(latent_dim=latent, image_shape=image_shape)
            else:
                build_g = getattr(module, "build_generator", None)
                build_c = getattr(module, "build_critic", None) or getattr(module, "build_discriminator", None)
                if not callable(build_g) or not callable(build_c):
                    raise ValueError("Model file must define generator()/critic(), build_models(), "
                                     "or build_generator()/build_critic().")
                generator = build_g(latent_dim=latent, image_shape=image_shape)
                critic = build_c(image_shape=image_shape)
    elif generator_path:
        generator = tf.keras.models.load_model(generator_path, compile=False)
        critic = tf.keras.models.load_model(critic_path, compile=False)
    else:
        generator, critic = build_models(latent, image_shape, template)
    if not all(isinstance(m, tf.keras.Model) for m in (generator, critic)):
        raise ValueError("Both factories must return tf.keras.Model instances.")

    # Zero-argument factories and saved models own their dimensions. Validate
    # each known generator/critic dimension and fill dynamic axes from defaults.
    g_image = _model_shape(generator, "output_shape", 4) or (None,) * 3
    c_image = _model_shape(critic, "input_shape", 4) or (None,) * 3
    dims = []
    for axis, (g, c, requested) in enumerate(zip(g_image, c_image, (image_size, image_size, channels))):
        known = {int(v) for v in (g, c, requested) if v is not None}
        if len(known) > 1:
            raise ValueError(f"Image dimension {axis} conflicts between generator, critic or explicit settings.")
        dims.append(known.pop() if known else int(image_shape[axis]))
    image_shape = tuple(dims)
    noise_shape = _model_shape(generator, "input_shape", 2)
    if noise_shape and noise_shape[0] is not None:
        if latent_dim is not None and latent_dim != noise_shape[0]:
            raise ValueError("latent_dim disagrees with the generator input shape.")
        latent = int(noise_shape[0])
    if min(*image_shape, latent) <= 0 or image_shape[2] not in (1, 3, 4):
        raise ValueError("Use positive H/W/latent dimensions and one, three or four image channels.")
    sample = generator(tf.zeros((2, latent)), training=False)
    if not tf.is_tensor(sample) or tuple(sample.shape) != (2, *image_shape):
        raise ValueError("The generator must produce one NHWC tensor matching the training images.")
    score = critic(sample, training=False)
    if not tf.is_tensor(score) or score.shape.rank is None or score.shape.rank < 1 or score.shape[0] != 2:
        raise ValueError("The critic must produce one score tensor with the original batch axis.")
    if not sample.dtype.is_floating or not score.dtype.is_floating:
        raise ValueError("Generator images and critic scores must be floating-point tensors.")
    if not generator.trainable_variables or not critic.trainable_variables:
        raise ValueError("Both models must have trainable variables.")
    return generator, critic, image_shape, latent


def _input_files(data_dir):
    root = Path(data_dir)
    paths = image_paths(root)
    manifest = hashlib.sha256()
    for path in paths:
        entry = (path.relative_to(root).as_posix(), _digest(path))
        manifest.update(json.dumps(entry).encode("utf8") + b"\n")
    return paths, manifest.hexdigest()


def _image_batches(paths, image_shape, batch_size, seed, epoch):
    import numpy as np

    mode = {1: "L", 3: "RGB", 4: "RGBA"}[image_shape[2]]
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(paths))
    for start in range(0, len(paths), batch_size):
        indices = order[start:start + batch_size]
        pixels = load_image_batch([paths[index] for index in indices], image_shape[:2], mode=mode)
        yield indices, pixels / 127.5 - 1.0


def _step_inputs(rng, stage, size, latent, objective):
    noise = rng.normal([size, latent])
    alpha = rng.uniform([size, 1, 1, 1]) if stage == "critic" and objective == "wgan-gp" else None
    return noise, alpha


def _update_functions(tf, generator, critic, g_opt, c_opt, objective, gp_weight, reduction, diagnostics=None):
    """Shared update math for compiled training, eager recording and offline replay."""

    def scores(images, training):
        raw = tf.cast(critic(images, training=training), tf.float32)
        flat = tf.reshape(raw, [tf.shape(images)[0], -1])
        return (tf.reduce_sum if reduction == "sum" else tf.reduce_mean)(flat, axis=1)

    def apply(tape, loss, model, optimizer, components):
        # Check before changing optimizer state or trainable variables.
        grads = tape.gradient(loss, model.trainable_variables)
        updates = [(grad, var) for grad, var in zip(grads, model.trainable_variables) if grad is not None]
        if diagnostics is not None:
            diagnostics.inspect_update(components, model.trainable_variables, grads)
        if not updates:
            raise ValueError(f"Loss has no gradients for {model.name}.")
        checks = [tf.debugging.assert_all_finite(loss, f"Nonfinite {model.name} loss")]
        for grad, _ in updates:
            values = grad.values if isinstance(grad, tf.IndexedSlices) else grad
            checks.append(tf.debugging.assert_all_finite(values, f"Nonfinite {model.name} gradient"))
        with tf.control_dependencies(checks):
            optimizer.apply_gradients(updates)

    def critic_step(real, noise, alpha):
        fake = tf.cast(generator(noise, training=False), tf.float32)
        with tf.GradientTape() as tape:
            real_score, fake_score = scores(real, True), scores(fake, True)
            penalty = tf.constant(0.0)
            if objective == "logistic":
                adversarial = tf.reduce_mean(tf.nn.softplus(-real_score) + tf.nn.softplus(fake_score))
            else:
                mixed = real + alpha * (fake - real)
                with tf.GradientTape() as inner:
                    inner.watch(mixed)
                    total = tf.reduce_sum(scores(mixed, True))
                gradient = inner.gradient(total, mixed)
                if gradient is None:
                    raise ValueError("WGAN-GP requires a differentiable critic with respect to input pixels.")
                norm = tf.sqrt(tf.reduce_sum(tf.square(gradient), axis=[1, 2, 3]) + 1e-12)
                penalty = tf.reduce_mean(tf.square(norm - 1.0))
                adversarial = tf.reduce_mean(fake_score - real_score)
            loss = adversarial if objective == "logistic" else adversarial + gp_weight * penalty
            regularization = tf.constant(0.0)
            if critic.losses:
                regularization = tf.add_n([tf.cast(x, loss.dtype) for x in critic.losses])
                loss += regularization
        real_mean, fake_mean = tf.reduce_mean(real_score), tf.reduce_mean(fake_score)
        apply(tape, loss, critic, c_opt, dict(real_score=real_mean, fake_score=fake_mean,
              adversarial=adversarial, gradient_penalty=penalty, regularization=regularization, total=loss))
        return loss, real_mean, fake_mean, penalty

    def generator_step(noise):
        with tf.GradientTape() as tape:
            fake = generator(noise, training=True)
            value = scores(fake, False)
            adversarial = tf.reduce_mean(tf.nn.softplus(-value) if objective == "logistic" else -value)
            loss = adversarial
            regularization = tf.constant(0.0)
            if generator.losses:
                regularization = tf.add_n([tf.cast(x, loss.dtype) for x in generator.losses])
                loss += regularization
        apply(tape, loss, generator, g_opt, dict(adversarial=adversarial, regularization=regularization, total=loss))
        return loss

    return critic_step, generator_step


def _compiled_steps(tf, critic_update, generator_update, rng, image_shape, latent, objective):
    @tf.function(input_signature=[tf.TensorSpec([None, *image_shape], tf.float32)])
    def critic_step(real):
        noise, alpha = _step_inputs(rng, "critic", tf.shape(real)[0], latent, objective)
        return critic_update(real, noise, alpha)

    @tf.function(input_signature=[tf.TensorSpec([], tf.int32)])
    def generator_step(size):
        noise, _ = _step_inputs(rng, "generator", size, latent, objective)
        return generator_update(noise)

    return critic_step, generator_step


def _json(path, data):
    stage = path.with_name(path.name + ".tmp")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    stage.replace(path)


@contextmanager
def _run_lock(output):
    """Only one trainer may write to a run. OS locks release on process exit."""
    with (output / ".train.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0, os.SEEK_END)
                if lock.tell() == 0:
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another process has locked training directory {output}.") from error
        yield


def _export_epoch(output, epoch, generator, critic):
    exports = output / "exports"
    exports.mkdir(exist_ok=True)
    target = exports / f"epoch-{epoch:04d}"
    if target.exists():
        if not all((target / name).is_file() for name in ("generator.keras", "critic.keras")):
            raise ValueError(f"Incomplete existing model pair at {target}.")
        return
    # Staging below exports keeps the directory rename on one filesystem.
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=exports) as temporary:
        stage = Path(temporary)
        generator.save(stage / "generator.keras")
        critic.save(stage / "critic.keras")
        stage.rename(target)


def train(data_dir, output_dir, *, model_file=None, generator_path=None, critic_path=None,
          template="dcgan", image_size=None, channels=None, latent_dim=None, objective="logistic",
          epochs=10, batch_size=32, learning_rate=0.0002, critic_steps=1, gp_weight=10.0,
          seed=42, resume=False, score_reduction="mean", export_every=0, record_failures=False):
    """Train to a total epoch target; resume restores models, Adam state and training RNG.

    The zero-argument factory contract is generator()/critic(). Dimensions are
    inferred from the returned models (IMG_SHAPE/LD are fallbacks for subclasses).
    Each critic update uses a fresh minibatch. Update the generator after each
    critic_steps minibatches, also closing the last partial group at epoch end.
    export_every=N retains a portable model pair for each Nth completed epoch.
    record_failures enables slower eager updates and archives the first bad update.
    """
    if (objective not in {"logistic", "wgan-gp"} or score_reduction not in {"mean", "sum"} or
            template not in {"dcgan", "mlp"}):
        raise ValueError("Unknown objective, template or score reduction.")
    if (min(epochs, batch_size, critic_steps) < 1 or seed < 0 or export_every < 0 or
            any(v is not None and v < 1 for v in (image_size, channels, latent_dim)) or
            not math.isfinite(learning_rate) or learning_rate <= 0 or
            not math.isfinite(gp_weight) or gp_weight < 0):
        raise ValueError("Invalid epochs, batch size, critic steps, dimensions, rate, GP weight, export interval or seed.")
    if template != "dcgan" and (model_file or generator_path or critic_path):
        raise ValueError("The template setting only applies to built-in models.")
    import tensorflow as tf

    paths, manifest = _input_files(data_dir)
    tf.keras.utils.set_random_seed(seed)
    models = _resolve_models(tf, model_file, generator_path, critic_path, template, image_size, channels, latent_dim)
    generator, critic, shape, latent = models
    config = dict(format_version=1, template=template if not model_file and not generator_path else None,
                  image_shape=list(shape), latent_dim=latent, objective=objective, batch_size=batch_size,
                  seed=seed, learning_rate=learning_rate, critic_steps=critic_steps, gp_weight=gp_weight,
                  score_reduction=score_reduction, dataset_count=len(paths), dataset_manifest=manifest,
                  model_file_sha256=_digest(model_file) if model_file else None,
                  generator_sha256=_digest(generator_path) if generator_path else None,
                  critic_sha256=_digest(critic_path) if critic_path else None)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        config_path = output / "run.json"
        if resume:
            recorded = json.loads(config_path.read_text(encoding="utf8")) if config_path.is_file() else {}
            if isinstance(recorded, dict):
                recorded.pop("data_dir", None)
                recorded.pop("critic_output_shape", None)
            if recorded != config:
                raise ValueError("Missing or mismatched run settings, model files, or dataset manifest on resume.")
        elif any(p.name != ".train.lock" for p in output.iterdir()):
            raise ValueError("Choose an empty output directory for a new run, or resume an existing run.")
        # Input location is descriptive. Resume uses the dataset content manifest
        # above so moving a verified dataset or loading an older run remains valid.
        metadata = dict(config, data_dir=str(Path(data_dir).resolve()))
        critic_shape = getattr(critic, "output_shape", None)
        if isinstance(critic_shape, tuple):
            metadata["critic_output_shape"] = list(critic_shape[1:])
        _json(config_path, metadata)
        rng = tf.random.Generator.from_seed(seed)
        g_opt = tf.keras.optimizers.Adam(learning_rate, beta_1=0.5, beta_2=0.999)
        c_opt = tf.keras.optimizers.Adam(learning_rate, beta_1=0.5, beta_2=0.999)
        g_opt.build(generator.trainable_variables)
        c_opt.build(critic.trainable_variables)
        # Keras 3 seed-generator counters, e.g. in Dropout, appear in
        # non_trainable_variables but are not always tracked by tf.train.Checkpoint
        # through the layer object. Bind the underlying resource variables too.
        checkpoint = tf.train.Checkpoint(
            generator=generator, critic=critic, generator_optimizer=g_opt, critic_optimizer=c_opt,
            generator_state=[v.value for v in generator.non_trainable_variables],
            critic_state=[v.value for v in critic.non_trainable_variables],
            rng=rng, epoch=tf.Variable(0, dtype=tf.int64, trainable=False),
        )
        manager = tf.train.CheckpointManager(checkpoint, str(output / "checkpoints"), max_to_keep=2)
        if manager.latest_checkpoint:
            checkpoint.restore(manager.latest_checkpoint).assert_consumed()
        first = int(checkpoint.epoch.numpy())
        if epochs < first:
            raise ValueError(f"Target epochs ({epochs}) is below the restored epoch ({first}).")
        history_path = output / "history.json"
        recorded = json.loads(history_path.read_text(encoding="utf8")) if history_path.exists() else []
        if not first and (len(recorded) > 1 or (output / "generator.keras").exists() or (output / "exports").exists()):
            raise ValueError("This run has saved results but its training checkpoint is missing.")
        if len(recorded) < first or len(recorded) > first + 1:
            raise ValueError("Training history does not match the committed checkpoint.")
        history = recorded[:first]
        if first and export_every and first % export_every == 0:
            _export_epoch(output, first, generator, critic)
        recorder = None
        if record_failures:
            from .failures import FailureRecorder
            recorder = FailureRecorder(tf, output, config, generator, critic, g_opt, c_opt, rng)
        updates = _update_functions(tf, generator, critic, g_opt, c_opt, objective, gp_weight,
                                    score_reduction, recorder.diagnostics if recorder else None)
        if recorder:
            c_step, g_step = recorder.wrap(*updates)
        else:
            c_step, g_step = _compiled_steps(tf, *updates, rng, shape, latent, objective)
        batches = math.ceil(len(paths) / batch_size)
        for epoch in range(first + 1, epochs + 1):
            sums = [0.0] * 4
            g_sum = 0.0
            g_samples = 0
            for i, (indices, real) in enumerate(_image_batches(paths, shape, batch_size, seed, epoch), 1):
                if recorder:
                    ids = [paths[j].relative_to(data_dir).as_posix() for j in indices]
                    recorder.set_batch(epoch, i, indices, ids, real)
                size = len(real)
                for j, value in enumerate(c_step(real)):
                    sums[j] += float(value.numpy()) * size
                if i % critic_steps == 0 or i == batches:
                    g_sum += float(g_step(tf.constant(size, tf.int32)).numpy()) * size
                    g_samples += size
            c_loss, real_score, fake_score, gp = (v / len(paths) for v in sums)
            row = dict(epoch=epoch, critic_loss=c_loss, generator_loss=g_sum / g_samples,
                       real_score=real_score, fake_score=fake_score, gradient_penalty=gp)
            history.append(row)
            # A row written just before a crash is discarded on resume unless
            # the corresponding epoch checkpoint was committed successfully.
            _json(history_path, history)
            checkpoint.epoch.assign(epoch)
            manager.save(checkpoint_number=epoch)
            if export_every and epoch % export_every == 0:
                _export_epoch(output, epoch, generator, critic)
            print(f"epoch {epoch}/{epochs}  critic_loss={c_loss:.5g}  generator_loss={row['generator_loss']:.5g}",
                  file=sys.stderr, flush=True)
        # Finish serializing both models before replacing either final output.
        # The committed checkpoint also lets --resume reconstruct these exports.
        with tempfile.TemporaryDirectory(prefix=".final-", dir=output) as temporary:
            stage = Path(temporary)
            generator.save(stage / "generator.keras")
            critic.save(stage / "critic.keras")
            for name in ("generator.keras", "critic.keras"):
                (stage / name).replace(output / name)
    return dict(epochs_completed=epochs, output_dir=str(output), history=str(history_path),
                generator=str(output / "generator.keras"), critic=str(output / "critic.keras"))
