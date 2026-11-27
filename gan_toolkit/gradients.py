"""Measure how weighted generator objectives interact on a single forward pass."""

from collections.abc import Mapping
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path

import numpy as np

from . import __version__
from .critics import _input_geometry, load_critic
from .features import image_paths, load_image_batch
from .training import _digest, _factory_module


def register(subparsers):
    from .cli import add_json_output, positive

    parser = subparsers.add_parser("gradients", help="Inspect weighted generator gradients on one fixed minibatch")
    parser.add_argument("generator", type=Path, help="Saved generator .keras model")
    parser.add_argument("critic", type=Path, help="Saved critic .keras model")
    parser.add_argument("--real", type=Path, help="Real images for a custom objective, loaded in [-1,1]")
    parser.add_argument("--loss-file", type=Path, help="Trusted Python module defining loss_terms(**kwargs)")
    parser.add_argument("--weight", action="append", default=[], metavar="NAME=VALUE", help="Repeat to scale individual terms (default 1)")
    parser.add_argument("--objective", choices=["logistic", "wgan-gp"], default="logistic")
    parser.add_argument("--reducer", choices=["mean", "sum"], default="mean", help="Reduce each critic output to a score")
    parser.add_argument("--batch-size", type=positive, default=8, help="Minibatch size, capped by available real images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inference-mode", action="store_true", help="Run the generator with training=False")
    parser.add_argument("--definitions", type=Path, help="Trusted Python file registering custom Keras objects")
    add_json_output(parser)
    return parser


def _weights(specs):
    weights = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not name or not sep or name in weights:
            raise ValueError(f"Expected a unique term NAME=VALUE, received {spec!r}.")
        weight = float(value)
        if not math.isfinite(weight):
            raise ValueError(f"Nonfinite weight for term {name!r}.")
        weights[name] = weight
    return weights


def _dot(tf, left, right):
    # Never concatenate the model parameters. Accumulate products in float64 to
    # preserve small components under cancellation or mixed-precision training.
    return float(tf.reduce_sum(tf.cast(left, tf.float64) * tf.cast(right, tf.float64)).numpy())


def _summarize(tf, names, gradients):
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    squares = [[] for _ in names]
    dots = {pair: [] for pair in pairs}
    total_squares = []
    for variable_grads in zip(*gradients):
        dense = [tf.convert_to_tensor(g) if g is not None else None for g in variable_grads]
        connected = []
        for i, g in enumerate(dense):
            if g is not None:
                square = _dot(tf, g, g)
                if not math.isfinite(square):
                    raise ValueError(f"Nonfinite weighted gradient for {names[i]!r}.")
                squares[i].append(square)
                connected.append(tf.cast(g, tf.float64))
        for i, j in pairs:
            if dense[i] is not None and dense[j] is not None:
                dots[i, j].append(_dot(tf, dense[i], dense[j]))
        if connected:
            combined = tf.add_n(connected)
            total_squares.append(_dot(tf, combined, combined))
    norms = [math.sqrt(math.fsum(group)) for group in squares]
    total = math.sqrt(math.fsum(total_squares))
    cosines = []
    for i, j in pairs:
        denominator = norms[i] * norms[j]
        cosine = None if denominator == 0 else float(np.clip(math.fsum(dots[i, j]) / denominator, -1., 1.))
        cosines.append({"first": names[i], "second": names[j], "cosine": cosine})
    norm_sum = math.fsum(norms)
    return norms, total, min(1., total / norm_sum) if norm_sum else None, cosines


def analyze_gradients(generator, critic, noise, *, real=None, loss_terms=None, weights=None,
                      objective="logistic", reducer="mean", training=True):
    """Measure gradients on a single minibatch without applying an optimizer update.

    loss_terms(real=..., fake=..., real_output=..., fake_output=...) returns a
    mapping of names to unweighted, differentiable scalar tensors. real and
    real_output are None unless supplied. All critic outputs passed to the hook
    retain their spatial axes. Coefficients are applied before differentiation.
    training=True uses the trainer's generator mode, which can advance in-memory
    BatchNorm or dropout state. The CLI loads fresh models and never saves them.
    """
    import tensorflow as tf

    if reducer not in {"mean", "sum"} or objective not in {"logistic", "wgan-gp"}:
        raise ValueError("Unknown objective or score reducer.")
    weights = {} if weights is None else weights
    if not all(math.isfinite(weight) for weight in weights.values()):
        raise ValueError("All weights must be finite.")
    real_output = critic(real, training=False) if real is not None else None
    with tf.GradientTape(persistent=True) as tape:
        fake = generator(noise, training=training)
        fake_output = critic(fake, training=False)
        if not tf.is_tensor(fake_output) or fake_output.shape.rank is None or fake_output.shape.rank < 1:
            raise ValueError("Critic must return one tensor with a batch dimension.")
        if int(tf.shape(fake_output)[0]) != int(tf.shape(noise)[0]):
            raise ValueError("Critic output must preserve the batch dimension.")
        flat = tf.reshape(tf.cast(fake_output, tf.float32), (tf.shape(fake_output)[0], -1))
        scores = (tf.reduce_sum if reducer == "sum" else tf.reduce_mean)(flat, axis=1)
        adversarial = tf.nn.softplus(-scores) if objective == "logistic" else -scores
        losses = {"adversarial": tf.reduce_mean(adversarial)}
        if generator.losses:
            losses["regularization"] = tf.add_n([tf.cast(term, tf.float32) for term in generator.losses])
        if loss_terms is not None:
            extra = loss_terms(real=real, fake=fake, real_output=real_output, fake_output=fake_output)
            if not isinstance(extra, Mapping) or any(not isinstance(n, str) or not n for n in extra):
                raise ValueError("loss_terms must return a mapping of nonempty names to scalar tensors.")
            if losses.keys() & extra.keys():
                raise ValueError("Custom term names must differ from built-in terms.")
            losses.update(extra)
        unknown = weights.keys() - losses.keys()
        if unknown:
            raise ValueError(f"Unknown term weight(s): {', '.join(sorted(unknown))}. Available: {', '.join(losses)}.")
        weighted = {}
        for name, value in losses.items():
            value = tf.convert_to_tensor(value)
            if value.shape.rank != 0 or not value.dtype.is_floating:
                raise ValueError(f"Term {name!r} must be a floating-point scalar.")
            coeff = tf.constant(weights.get(name, 1.), dtype=tf.float64 if value.dtype == tf.float64 else tf.float32)
            weighted[name] = tf.cast(value, coeff.dtype) * coeff
            if not np.isfinite(float(weighted[name])):
                raise ValueError(f"Nonfinite weighted loss for {name!r}.")
    variables = generator.trainable_variables
    if not variables:
        raise ValueError("Generator has no trainable variables.")
    gradients = [tape.gradient(loss, variables) for loss in weighted.values()]
    del tape
    names = list(weighted)
    norms, combined, ratio, pairs = _summarize(tf, names, gradients)
    terms = {}
    for name, grads, norm in zip(names, gradients, norms):
        connected = sum(g is not None for g in grads)
        status = "disconnected" if not connected else ("zero" if norm == 0 else "nonzero")
        terms[name] = dict(loss=float(losses[name]), weight=weights.get(name, 1.), weighted_loss=float(weighted[name]),
                           gradient_norm=norm, connected_variables=connected, gradient_status=status)
    return dict(terms=terms, pairwise_cosines=pairs, combined_norm=combined, alignment_ratio=ratio,
                trainable_variables=len(variables), generator_training=training, objective=objective, reducer=reducer)


def run(args):
    from .cli import json_report
    import tensorflow as tf

    if args.seed < 0:
        raise ValueError("seed must be non-negative.")
    if args.out and any(args.out.resolve() == p.resolve() for p in (args.generator, args.critic, args.loss_file) if p):
        raise ValueError("Choose a report path distinct from the inputs.")
    weights = _weights(args.weight)
    tf.keras.utils.set_random_seed(args.seed)
    generator = load_critic(args.generator)
    critic = load_critic(args.critic)
    inputs = getattr(generator, "inputs", None)
    if not inputs or len(inputs) != 1 or not tf.as_dtype(inputs[0].dtype).is_floating:
        raise ValueError("Generator must expose a single floating-point latent input.")
    shape = tuple(inputs[0].shape)
    if len(shape) < 2 or any(d is None or d < 1 for d in shape[1:]):
        raise ValueError("Generator latent dimensions must be fixed.")
    paths = image_paths(args.real, limit=args.batch_size, seed=args.seed) if args.real else []
    size = len(paths) if paths else args.batch_size
    if shape[0] is not None and shape[0] != size:
        raise ValueError(f"Generator requires a minibatch of {shape[0]} samples.")
    noise = np.random.default_rng(args.seed).standard_normal((size, *shape[1:]), dtype=np.float32)
    real = None
    if paths:
        target = getattr(generator, "output_shape", None)
        target_size = tuple(target[1:3]) if isinstance(target, tuple) and len(target) == 4 and all(target[1:3]) else None
        geometry, mode = _input_geometry(critic, target_size)
        real = tf.convert_to_tensor(load_image_batch(paths, geometry, mode=mode) / 127.5 - 1.)
    with _factory_module(args.loss_file) if args.loss_file else nullcontext(None) as module:
        hook = getattr(module, "loss_terms", None)
        if module and not callable(hook):
            raise ValueError("The supplied loss module must define a callable loss_terms.")
        result = analyze_gradients(generator, critic, tf.convert_to_tensor(noise), real=real, loss_terms=hook,
                                   weights=weights, objective=args.objective, reducer=args.reducer,
                                   training=not args.inference_mode)
    result.update(toolkit_version=__version__, tensorflow_version=tf.__version__,
                  generator=str(args.generator), generator_sha256=_digest(args.generator),
                  critic=str(args.critic), critic_sha256=_digest(args.critic), seed=args.seed, batch_size=size,
                  latent_sha256=hashlib.sha256(noise.astype("<f4", copy=False).tobytes()).hexdigest(),
                  loss_file=str(args.loss_file) if args.loss_file else None,
                  loss_file_sha256=_digest(args.loss_file) if args.loss_file else None,
                  real_root=str(args.real) if args.real else None,
                  image_ids=[p.relative_to(args.real).as_posix() for p in paths])
    json_report(result, args.out)
