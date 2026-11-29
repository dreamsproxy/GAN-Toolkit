"""Command line entry points for training, sampling and comparing image GANs."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import __version__
from . import agreement, corruption, failures, fields, gradients, neighbors, timeline


DIAGNOSTICS = {
    "agreement": agreement, "fields": fields, "gradients": gradients,
    "neighbors": neighbors, "replay": failures, "timeline": timeline, "corruption": corruption,
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_image_options(parser):
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--limit", type=positive, help="Maximum images per input directory")
    parser.add_argument("--seed", type=int, default=0)


def add_json_output(parser):
    parser.add_argument("--out", type=Path, help="Write the full JSON report to this path")


def parser_for_cli():
    parser = argparse.ArgumentParser(prog="gan-toolkit", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="Train or resume a TensorFlow image GAN")
    train.add_argument("data_dir", type=Path, help="Directory of training images")
    train.add_argument("output_dir", type=Path, help="Run directory")
    train.add_argument("--template", choices=["dcgan", "mlp"], default="dcgan")
    train.add_argument("--model-file", type=Path, help="Trusted Python file defining generator/critic factories")
    train.add_argument("--generator-path", type=Path, help="Saved generator .keras model")
    train.add_argument("--critic-path", type=Path, help="Saved critic .keras model")
    train.add_argument("--image-size", type=positive, help="Square side for constructed models")
    train.add_argument("--channels", type=positive)
    train.add_argument("--latent-dim", type=positive)
    train.add_argument("--objective", choices=["logistic", "wgan-gp"], default="logistic")
    train.add_argument("--epochs", type=positive, default=10, help="Target total completed epochs")
    train.add_argument("--batch-size", type=positive, default=32)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--critic-steps", type=positive, default=1)
    train.add_argument("--gp-weight", type=float, default=10.)
    train.add_argument("--score-reduction", choices=["mean", "sum"], default="mean")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--record-failures", action="store_true",
                       help="Capture the first nonfinite training update for offline replay, including its input data")
    train.add_argument("--export-every", type=positive, default=0, help="Keep a portable model pair every N epochs")

    sample = commands.add_parser("sample", help="Sample a saved generator with fixed-seed noise")
    sample.add_argument("model_path", type=Path)
    sample.add_argument("output_dir", type=Path)
    sample.add_argument("--count", type=positive, required=True)
    sample.add_argument("--batch-size", type=positive, default=32)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")

    features = commands.add_parser("features", help="Cache pooled Inception image features")
    features.add_argument("images", type=Path)
    features.add_argument("cache", type=Path, help="Output .npz cache")
    add_image_options(features)

    evaluate = commands.add_parser("evaluate", help="Compute FID, KID and PRDC")
    evaluate.add_argument("real", type=Path, help="Real directory, toolkit .npz cache or N x D .npy")
    evaluate.add_argument("fake", type=Path, help="Fake directory, toolkit .npz cache or N x D .npy")
    evaluate.add_argument("--metrics", nargs="+", choices=["fid", "kid", "prdc"], default=["fid", "kid", "prdc"])
    evaluate.add_argument("--k", type=positive, default=5, help="PRDC neighbors, smaller than both set sizes")
    evaluate.add_argument("--block-size", type=positive, default=256, help="PRDC distance tile side")
    evaluate.add_argument("--kid-subset-size", type=positive, default=1000)
    evaluate.add_argument("--kid-subsets", type=positive, default=100)
    add_image_options(evaluate)
    add_json_output(evaluate)

    compare = commands.add_parser("compare", help="Compare all exported epochs on the same real and latent samples")
    compare.add_argument("real", type=Path, help="Held-out image directory or compatible .npz cache")
    compare.add_argument("exports", type=Path, help="Directory of epoch-*/generator.keras snapshots")
    compare.add_argument("output_dir", type=Path, help="New directory for summary.csv and per-epoch reports")
    compare.add_argument("--count", type=positive, required=True, help="Generated images per checkpoint")
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--batch-size", type=positive, default=32)
    compare.add_argument("--k", type=positive, default=5)
    compare.add_argument("--kid-subsets", type=positive, default=100)
    compare.add_argument("--kid-subset-size", type=positive, default=1000)
    compare.add_argument("--block-size", type=positive, default=256)
    compare.add_argument("--critic", type=Path, help="One fixed .keras critic for AUC on every epoch; requires real images")
    compare.add_argument("--reducer", choices=["mean", "sum"], default="mean")

    auc = commands.add_parser("auc", help="Compare real/fake critic scores, or score images with a model")
    auc.add_argument("real", type=Path)
    auc.add_argument("fake", type=Path)
    auc.add_argument("--model", type=Path, help="Trusted .keras critic; both inputs must be image directories")
    auc.add_argument("--lower-is-real", action="store_true")
    auc.add_argument("--probabilities", action="store_true", help="Inputs are explicit class probabilities; include Brier score")
    auc.add_argument("--reducer", choices=["sum", "mean"], default="mean")
    auc.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")
    auc.add_argument("--image-size", nargs=2, type=positive, metavar=("HEIGHT", "WIDTH"))
    auc.add_argument("--bootstrap", type=int, default=0, help="Stratified bootstrap replicates for AUC CI (0 disables)")
    add_image_options(auc)
    add_json_output(auc)
    for command in (train, sample, compare, auc):
        command.add_argument("--definitions", type=Path, metavar="PYTHON_FILE",
                             help="Import trusted custom Keras layers before loading saved models")
    for diagnostic in DIAGNOSTICS.values():
        diagnostic.register(commands)
    gui = commands.add_parser("gui", help="Browse runs, results and analyses in a working folder")
    gui.add_argument("--workspace", "--cwd", type=Path, help="Working directory to open (default: last folder or current directory)")
    return parser


def atomic_output(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def json_report(result, target):
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if target is None:
        sys.stdout.write(data)
    else:
        atomic_output(target, lambda f: f.write(data.encode("utf-8")))
        print(target)


def feature_input(path, options, models):
    from . import features

    if path.is_dir():
        if not models:
            models.append(features.build_inception_model())
        values = features.extract_features(
            path, batch_size=options.batch_size, limit=options.limit, seed=options.seed, model=models[0],
        )
        protocol = features.FEATURE_PROTOCOL
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if not {"features", "protocol"} <= set(data.files):
                raise ValueError(f"{path} is missing toolkit features/protocol fields")
            values = data["features"]
            protocol = str(data["protocol"].item())
    elif path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False, mmap_mode="r")
        protocol = None
    else:
        raise ValueError(f"Expected an image directory, .npz feature cache or .npy matrix: {path}")
    if values.ndim != 2 or not all(values.shape):
        raise ValueError(f"Expected a nonempty N x D feature matrix: {path}")
    return values, protocol


def execute(args):
    if args.command == "gui":
        from .gui import launch

        launch(args.workspace)
    elif args.command in DIAGNOSTICS:
        DIAGNOSTICS[args.command].run(args)
    elif args.command == "train":
        from .training import train

        options = vars(args).copy()
        options.pop("command")
        result = train(**options)
        json_report(result, None)
    elif args.command == "sample":
        from .sampling import sample_generator

        sample_generator(args.model_path, args.output_dir, count=args.count, batch_size=args.batch_size,
                         seed=args.seed, value_range=args.value_range)
        print(args.output_dir)
    elif args.command == "features":
        if not args.images.is_dir() or args.cache.suffix.lower() != ".npz":
            raise ValueError("features requires an image directory and a .npz destination")
        from .features import FEATURE_PROTOCOL, extract_image_paths, image_paths

        paths = image_paths(args.images, limit=args.limit, seed=args.seed)
        values = extract_image_paths(paths, batch_size=args.batch_size)
        image_ids = [path.relative_to(args.images).as_posix() for path in paths]
        atomic_output(args.cache, lambda f: np.savez(f, features=values, protocol=FEATURE_PROTOCOL,
                                                      image_ids=image_ids, seed=args.seed, count=len(values)))
        print(f"{args.cache} ({len(values)} images, {values.shape[1]} features)")
    elif args.command == "evaluate":
        from .metrics import fid, kid, prdc

        if args.limit is not None and not (args.real.is_dir() or args.fake.is_dir()):
            raise ValueError("--limit applies to image directories; preselect rows before creating a cache")
        models = []
        real, real_protocol = feature_input(args.real, args, models)
        fake, fake_protocol = feature_input(args.fake, args, models)
        if real_protocol != fake_protocol:
            raise ValueError("Feature protocols differ. Use two compatible toolkit inputs, or two matching .npy matrices.")
        settings = dict(k=args.k, block_size=args.block_size, kid_subsets=args.kid_subsets,
                        kid_subset_size=args.kid_subset_size, seed=args.seed, image_limit=args.limit)
        result = dict(toolkit_version=__version__, real=str(args.real), fake=str(args.fake),
                      n_real=len(real), n_fake=len(fake), dimensions=real.shape[1],
                      feature_protocol=real_protocol or "user-supplied feature space", settings=settings)
        if "fid" in args.metrics:
            result["fid"] = fid(real, fake)
        if "kid" in args.metrics:
            result.update(kid(real, fake, subset_size=args.kid_subset_size, subsets=args.kid_subsets, seed=args.seed))
        if "prdc" in args.metrics:
            result["prdc"] = prdc(real, fake, k=args.k, block_size=args.block_size)
        json_report(result, args.out)
    elif args.command == "compare":
        from .comparison import compare_checkpoints

        options = vars(args).copy()
        options.pop("command")
        compare_checkpoints(**options)
        print(args.output_dir)
    else:
        from .critics import critic_report, load_critic, load_scores, score_image_directory

        if args.model is None:
            if args.real.is_dir() or args.fake.is_dir() or args.limit is not None or args.image_size is not None:
                raise ValueError("For image directories/limits use --model; otherwise supply two score files")
            real, fake = load_scores(args.real), load_scores(args.fake)
            source = {"real": str(args.real), "fake": str(args.fake), "kind": "scores"}
        else:
            model = load_critic(args.model)
            options = dict(batch_size=args.batch_size, image_size=args.image_size, value_range=args.value_range,
                           reducer=args.reducer, seed=args.seed, limit=args.limit)
            real = score_image_directory(model, args.real, **options)
            fake = score_image_directory(model, args.fake, **options)
            source = {"real": str(args.real), "fake": str(args.fake), "kind": "images",
                      "model": str(args.model), **options}
        report = critic_report(real, fake, higher_is_real=not args.lower_is_real,
                               probabilities=args.probabilities, bootstrap=args.bootstrap, seed=args.seed)
        report.update(toolkit_version=__version__, inputs=source)
        json_report(report, args.out)


def main(argv=None):
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "out", None) is not None:
            output = args.out.resolve()
            inputs = [value for key, value in vars(args).items() if key != "out" and isinstance(value, Path)]
            if any(output == source.resolve() for source in inputs):
                raise ValueError("Choose a report path distinct from the inputs")
        definitions = vars(args).pop("definitions", None)
        if definitions is None:
            execute(args)
        else:
            if args.command == "train" and not args.generator_path:
                raise ValueError("--definitions is for a saved model pair; for factories use --model-file")
            if args.command == "auc" and not args.model:
                raise ValueError("--definitions requires a saved critic model")
            import tensorflow as tf
            from .training import _factory_module

            with _factory_module(definitions) as module:
                with tf.keras.utils.custom_object_scope(getattr(module, "CUSTOM_OBJECTS", {})):
                    execute(args)
    except ModuleNotFoundError as exc:
        if exc.name != "tensorflow":
            raise
        parser.exit(2, "TensorFlow is required for this operation. Install the tensorflow extra.\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"gan-toolkit: {exc}\n")
    return 0
