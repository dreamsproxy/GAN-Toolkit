"""Compare saved trainer exports on fixed real images and a shared latent bank."""
import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__, critics, features, metrics, sampling


def _checkpoints(directory):
    checkpoints = {}
    for model in directory.glob("epoch-*/generator.keras"):
        match = re.fullmatch(r"epoch-([0-9]+)", model.parent.name)
        if match and model.is_file():
            epoch = int(match[1])
            if epoch in checkpoints:
                raise ValueError(f"Two export directories claim epoch {epoch}.")
            checkpoints[epoch] = model
    if not checkpoints:
        raise ValueError(f"No epoch-*/generator.keras files found in {directory}")
    return sorted(checkpoints.items())


def _reference(real, count, seed, batch_size, extractor):
    if real.is_dir():
        paths = features.image_paths(real, limit=count, seed=seed)
        if len(paths) < count:
            raise ValueError(f"Requested {count} real images, found {len(paths)}.")
        return features.extract_image_paths(paths, batch_size=batch_size, model=extractor)
    if real.suffix.lower() != ".npz" or not real.is_file():
        raise ValueError("Real input must be an image directory or a toolkit .npz feature cache.")
    with np.load(real, allow_pickle=False) as cache:
        if not {"features", "protocol"} <= set(cache.files):
            raise ValueError("Reference cache must contain features and protocol.")
        if str(cache["protocol"].item()) != features.FEATURE_PROTOCOL:
            raise ValueError("Reference cache uses a different feature protocol.")
        matrix = cache["features"]
    if (matrix.ndim != 2 or matrix.shape[1] != 2048 or len(matrix) < count
            or matrix.dtype.kind not in "iuf"):
        raise ValueError(f"Reference cache must contain at least {count} rows of 2048 numeric features.")
    if len(matrix) > count:
        indices = np.random.default_rng(seed).choice(len(matrix), count, replace=False)
        matrix = matrix[np.sort(indices)]
    if not np.isfinite(matrix).all():
        raise ValueError("Reference cache contains non-finite features.")
    return matrix


def _json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare_checkpoints(real, exports, output_dir, *, count, seed=0, batch_size=32, k=5,
                        kid_subsets=100, kid_subset_size=1000, block_size=256, critic=None,
                        reducer="mean"):
    """Evaluate trainer exports using matched real/fake counts and identical latent draws.

    A cache is sampled within its existing rows. Directory/cache agreement requires
    a cache covering the same files in the same sorted image order.
    A fixed optional critic scores [-1,1] images with real as its positive class.
    The output directory must be new. Each generator must use the trainer's tanh
    range. Generated images are quantized to PNG8 and discarded after evaluation.
    """
    from numbers import Integral

    real, exports, output = Path(real), Path(exports), Path(output_dir)
    settings = dict(count=count, seed=seed, batch_size=batch_size, k=k, kid_subsets=kid_subsets,
                    kid_subset_size=kid_subset_size, block_size=block_size)
    for name, value in settings.items():
        minimum = {"count": 2, "kid_subset_size": 2, "seed": 0}.get(name, 1)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if k >= count:
        raise ValueError("PRDC requires count greater than k.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if critic is not None and not real.is_dir():
        raise ValueError("A fixed critic requires real images, not cached features.")
    if reducer not in {"mean", "sum"}:
        raise ValueError("reducer must be mean or sum.")
    checkpoints = _checkpoints(exports)
    extractor = features.build_inception_model()
    reference = _reference(real, count, seed, batch_size, extractor)
    settings = {name: int(value) for name, value in settings.items()}
    manifest = dict(toolkit_version=__version__, checkpoint_count=len(checkpoints),
                    feature_protocol=features.FEATURE_PROTOCOL, reference=real.name,
                    reference_features_sha256=hashlib.sha256(np.ascontiguousarray(reference)).hexdigest(),
                    **settings, summary_csv="summary.csv")
    critic_options = dict(batch_size=batch_size, seed=seed, reducer=reducer)
    if critic is not None:
        fixed = critics.load_critic(critic)
        real_scores = critics.score_image_directory(fixed, real, limit=count, **critic_options)
        manifest["critic"] = dict(file=Path(critic).name, reducer=reducer, higher_is_real=True,
                                  value_range="minus-one-one")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    latent = None
    with TemporaryDirectory(dir=output.parent, prefix=".gan-comparison-") as temporary:
        stage = Path(temporary) / "reports"
        stage.mkdir()
        for epoch, generator in checkpoints:
            name = generator.parent.name
            with TemporaryDirectory(dir=temporary) as scratch:
                images = Path(scratch) / "samples"
                sample = sampling.sample_generator(generator, images, count=count, batch_size=batch_size, seed=seed)
                identity = sample["latent_shape"], sample["latent_sha256"]
                if latent is not None and latent != identity:
                    raise ValueError(f"{name} requires a different latent bank; compare separately.")
                latent = identity
                fake = features.extract_features(images, batch_size=batch_size, model=extractor)
                row = dict(epoch=epoch, checkpoint=name, generator_sha256=sample["model_sha256"],
                           latent_sha256=sample["latent_sha256"], n_real=len(reference), n_fake=len(fake),
                           fid=metrics.fid(reference, fake))
                row.update(metrics.kid(reference, fake, subset_size=kid_subset_size, subsets=kid_subsets, seed=seed))
                row.update(metrics.prdc(reference, fake, k=k, block_size=block_size))
                detail = dict(sampling=sample)
                if critic is not None:
                    fake_scores = critics.score_image_directory(fixed, images, **critic_options)
                    detail["critic"] = critics.critic_report(real_scores, fake_scores)
                    row["roc_auc"] = detail["critic"]["roc_auc"]
                _json(stage / f"{name}.json", {**row, **detail})
                rows.append(row)
        with (stage / manifest["summary_csv"]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest.update(latent_shape=latent[0], latent_sha256=latent[1])
        _json(stage / "comparison.json", manifest)
        stage.rename(output)
    return manifest
