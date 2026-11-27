"""Tie-aware ROC analysis of held-out, per-image critic or discriminator scores."""

import csv
from numbers import Integral
from pathlib import Path

import numpy as np


def _as_scores(values, name):
    scores = np.asarray(values)
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(f"{name} requires one scalar score per image and at least one image.")
    if scores.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numeric scores.")
    scores = scores.astype(np.float64, copy=False)
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"{name} contains a non-finite score.")
    return scores


def load_scores(path):
    """Read .npy, a whitespace text column, or CSV with an optional 'score' header.

    A CSV with multiple columns must identify its score column as 'score'.
    A headerless CSV or text file must have one score per row.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif suffix == ".txt":
        values = np.loadtxt(path, ndmin=2)
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = (row for row in csv.reader(source) if any(cell.strip() for cell in row))
            first = next(rows, None)
            if first is None:
                raise ValueError(f"No scores in {path}.")
            fields = [cell.strip().lower() for cell in first]
            if fields.count("score") == 1:
                index = fields.index("score")
                width = len(fields)
                values = []
            elif len(first) == 1:
                index, width = 0, 1
                values = [float(first[0])]
            else:
                raise ValueError(f"{path} must contain one named 'score' column.")
            for row in rows:
                if len(row) != width:
                    raise ValueError(f"Inconsistent CSV column count in {path}.")
                values.append(float(row[index]))
    else:
        raise ValueError("Scores must be stored in a .npy, .txt or .csv file.")
    return _as_scores(values, str(path))


def _score_summary(scores):
    q05, median, q95 = np.percentile(scores, [5, 50, 95])
    return {
        "n": int(scores.size),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "p05": float(q05),
        "median": float(median),
        "p95": float(q95),
        "max": float(scores.max()),
    }


def _bootstrap_auc(order, group_ends, n_real, n_fake, replicates, seed):
    # Cache each sample's score group in descending real-likeness order. The
    # resamples then need only counts, even when many scores are tied.
    groups = np.empty_like(order)
    group_sizes = np.diff(np.r_[-1, group_ends])
    groups[order] = np.repeat(np.arange(len(group_ends)), group_sizes)
    real_groups = groups[:n_real]
    fake_groups = groups[n_real:]
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates)
    for index in range(replicates):
        real = np.bincount(rng.choice(real_groups, size=n_real), minlength=len(group_ends))
        fake = np.bincount(rng.choice(fake_groups, size=n_fake), minlength=len(group_ends))
        real_above = (np.cumsum(real) - 0.5 * real) / n_real
        samples[index] = np.dot(fake / n_fake, real_above)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "low": float(low), "high": float(high), "replicates": int(replicates),
        "seed": int(seed), "method": "stratified_percentile_bootstrap",
    }


def critic_report(real_scores, fake_scores, *, higher_is_real=True, probabilities=False,
                  bootstrap=0, seed=0):
    """Compute ROC AUC for real (positive) vs fake (negative) images.

    A tied real/fake pair gets half credit. Score orientation is fixed by the
    caller, even when the observed AUC falls below 0.5. Thresholds use original
    score units. The initial null threshold represents predicting no positives.

    Set probabilities=True only if the model explicitly predicts a class
    probability. With higher_is_real=False this input represents P(fake).

    With bootstrap >= 2, independently resample images within the real and fake
    cohorts to estimate a 95% percentile interval for this fixed model. This
    assumes independent held-out sampling units. Grouped frames, duplicate
    images or repeated augmentations need cluster-level resampling. AUC measures
    score separation, and the interval does not cover training-seed variation.

    """
    real = _as_scores(real_scores, "real_scores")
    fake = _as_scores(fake_scores, "fake_scores")
    raw = np.concatenate((real, fake))
    # Sort by the declared score orientation. Accumulate positives/negatives at
    # the end of each tied group so arbitrary ordering of ties does not affect AUC.
    oriented = raw if higher_is_real else -raw
    order = np.argsort(-oriented, kind="stable")
    ordered = raw[order]
    group_ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), ordered.size - 1]
    positives = np.cumsum(order < real.size, dtype=np.int64)[group_ends]
    negatives = group_ends + 1 - positives
    fpr = np.r_[0.0, negatives / fake.size]
    tpr = np.r_[0.0, positives / real.size]
    auc = np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5)
    report = {
        "roc_auc": float(auc),
        "positive_class": "real",
        "higher_is_real": bool(higher_is_real),
        "real": _score_summary(real),
        "fake": _score_summary(fake),
        "roc": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": [None, *ordered[group_ends].tolist()],
        },
    }
    if not isinstance(bootstrap, Integral) or bootstrap < 0 or bootstrap == 1:
        raise ValueError("bootstrap must be 0 or an integer of at least 2.")
    if bootstrap:
        if min(real.size, fake.size) < 2:
            raise ValueError("A bootstrap interval needs at least two scores per class.")
        report["roc_auc_ci95"] = _bootstrap_auc(order, group_ends, real.size, fake.size, bootstrap, seed)
    if probabilities:
        if raw.min() < 0 or raw.max() > 1:
            raise ValueError("Probability inputs must lie in [0, 1]. Use raw scores for logits.")
        real_prob = real if higher_is_real else 1.0 - real
        fake_prob = fake if higher_is_real else 1.0 - fake
        report["probabilities"] = {
            "mean_p_real_on_real": float(real_prob.mean()),
            "mean_p_real_on_fake": float(fake_prob.mean()),
            "brier_score": float((np.square(1.0 - real_prob).sum() + np.square(fake_prob).sum()) / raw.size),
        }
    return report


def load_critic(model_path, *, custom_objects=None):
    """Open a trusted Keras model for inference; custom layers must be resolvable."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False, custom_objects=custom_objects)


def _input_geometry(model, image_size):
    shape = model.input_shape
    if isinstance(shape, (dict, list)) or len(shape) != 4 or shape[-1] not in (1, 3, 4):
        raise ValueError("The critic must take one channels-last image input with 1, 3 or 4 channels.")
    height, width, channels = shape[1:]
    if image_size is None:
        image_size = (height, width)
    elif isinstance(image_size, Integral):
        image_size = (image_size, image_size)
    if len(image_size) != 2 or any(not isinstance(x, Integral) or x < 1 for x in image_size):
        raise ValueError("Specify a positive image_size=(height, width) for dynamic input shapes.")
    if any(dim is not None and dim != size for dim, size in zip((height, width), image_size)):
        raise ValueError(f"Requested image size {image_size} disagrees with critic input {shape}.")
    return tuple(image_size), {1: "L", 3: "RGB", 4: "RGBA"}[channels]


def _reduce_output(output, batch_size, reducer):
    if isinstance(output, (tuple, list, dict)):
        raise ValueError("Use a critic with one real/fake score or score map as its output.")
    values = np.asarray(output)
    if values.ndim < 1 or values.shape[0] != batch_size or values.size == 0:
        raise ValueError("Critic output must have a batch dimension and a score for every input.")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Critic output must contain finite numeric scores.")
    values = values.reshape((batch_size, -1))
    reduce = np.sum if reducer == "sum" else np.mean
    return reduce(values, axis=1, dtype=np.float64)


def score_image_directory(model, directory, *, image_size=None, batch_size=32,
                          value_range="minus-one-one", reducer="mean", limit=None, seed=0):
    """Return one score per image with the training-time input range and spatial reducer.

    Scalar outputs pass through unchanged. For a patch/field critic, 'sum' or
    'mean' reduces all non-batch axes. Multi-class vectors are not binary score
    maps; wrap those models with a single real/fake score output before use.

    image_size is (height, width) or a square side; defaults to model input size.
    Image loading matches the feature extractor: EXIF transpose and bilinear resize.
    """
    from .features import image_paths, load_image_batch

    if reducer not in {"mean", "sum"}:
        raise ValueError("reducer must be 'mean' or 'sum'.")
    if value_range not in {"minus-one-one", "zero-one", "zero-255"}:
        raise ValueError("value_range must be 'minus-one-one', 'zero-one' or 'zero-255'.")
    if not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    size, mode = _input_geometry(model, image_size)
    paths = image_paths(directory, limit=limit, seed=seed)
    if not paths:
        raise ValueError(f"No supported images found in {directory}.")
    batches = []
    for start in range(0, len(paths), batch_size):
        selected = paths[start:start + batch_size]
        batch = load_image_batch(selected, size, mode=mode)
        if value_range == "minus-one-one":
            batch = batch / 127.5 - 1.0
        elif value_range == "zero-one":
            batch = batch / 255.0
        batches.append(_reduce_output(model(batch, training=False), len(selected), reducer))
    return np.concatenate(batches)
