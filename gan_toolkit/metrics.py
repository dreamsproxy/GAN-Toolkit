"""Two-sample metrics for finite real-valued feature matrices (samples by features).

Pass features from exactly the same extractor and preprocessing on both sides.
FID and KID have their usual Inception interpretation with Inception features.
"""

import operator

import numpy as np
from scipy.linalg import eigh, eigvalsh, svdvals
from scipy.spatial.distance import cdist


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _feature_pair(real, fake):
    arrays = []
    for name, values in (("real", real), ("fake", fake)):
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] == 0:
            raise ValueError(f"{name} needs shape (at least 2 samples, at least 1 feature)")
        if array.dtype.kind not in "iuf":
            raise ValueError(f"{name} features must be real numbers")
        for start in range(0, len(array), 2048):
            if not np.isfinite(array[start:start + 2048]).all():
                raise ValueError(f"{name} features contain NaN or infinity")
        arrays.append(array)
    if arrays[0].shape[1] != arrays[1].shape[1]:
        raise ValueError("real and fake feature dimensions differ")
    return arrays


def _covariance(features, mean):
    d = features.shape[1]
    covariance = np.zeros((d, d), dtype=np.float64)
    for start in range(0, len(features), 2048):
        centered = features[start:start + 2048] - mean
        covariance += centered.T @ centered
    return covariance / (len(features) - 1)


def fid(real, fake):
    """Fréchet distance between fitted Gaussians using unbiased sample covariance.

    An exact sample-space formulation avoids constructing D x D matrices when
    both sets are small. Singular covariance matrices are supported.
    """
    real, fake = _feature_pair(real, fake)
    mr = real.mean(axis=0, dtype=np.float64)
    mf = fake.mean(axis=0, dtype=np.float64)
    mean_difference = mr - mf
    mean_term = mean_difference @ mean_difference
    if max(len(real), len(fake)) <= real.shape[1]:
        x = (real - mr) / np.sqrt(len(real) - 1)
        y = (fake - mf) / np.sqrt(len(fake) - 1)
        trace_sum = np.sum(x * x) + np.sum(y * y)
        # Nonzero singular values of X Y.T give the covariance cross term.
        cross_trace = svdvals(x @ y.T).sum()
    else:
        cr = _covariance(real, mr)
        cf = _covariance(fake, mf)
        trace_sum = np.trace(cr) + np.trace(cf)
        values, vectors = eigh(cr, check_finite=True)
        sqrt_cr = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
        product = sqrt_cr @ cf @ sqrt_cr
        symmetric = (product + product.T) * 0.5
        cross_trace = np.sqrt(np.maximum(eigvalsh(symmetric), 0)).sum()
    # Subtract the covariance terms before adding the positive mean term.
    return float(mean_term + max(0.0, trace_sum - 2.0 * cross_trace))


def _kernel_sum(x, y, drop_diagonal):
    """Sum the cubic polynomial kernel in tiles, dropping only true self-pairs."""
    total = 0.0
    block = 512
    for i in range(0, len(x), block):
        for j in range(0, len(y), block):
            gram = x[i:i + block] @ y[j:j + block].T
            gram /= x.shape[1]
            gram += 1.0
            np.power(gram, 3, out=gram)
            if drop_diagonal and i == j:
                np.fill_diagonal(gram, 0.0)
            total += gram.sum()
    return total


def kid(real, fake, *, subset_size=1000, subsets=100, seed=0):
    """Unbiased cubic-kernel MMD² averaged over independent random subsets.

    Each subset samples without replacement within a population. The reported
    standard deviation is the population SD across subset estimates, in raw KID
    units. A negative unbiased estimate is valid.
    """
    real, fake = _feature_pair(real, fake)
    subset_size = _positive_integer(subset_size, "subset_size")
    subsets = _positive_integer(subsets, "subsets")
    m = min(subset_size, len(real), len(fake))
    if m < 2:
        raise ValueError("KID requires at least two samples per subset")
    rng = np.random.default_rng(seed)
    if m == len(real) == len(fake):
        subsets = 1  # Every draw is the same unordered pair of full sets.
    estimates = []
    for _ in range(subsets):
        xr = real if m == len(real) else real[rng.choice(len(real), m, replace=False)]
        yf = fake if m == len(fake) else fake[rng.choice(len(fake), m, replace=False)]
        x, y = np.asarray(xr, dtype=np.float64), np.asarray(yf, dtype=np.float64)
        within = _kernel_sum(x, x, True) + _kernel_sum(y, y, True)
        between = _kernel_sum(x, y, False)
        estimates.append(within / (m * (m - 1)) - 2 * between / (m * m))
    return {
        "kid_mean": float(np.mean(estimates)),
        "kid_std": float(np.std(estimates)),
        "kid_subset_size": m,
        "kid_subsets": subsets,
    }


def _radii(features, k, block_size):
    """Squared distance to the kth *other* observation, preserving duplicates."""
    radii = np.empty(len(features), dtype=np.float64)
    for i in range(0, len(features), block_size):
        query = features[i:i + block_size]
        best = np.full((len(query), k), np.inf)
        for j in range(0, len(features), block_size):
            other = features[j:j + block_size]
            distances = cdist(query, other, metric="sqeuclidean")
            if i == j:
                np.fill_diagonal(distances, np.inf)
            candidates = np.concatenate((best, distances), axis=1)
            candidates.partition(k - 1, axis=1)
            best = candidates[:, :k].copy()
        radii[i:i + len(query)] = best.max(axis=1)
    return radii


def prdc(real, fake, *, k=5, block_size=256):
    """Precision, recall, density, and coverage with the Naeem et al. definitions.

    Membership requires distance strictly less than a center's kth-neighbor
    radius, as in the reference implementation. Points exactly on a boundary
    do not qualify, including points coincident with a zero-radius center.
    Time is quadratic in population sizes; distance matrices are tiled.
    """
    real, fake = _feature_pair(real, fake)
    k = _positive_integer(k, "k")
    block_size = _positive_integer(block_size, "block_size")
    if min(len(real), len(fake)) <= k:
        raise ValueError(f"PRDC with k={k} requires at least {k + 1} samples in each set")

    rr = _radii(real, k, block_size)
    rf = _radii(fake, k, block_size)
    memberships = np.zeros(len(fake), dtype=np.int64)
    recalled = np.zeros(len(real), dtype=bool)
    covered = np.zeros(len(real), dtype=bool)
    for i in range(0, len(real), block_size):
        rows = slice(i, min(i + block_size, len(real)))
        for j in range(0, len(fake), block_size):
            cols = slice(j, min(j + block_size, len(fake)))
            dist = cdist(real[rows], fake[cols], metric="sqeuclidean")
            in_real = dist < rr[rows, None]
            memberships[cols] += in_real.sum(axis=0)
            covered[rows] |= in_real.any(axis=1)
            recalled[rows] |= (dist < rf[None, cols]).any(axis=1)
    return {
        "precision": float(np.mean(memberships > 0)),
        "recall": float(recalled.mean()),
        "density": float(memberships.mean() / k),
        "coverage": float(covered.mean()),
    }
