import unittest

import numpy as np
from scipy.spatial.distance import cdist

from gan_toolkit.metrics import fid, kid, prdc


class DistributionMetricsTests(unittest.TestCase):
    def test_one_dimensional_fid_matches_closed_form(self):
        a = np.array([[1], [2], [4]], dtype=float)
        b = np.array([[-3], [-1], [7], [12]], dtype=float)
        expected = (a.mean() - b.mean()) ** 2 + (a.std(ddof=1) - b.std(ddof=1)) ** 2
        self.assertAlmostEqual(fid(a, b), expected)

    def test_sample_space_fid_singular_and_shifted(self):
        a = np.arange(28, dtype=float).reshape(4, 7)
        self.assertAlmostEqual(fid(a, a + 2), 28)
        self.assertAlmostEqual(fid(a, a), 0)

    def test_kid_matches_direct_unbiased_kernel(self):
        a = np.array([[0.], [1.], [2.]])
        b = np.array([[0.], [1.], [2.]])
        def kernel(x, y):
            return (x @ y.T + 1) ** 3
        within = kernel(a, a)
        expected = 2 * (within.sum() - within.trace()) / 6 - 2 * kernel(a, b).mean()
        result = kid(a, b)
        self.assertAlmostEqual(result["kid_mean"], expected)
        self.assertLess(result["kid_mean"], 0)
        self.assertEqual(result["kid_subsets"], 1)

    def test_prdc_matches_dense_reference_at_multiple_tile_sizes(self):
        rng = np.random.default_rng(319)
        a, b = rng.normal(size=(9, 3)), rng.normal(size=(14, 3))
        k = 3
        def radii(x):
            dist = cdist(x, x)
            np.fill_diagonal(dist, np.inf)
            return np.sort(dist, axis=1)[:, k-1]
        d = cdist(a, b)
        within_r = d < radii(a)[:, None]
        within_f = d < radii(b)[None, :]
        expected = [within_r.any(axis=0).mean(), within_f.any(axis=1).mean(),
                    within_r.sum(axis=0).mean() / k, within_r.any(axis=1).mean()]
        for block in (1, 4, 64):
            values = prdc(a, b, k=k, block_size=block)
            np.testing.assert_allclose(list(values.values()), expected)

    def test_prdc_zero_radius_uses_strict_boundary(self):
        a = np.zeros((3, 2))
        self.assertTrue(all(v == 0 for v in prdc(a, a, k=1).values()))

    def test_invalid_inputs(self):
        a = np.ones((2, 3))
        with self.assertRaises(ValueError):
            prdc(a, a, k=2)
        for bad in (a[:1], a.T, np.full((2, 3), np.nan)):
            with self.assertRaises(ValueError):
                fid(a, bad)


if __name__ == "__main__":
    unittest.main()
