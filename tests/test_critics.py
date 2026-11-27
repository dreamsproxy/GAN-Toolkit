import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gan_toolkit.critics import critic_report, load_scores


def pairwise_auc(real, fake):
    difference = np.subtract.outer(real, fake)
    return np.mean((difference > 0) + 0.5 * (difference == 0))


class CriticTests(unittest.TestCase):
    def test_ties_orientation_and_roc_thresholds(self):
        real = np.array([0.8, 0.2, 0.2])
        fake = np.array([0.2, 0.7])
        for high in (True, False):
            with self.subTest(higher_is_real=high):
                report = critic_report(real, fake, higher_is_real=high)
                expected = pairwise_auc(real, fake) if high else pairwise_auc(-real, -fake)
                self.assertAlmostEqual(report["roc_auc"], expected)
                roc = report["roc"]
                self.assertIsNone(roc["thresholds"][0])
                select = np.greater_equal if high else np.less_equal
                for threshold, tpr, fpr in zip(roc["thresholds"][1:], roc["tpr"][1:], roc["fpr"][1:]):
                    self.assertAlmostEqual(tpr, select(real, threshold).mean())
                    self.assertAlmostEqual(fpr, select(fake, threshold).mean())
                json.dumps(report, allow_nan=False)
        self.assertEqual(critic_report([0, 0], [0, 0])["roc_auc"], 0.5)

    def test_bootstrap_matches_independent_stratified_pair_counts(self):
        real = np.array([2, 2, 1, 0])
        fake = np.array([1, -1, 2])
        rng = np.random.default_rng(17)
        resampled = [
            pairwise_auc(rng.choice(real, size=len(real)), rng.choice(fake, size=len(fake)))
            for _ in range(64)
        ]
        interval = critic_report(real, fake, bootstrap=64, seed=17)["roc_auc_ci95"]
        np.testing.assert_allclose([interval["low"], interval["high"]], np.percentile(resampled, [2.5, 97.5]))

    def test_explicit_probability_semantics(self):
        real, fake = [0.2, 0.1], [0.5]
        report = critic_report(real, fake, probabilities=True, higher_is_real=False)
        self.assertEqual(report["roc_auc"], 1.0)
        probs = report["probabilities"]
        self.assertAlmostEqual(probs["mean_p_real_on_real"], 0.85)
        self.assertAlmostEqual(probs["brier_score"], (0.2**2 + 0.1**2 + 0.5**2) / 3)
        with self.assertRaisesRegex(ValueError, "Probability"):
            critic_report([-2], [5], probabilities=True)

    def test_bad_scores_rejected(self):
        for bad in [[], [float("nan")], [[1, 2]]]:
            with self.subTest(scores=bad), self.assertRaises(ValueError):
                critic_report(bad, [1])

    def test_score_file_formats(self):
        expected = [0.5, 2.0]
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            csv_path = directory / "scores.csv"
            csv_path.write_text("path,score\na.png,0.5\nb.png,2\n", encoding="utf-8")
            txt = directory / "scores.txt"
            txt.write_text("0.5\n2\n", encoding="utf-8")
            binary = directory / "scores.npy"
            np.save(binary, np.array(expected)[:, None])
            for path in [csv_path, txt, binary]:
                with self.subTest(path=path.name):
                    np.testing.assert_array_equal(load_scores(path), expected)
