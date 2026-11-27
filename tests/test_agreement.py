import csv
import json
import tempfile
import unittest
from argparse import ArgumentParser
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gan_toolkit.agreement import agreement_report, pair_metrics, register


class TinyCritic:
    input_shape = (None, 2, 2, 1)

    def __init__(self, scale, offset):
        self.scale = scale
        self.offset = offset

    def __call__(self, batch, training):
        assert training is False
        return self.scale * batch + self.offset


class AgreementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calibration = self.image_pool("cal", [10, 20, 30, 40])
        self.heldout = self.image_pool("real", [12, 15, 35])
        self.generated = self.image_pool("gen", [1, 7, 200])
        model_a, model_b = self.root / "a.keras", self.root / "b.keras"
        model_a.write_bytes(b"original")
        model_b.write_bytes(b"affine")
        self.options = dict(critic=[("original", model_a), ("affine", model_b)],
                            pool=[("heldout", self.heldout), ("generated", self.generated)],
                            value_range="zero-255", batch_size=2, normalized_margin=0, raw_margin=1)

    def image_pool(self, name, values):
        directory = self.root / name
        directory.mkdir()
        for index, value in enumerate(values):
            Image.fromarray(np.full((2, 2), value, dtype=np.uint8)).save(directory / f"{index}.png")
        return directory

    def test_affine_critics_rank_and_standardize_but_do_not_agree_raw(self):
        output = self.root / "report"
        with patch("gan_toolkit.agreement.load_critic", side_effect=[TinyCritic(1, 0), TinyCritic(2, 6)]):
            report = agreement_report(self.calibration, output, **self.options)
        for pool in report["pools"].values():
            pair = pool["pairs"][0]
            self.assertFalse(pair["same_checkpoint"])
            self.assertEqual(pair["raw"]["fraction_within_margin"], 0)
            self.assertEqual(pair["normalized"]["fraction_within_margin"], 1)
            self.assertAlmostEqual(pair["spearman_rho"], 1)
        self.assertEqual(report["critics"]["original"]["median"], 25)
        self.assertEqual(report["critics"]["original"]["iqr"], 15)
        with (output / "paired_scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 20)
        first, second = [r for r in rows if r["pool"] == "heldout" and r["image_id"] == "0.png"]
        self.assertEqual(first["input_sha256"], second["input_sha256"])
        self.assertEqual([float(first["raw"]), float(second["raw"])], [12, 30])
        matrix = (output / report["matrix"]).read_text()
        self.assertIn("Raw 0.0%", matrix)
        self.assertIn("Normalized 100.0%", matrix)
        self.assertEqual(json.loads((output / "agreement.json").read_text()), report)
        with self.assertRaises(FileExistsError):
            agreement_report(self.calibration, output, **self.options)

    def test_flat_critic_and_rank_ties(self):
        output = self.root / "report"
        with patch("gan_toolkit.agreement.load_critic", side_effect=[TinyCritic(0, 3), TinyCritic(1, 0)]):
            report = agreement_report(self.calibration, output, **self.options)
        pair = report["pools"]["heldout"]["pairs"][0]
        self.assertIsNone(pair["spearman_rho"])
        self.assertIsNone(pair["normalized"])
        self.assertEqual(report["critics"]["original"]["normalization_status"], "zero_calibration_iqr")
        values = np.array([1., 1., 9.])
        ties = pair_metrics(values, -values, None, None, 2, 2)
        self.assertAlmostEqual(ties["spearman_rho"], -1.)
        self.assertAlmostEqual(ties["raw"]["fraction_within_margin"], 2 / 3)

    def test_calibration_leakage_and_incompatible_geometry_do_not_publish(self):
        output = self.root / "report"
        other_geometry = TinyCritic(1, 0)
        other_geometry.input_shape = (None, 3, 3, 1)
        with patch("gan_toolkit.agreement.load_critic", side_effect=[TinyCritic(1, 0), other_geometry]):
            with self.assertRaisesRegex(ValueError, "identical image sizes"):
                agreement_report(self.calibration, output, **self.options)
        Image.new("L", (2, 2), 10).save(self.heldout / "renamed.bmp")
        with patch("gan_toolkit.agreement.load_critic", return_value=TinyCritic(1, 0)):
            with self.assertRaisesRegex(ValueError, "overlap"):
                agreement_report(self.calibration, output, **self.options)
        self.assertFalse(output.exists())

    def test_arguments_and_invalid_margin(self):
        parser = ArgumentParser()
        register(parser.add_subparsers(dest="command"))
        args = parser.parse_args("agreement cal out --critic a c.keras --critic b b.keras --pool gen images".split())
        self.assertEqual(args.critic, [["a", "c.keras"], ["b", "b.keras"]])
        self.options["raw_margin"] = -1
        with self.assertRaisesRegex(ValueError, "margins"):
            agreement_report(self.calibration, self.root / "report", **self.options)

    @unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
    def test_load_saved_keras_critics(self):
        from tensorflow import keras

        critics = []
        for name, scale in [("first", 1), ("second", 4)]:
            inp = keras.Input((2, 2, 1))
            field = keras.layers.Rescaling(scale)(inp)
            path = self.root / f"{name}.keras"
            keras.Model(inp, field).save(path)
            critics.append((name, path))
        self.options["critic"] = critics
        self.options["reducer"] = "sum"
        report = agreement_report(self.calibration, self.root / "report", **self.options)
        self.assertEqual(report["critics"]["first"]["median"], 100)
        self.assertAlmostEqual(report["pools"]["generated"]["pairs"][0]["normalized"]["fraction_within_margin"], 1)


if __name__ == "__main__":
    unittest.main()
