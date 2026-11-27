import argparse
import csv
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from gan_toolkit import timeline


class TimelineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.parser = argparse.ArgumentParser()
        timeline.register(self.parser.add_subparsers())
        for group, base in (("real", 12), ("generated", 4)):
            pool = self.root / group
            pool.mkdir()
            for i in range(3):
                first = np.full((4, 4), base + i, dtype=np.uint8)
                Image.fromarray(first).save(pool / f"{i}.png")
        self.exports = self.root / "exports"
        for folder, name in (("epoch-11", "critic.keras"), ("2", "c_model.keras")):
            p = self.exports / folder / name
            p.parent.mkdir(parents=True)
            p.write_bytes(folder.encode())
        self.output = self.root / "report"

    def args(self, *options):
        return self.parser.parse_args(["timeline", str(self.root / "real"), str(self.root / "generated"),
                                       str(self.output), *map(str, options)])

    @staticmethod
    def model(shift=0):
        class Model:
            input_shape = (None, 4, 4, 1)

            def __call__(self, images, training):
                assert not training
                return images + shift
        return Model()

    def test_numbers_on_analytic_fields_and_undefined_denominators(self):
        spike = np.zeros((3, 3))
        spike[1, 1] = 1
        values = timeline.field_statistics(np.array([spike, np.full_like(spike, 3), spike * 0]), "sum")
        np.testing.assert_allclose(values["score"], [1, 27, 0])
        np.testing.assert_allclose(values["dc_fraction"][:2], [1 / 9, 1])
        self.assertTrue(np.isnan(values["dc_fraction"][2]))
        self.assertTrue(np.isnan(values["centered_entropy"][1:]).all())
        self.assertAlmostEqual(values["centered_entropy"][0], (np.log(2) + 0.5 * np.log(8)) / np.log(9))
        np.testing.assert_allclose(values["laplacian_energy"], [16, 0, 0])
        np.testing.assert_allclose(values["total_variation"], [2 / 3, 0, 0])
        line = timeline.field_statistics(np.array([[[-1., 1.]]]), "mean")
        self.assertEqual(line["centered_entropy"][0], 1)
        self.assertEqual(line["total_variation"][0], 2)
        self.assertTrue(np.isnan(line["laplacian_energy"][0]))

    def test_epoch_order_matched_pixels_and_common_drift(self):
        with patch.object(timeline, "load_critic", side_effect=[self.model(), self.model(7)]):
            timeline.run(self.args("--exports", self.exports, "--batch-size", 2, "--value-range", "zero-255"))
        r = json.loads((self.output / "timeline.json").read_text())
        checkpoints = r["checkpoints"]
        self.assertEqual([c["epoch"] for c in checkpoints], [2, 11])
        self.assertEqual([c["gap"] for c in checkpoints], [8, 8])
        self.assertEqual([c["midpoint"] for c in checkpoints], [9, 16])
        self.assertEqual(checkpoints[0]["defined_counts"]["real"]["centered_entropy"], 0)
        self.assertIsNone(checkpoints[0]["real"]["centered_entropy"])
        with (self.output / "timeline-images.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["input_sha256"], hashlib.sha256(bytes([12]) * 16).hexdigest())
        self.assertEqual([(v["image_id"], v["input_sha256"]) for v in rows[:6]],
                         [(v["image_id"], v["input_sha256"]) for v in rows[6:]])
        self.assertTrue((self.output / "timeline.html").is_file())
        with (self.output / "timeline.csv").open(newline="") as f:
            self.assertEqual([row["real_score"] for row in csv.DictReader(f)], ["13.0", "20.0"])
        with self.assertRaises(FileExistsError):
            timeline.run(self.args("--exports", self.exports))

    def test_fixed_batches_preserve_companions_and_exclude_padding(self):
        class BatchCritic:
            def __init__(self, batch):
                self.input_shape = (batch, 4, 4, 1)
                self.seen = []

            def __call__(self, pixels, training):
                if self.input_shape[0] is not None:
                    assert len(pixels) == self.input_shape[0]
                self.seen.append(pixels[:, 0, 0, 0].tolist())
                return pixels + pixels.mean(axis=0)

        first, second = BatchCritic(2), BatchCritic(None)
        with patch.object(timeline, "load_critic", side_effect=[first, second]):
            timeline.run(self.args("--exports", self.exports, "--batch-size", 3, "--value-range", "zero-255"))
        self.assertEqual(first.seen, [[12, 13], [14, 14], [4, 5], [6, 6]])
        self.assertEqual(first.seen, second.seen)
        report = json.loads((self.output / "timeline.json").read_text())
        self.assertEqual(report["settings"]["effective_batch_size"], 2)
        for entry in report["checkpoints"]:
            self.assertAlmostEqual(entry["real"]["score"], (24.5 + 25.5 + 28) / 3)
            self.assertEqual(entry["defined_counts"]["real"]["score"], 3)
        other = self.root / "incompatible"
        args = self.args("--exports", self.exports, "--batch-size", 3)
        args.output_dir = other
        with patch.object(timeline, "load_critic", side_effect=[BatchCritic(None), BatchCritic(2)]), \
                self.assertRaisesRegex(ValueError, "--batch-size 2"):
            timeline.run(args)
        self.assertFalse(other.exists())

    def test_ambiguous_epochs_and_explicit_order(self):
        copy = self.exports / "epoch-002" / "critic.keras"
        copy.parent.mkdir()
        copy.touch()
        with self.assertRaisesRegex(ValueError, "Duplicate checkpoint"):
            timeline._checkpoints(self.exports, None)
        p = self.exports / "2" / "c_model.keras"
        pair = timeline._checkpoints(None, [("late", p), ("early", p)])
        self.assertEqual([c[0] for c in pair], ["late", "early"])
        with self.assertRaisesRegex(ValueError, "unique"):
            timeline._checkpoints(None, [("one", p), ("one", p)])

    def test_changed_inputs_or_geometry_do_not_publish_partial_report(self):
        changed = self.model()
        changed.input_shape = (None, 5, 4, 1)
        with patch.object(timeline, "load_critic", side_effect=[self.model(), changed]), \
                self.assertRaisesRegex(ValueError, "geometry"):
            timeline.run(self.args("--exports", self.exports))
        self.assertFalse(self.output.exists())

        def loader(path):
            if path.parent.name == "epoch-11":
                Image.fromarray(np.full((4, 4), 251, dtype=np.uint8)).save(self.root / "real/1.png")
            return self.model()
        with patch.object(timeline, "load_critic", side_effect=loader), \
                self.assertRaisesRegex(ValueError, "changed between checkpoints"):
            timeline.run(self.args("--exports", self.exports))
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
    def test_serialized_spatial_checkpoint(self):
        from tensorflow import keras

        x = keras.Input((4, 4, 1))
        y = keras.layers.Conv2D(1, 1, kernel_initializer="ones", bias_initializer="zeros", name="map")(x)
        critic = keras.Model(x, {"map": y, "score": keras.layers.GlobalAveragePooling2D()(y)})
        model = self.root / "frozen.keras"
        critic.save(model)
        timeline.run(self.args("--critic", "fixed", model, "--field-output", "map", "--value-range", "zero-255",
                               "--reducer", "sum", "--limit", 2, "--seed", 11))
        data = json.loads((self.output / "timeline.json").read_text())
        self.assertEqual(data["checkpoints"][0]["gap"], 8 * 16)
        self.assertEqual(data["pools"]["real"]["count"], 2)
        self.assertEqual(data["settings"]["field_output"], "map")


if __name__ == "__main__":
    unittest.main()
