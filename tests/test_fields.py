import argparse
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from gan_toolkit import fields


class FieldsTests(unittest.TestCase):
    def test_alignment_recovers_affine_field_with_fractional_grid_shift(self):
        y, x = np.indices((4, 5), dtype=float)
        raw = 3 * y + 7 * x
        # Two input pixels span one field cell. Test positive and negative shifts on both axes.
        for dy, dx in [(1, -3), (-1, 3), (0, 0)]:
            with self.subTest(dy=dy, dx=dx):
                moved = 3 * (y - dy / 2) + 7 * (x - dx / 2)
                aligned, overlap = fields._align(moved, (8, 10), (dy, dx))
                expected = ((y + dy / 2 >= 0) & (y + dy / 2 <= 3)
                            & (x + dx / 2 >= 0) & (x + dx / 2 <= 4))
                np.testing.assert_array_equal(overlap, expected)
                np.testing.assert_allclose(aligned[expected], raw[expected])
                self.assertTrue(np.isnan(aligned[~expected]).all())

    def test_signed_translation_never_wraps(self):
        pixels = np.arange(12).reshape(3, 4, 1)
        out = fields._translate(pixels, -1, 2)
        np.testing.assert_array_equal(out[:, :, 0], [[0, 0, 4, 5], [0, 0, 8, 9], [0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "in view"):
            fields._translate(pixels, 3, 0)

    def test_rejects_nonspatial_and_ambiguous_outputs(self):
        for shape in [(1,), (1, 1), (1, 8), (1, 1, 1, 1), (1, 4, 3, 2)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "spatial"):
                fields._field(lambda *a, **k: np.zeros(shape), np.ones((8, 8, 1)), "zero-one")

    def test_select_spatial_head_in_batched_model(self):
        class MultiHead:
            output_names = ["score", "patch"]

            def __call__(self, batch, training):
                assert not training
                return [batch.mean(axis=(1, 2, 3)), batch[..., 0]]

        model = MultiHead()
        pixels = np.full((3, 5, 7, 1), 255, dtype=np.uint8)
        for selector in ("patch", "1"):
            raw = fields.field_batch(model, pixels, "minus-one-one", selector)
            np.testing.assert_array_equal(raw, np.ones((3, 5, 7)))
        with self.assertRaisesRegex(ValueError, "--field-output"):
            fields.field_batch(model, pixels, "zero-255")
        with self.assertRaisesRegex(ValueError, "spatial"):
            fields.field_batch(model, pixels, "zero-255", "score")
        with self.assertRaisesRegex(ValueError, "Unknown field output"):
            fields.field_batch(model, pixels, "zero-255", "2")

        def as_mapping(batch, training):
            return {"patch": batch, "score": batch.mean()}

        raw = fields.field_batch(as_mapping, pixels, "zero-one", "patch")
        np.testing.assert_array_equal(raw, np.ones((3, 5, 7)))

    def test_two_critics_share_scales_and_complete_reports(self):
        class SpatialCritic:
            input_shape = (None, 4, 6, 1)

            def __init__(self, gain):
                self.gain = gain

            def __call__(self, pixels, training):
                return self.gain * pixels[..., 0]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "picture&.png"
            Image.fromarray(np.arange(24, dtype="uint8").reshape(4, 6)).save(img)
            paths = [root / f"{name}.keras" for name in ("one", "two")]
            for p in paths:
                p.write_bytes(p.name.encode())
            parser = argparse.ArgumentParser()
            fields.register(parser.add_subparsers())
            args = parser.parse_args(["fields", str(img), str(root / "out"), "--critic", str(paths[0]),
                                      "--compare-critic", str(paths[1]), "--value-range", "zero-255"])
            with patch.object(fields, "load_critic", side_effect=[SpatialCritic(1), SpatialCritic(3)]):
                fields.run(args)
            report = json.loads((root / "out/fields.json").read_text())
            self.assertEqual(report["color_limits"]["raw"], 3 * 23)
            for critic in report["critics"]:
                self.assertEqual(critic["overlap_cells"], 20)
                self.assertEqual(critic["mean_absolute_difference"], 0)
            with np.load(root / "out/fields.npz", allow_pickle=False) as arrays:
                self.assertAlmostEqual(arrays["critic_1_centered"].mean(), 0)
                self.assertTrue(np.isnan(arrays["critic_1_difference"][:, -1]).all())
            html_report = (root / "out/fields.html").read_text()
            self.assertIn("picture&amp;.png", html_report)
            self.assertIn("data:image/png;base64,", html_report)
            with self.assertRaises(FileExistsError):
                fields.run(args)

    @unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
    def test_saved_patch_critic_inference(self):
        from tensorflow import keras

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            layer_input = keras.Input(shape=(6, 8, 3))
            field = keras.layers.Conv2D(1, 1, use_bias=False, kernel_initializer="ones")(layer_input)
            model = keras.Model(layer_input, field)
            model.save(root / "critic.keras")
            rng = np.random.default_rng(6)
            img = root / "pixels.png"
            Image.fromarray(rng.integers(0, 255, (6, 8, 3), dtype="uint8")).save(img)
            parser = argparse.ArgumentParser()
            fields.register(parser.add_subparsers())
            args = parser.parse_args(["fields", str(img), str(root / "out"), "--critic",
                                      str(root / "critic.keras"), "--shift-y", "-1", "--shift-x", "2"])
            fields.run(args)
            report = json.loads((root / "out/fields.json").read_text())
            self.assertEqual(report["critics"][0]["overlap_cells"], 5 * 6)
            self.assertAlmostEqual(report["critics"][0]["mean_absolute_difference"], 0, places=6)
