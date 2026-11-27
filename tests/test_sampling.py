"""Public sampler tests using small, local, deterministic generators."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from PIL import Image

from gan_toolkit.sampling import sample_generator


@unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def model(self, name, channels, *, fixed_batch=None, offset=None):
        import tensorflow as tf

        z = tf.keras.Input(shape=(3 * channels,), batch_size=fixed_batch)
        output = tf.keras.layers.Reshape((1, 3, channels))(z)
        output = tf.keras.layers.Activation("tanh")(output)
        if offset is not None:
            output = tf.keras.layers.Rescaling(0.0, offset=offset)(output)
        path = self.root / f"{name}.keras"
        tf.keras.Model(z, output).save(path)
        return path

    def test_matched_latent_stream_and_remainder(self):
        a = self.model("epoch_1", 1)
        b = self.model("epoch_2", 1)
        first = self.root / "first"
        second = self.root / "second"
        ma = sample_generator(a, first, count=5, batch_size=2, seed=123)
        mb = sample_generator(b, second, count=5, batch_size=3, seed=123)
        expected_z = np.random.Generator(np.random.PCG64(123)).standard_normal((5, 3), dtype=np.float32)
        self.assertEqual(ma["latent_sha256"], hashlib.sha256(expected_z.astype("<f4").tobytes()).hexdigest())
        self.assertEqual(ma["latent_sha256"], mb["latent_sha256"])
        self.assertEqual(ma, json.loads((first / "sampling.json").read_text()))
        self.assertEqual(sorted(p.name for p in first.glob("*.png")), [f"{i:08d}.png" for i in range(5)])
        for file in first.glob("*.png"):
            with Image.open(file) as pic, Image.open(second / file.name) as twin:
                self.assertEqual(pic.mode, "L")
                np.testing.assert_array_equal(pic, twin)
        with self.assertRaises(FileExistsError):
            sample_generator(b, first, count=5)

    def test_fixed_batch_rgb_partial_and_declared_range(self):
        path = self.model("rgb", 3, fixed_batch=3, offset=0.5)
        output = self.root / "rgb_samples"
        result = sample_generator(path, output, count=4, batch_size=3, value_range="zero-one")
        self.assertEqual(result["image_shape"], [1, 3, 3])
        self.assertEqual(len(list(output.glob("*.png"))), 4)
        with Image.open(output / "00000003.png") as image:
            self.assertEqual(image.mode, "RGB")
            self.assertTrue(np.all(np.asarray(image) == 128))

    def test_failure_does_not_publish_or_damage_existing_files(self):
        path = self.model("bad", 3, offset=2.0)
        output = self.root / "output"
        with self.assertRaisesRegex(ValueError, "value_range"):
            sample_generator(path, output, count=3)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".gan-samples-*")), [])
        output.mkdir()
        old = output / "00000000.png"
        old.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            sample_generator(path, output, count=3)
        self.assertEqual(old.read_bytes(), b"original")

    def test_rgba_preserves_alpha(self):
        path = self.model("rgba", 4, offset=0.25)
        output = self.root / "rgba_samples"
        result = sample_generator(path, output, count=1, value_range="zero-one")
        self.assertEqual(result["image_shape"], [1, 3, 4])
        with Image.open(output / "00000000.png") as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.getpixel((0, 0)), (64, 64, 64, 64))
