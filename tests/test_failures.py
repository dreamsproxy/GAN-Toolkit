import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


@unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
class FirstFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        for i in range(8):
            image = np.full((4, 4), 3 * i, dtype=np.uint8)
            Image.fromarray(image).save(self.data / f"{i}.png")

    def test_seventh_critic_batch_restores_exact_inputs_and_first_bundle(self):
        from gan_toolkit import training
        from gan_toolkit.failures import replay

        options = dict(template="mlp", epochs=1, image_size=4, channels=1, latent_dim=2,
                       objective="wgan-gp", batch_size=1, record_failures=True)
        run = self.root / "run"
        calls = []
        original = training.load_image_batch

        def inject_nan(paths, size, **kwargs):
            calls.append(paths[0].name)
            pixels = original(paths, size, **kwargs)
            if len(calls) == 7:
                pixels[0, 0, 0, 0] = np.nan
            return pixels

        with patch.object(training, "load_image_batch", inject_nan):
            with self.assertRaisesRegex(ValueError, "epoch 1, batch 7, critic"):
                training.train(self.data, run, **options)
        bundle = run / "first-failure"
        manifest = (bundle / "failure.json").read_bytes()
        meta = json.loads(manifest)
        self.assertEqual(meta["image_ids"], [calls[-1]])
        self.assertEqual(meta["dataset_indices"], [int(calls[-1].split(".")[0])])
        with np.load(bundle / "inputs.npz") as inputs:
            self.assertEqual(inputs["alpha"].shape, (1, 1, 1, 1))
            self.assertEqual(inputs["noise"].shape, (1, 2))
            self.assertTrue(np.isnan(inputs["real"][0, 0, 0, 0]))
        with np.load(bundle / "state.npz") as state:
            self.assertEqual(int(state["critic_optimizer_0"]), 6)
            self.assertEqual(int(state["generator_optimizer_0"]), 6)
        calls.clear()
        with patch.object(training, "load_image_batch", inject_nan):
            with self.assertRaisesRegex(ValueError, "epoch 1, batch 7"):
                training.train(self.data, run, resume=True, **options)
        self.assertEqual(manifest, (bundle / "failure.json").read_bytes())
        self.data.rename(self.root / "moved")
        report = replay(bundle)
        self.assertTrue(report["reproduced"])
        self.assertEqual(report["replayed"], report["recorded"])
        self.assertEqual(report["observed_failure"], "component/real_score")

    def test_generator_failure_keeps_successful_critic_update_and_factory_fallback(self):
        from gan_toolkit.failures import replay
        from gan_toolkit.training import train

        factory = self.root / "custom.py"
        factory.write_text(dedent("""
            import tensorflow as tf
            from tensorflow import keras
            class BadTrainingLayer(keras.layers.Layer):
                def call(self, x, training=False):
                    if training:
                        return tf.debugging.check_numerics(x * float("nan"), "Injected model failure")
                    return x

            def generator():
                z = keras.Input((2,))
                x = keras.layers.Dense(16)(z)
                x = BadTrainingLayer()(x)
                return keras.Model(z, keras.layers.Reshape((4, 4, 1))(x))

            def critic():
                x = keras.Input((4, 4, 1))
                return keras.Model(x, keras.layers.Conv2D(1, 1)(x))
        """))
        run = self.root / "run"
        with self.assertRaisesRegex(ValueError, "epoch 1, batch 1, generator"):
            train(self.data, run, model_file=factory, epochs=1, batch_size=2, record_failures=True)
        bundle = run / "first-failure"
        with np.load(bundle / "inputs.npz") as inputs:
            self.assertEqual(set(inputs.files), {"real", "noise"})
        with np.load(bundle / "state.npz") as state:
            self.assertEqual(int(state["critic_optimizer_0"]), 1)
            self.assertEqual(int(state["generator_optimizer_0"]), 0)
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            replay(bundle)
        report = replay(bundle, model_file=factory)
        self.assertTrue(report["reproduced"])
        self.assertEqual(report["observed_failure"], "tensorflow/CheckNumerics")
        self.assertIn("Injected model failure", report["replayed"]["tensorflow_error"])

    def test_clean_recorded_run_resumes_without_recording(self):
        from gan_toolkit.training import train

        run = self.root / "healthy"
        options = dict(template="mlp", image_size=4, channels=1, latent_dim=2, batch_size=4)
        train(self.data, run, epochs=1, record_failures=True, **options)
        self.assertFalse((run / "first-failure").exists())
        train(self.data, run, epochs=2, resume=True, **options)
        self.assertEqual(len(json.loads((run / "history.json").read_text())), 2)
