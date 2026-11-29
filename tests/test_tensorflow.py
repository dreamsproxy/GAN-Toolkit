"""Offline CPU integration checks for model loading, training, and inference."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from textwrap import dedent

import numpy as np
from PIL import Image


@unittest.skipUnless(find_spec("tensorflow") is not None, "install the TensorFlow extra")
class TensorFlowIntegration(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf

        self.tf = tf
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.images = self.root / "data"
        self.images.mkdir()
        rng = np.random.default_rng(5)
        for index in range(5):
            pixels = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(self.images / f"{index}.png")

    def test_train_export_score_and_resume(self):
        from gan_toolkit.critics import load_critic, score_image_directory
        from gan_toolkit.training import train

        run = self.root / "logistic"
        options = dict(template="mlp", image_size=8, channels=3, latent_dim=4,
                       batch_size=2, seed=11)
        with self.tf.device("/CPU:0"):
            first = train(self.images, run, epochs=1, **options)
            self.assertEqual(first["epochs_completed"], 1)
            generator = self.tf.keras.models.load_model(run / "generator.keras", compile=False)
            latents = np.ones((2, 4), dtype=np.float32)
            first_batch = generator(latents, training=False).numpy()
            self.assertEqual(first_batch.shape, (2, 8, 8, 3))
            self.assertTrue(np.all(np.isfinite(first_batch)))
            scores = score_image_directory(load_critic(run / "critic.keras"), self.images,
                                           batch_size=2, reducer="mean")
            self.assertEqual(scores.shape, (5,))
            self.assertTrue(np.all(np.isfinite(scores)))

            # A v0.3 run has no input path or critic shape in its metadata.
            metadata = json.loads((run / "run.json").read_text())
            self.assertEqual(metadata.pop("data_dir"), str(self.images))
            self.assertEqual(metadata.pop("critic_output_shape"), [1])
            (run / "run.json").write_text(json.dumps(metadata))
            resumed = train(self.images, run, epochs=2, resume=True, **options)
            self.assertEqual(resumed["epochs_completed"], 2)
            trained = self.tf.keras.models.load_model(run / "generator.keras", compile=False)
            resumed_batch = trained(latents, training=False).numpy()
            self.assertFalse(np.array_equal(resumed_batch, first_batch))
            continuous = self.root / "continuous"
            train(self.images, continuous, epochs=2, **options)
            reference = self.tf.keras.models.load_model(continuous / "generator.keras", compile=False)
            np.testing.assert_allclose(resumed_batch, reference(latents, training=False), atol=1e-6)
        history = json.loads((run / "history.json").read_text())
        self.assertEqual([row["epoch"] for row in history], [1, 2])

    def test_user_defined_zero_argument_factories_and_saved_pair(self):
        from gan_toolkit.critics import load_critic, score_image_directory
        from gan_toolkit.training import train

        model_file = self.root / "experimental_model.py"
        model_file.write_text(dedent("""
            from tensorflow import keras

            def generator():
                z = keras.Input((4,))
                pixels = keras.layers.Dense(8 * 8 * 3, activation="tanh")(z)
                return keras.Model(z, keras.layers.Reshape((8, 8, 3))(pixels))

            def critic():
                image = keras.Input((8, 8, 3))
                field = keras.layers.Conv2D(1, 1)(image)
                return keras.Model(image, field)
        """), encoding="utf-8")

        run = self.root / "wgan"
        with self.tf.device("/CPU:0"):
            trained = train(self.images, run, model_file=model_file, objective="wgan-gp",
                            score_reduction="sum", epochs=1, batch_size=2)
            self.assertEqual(trained["epochs_completed"], 1)
            critic = load_critic(run / "critic.keras")
            sums = score_image_directory(critic, self.images, reducer="sum")
            means = score_image_directory(critic, self.images, reducer="mean")
            np.testing.assert_allclose(sums, 64 * means, rtol=1e-5, atol=1e-5)
            warm = train(self.images, self.root / "from_keras", generator_path=run / "generator.keras",
                         critic_path=run / "critic.keras", epochs=1, batch_size=2)
            self.assertEqual(warm["epochs_completed"], 1)


if __name__ == "__main__":
    unittest.main()
