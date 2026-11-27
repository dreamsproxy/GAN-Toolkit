import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from gan_toolkit import gradients


@unittest.skipUnless(find_spec("tensorflow"), "install the TensorFlow extra")
class GradientDiagnostics(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf

        self.tf = tf
        z = tf.keras.Input((1,))
        dense = tf.keras.layers.Dense(1, use_bias=False, kernel_initializer="ones")(z)
        self.generator = tf.keras.Model(z, tf.keras.layers.Reshape((1, 1, 1))(dense))
        x = tf.keras.Input((1, 1, 1))
        self.critic = tf.keras.Model(x, tf.keras.layers.Flatten()(x))
        self.noise = tf.ones((3, 1))

    def test_opposing_and_disconnected_terms(self):
        tf = self.tf

        def terms(**output):
            return {"opposing": tf.reduce_mean(output["fake"]), "constant": tf.constant(5.),
                    "zero": 0. * tf.reduce_mean(output["fake"])}

        result = gradients.analyze_gradients(self.generator, self.critic, self.noise, objective="wgan-gp", loss_terms=terms)
        self.assertEqual(result["combined_norm"], 0.)
        self.assertEqual(result["alignment_ratio"], 0.)
        self.assertEqual(result["terms"]["constant"]["gradient_status"], "disconnected")
        self.assertEqual(result["terms"]["zero"]["gradient_status"], "zero")
        cosines = {(row["first"], row["second"]): row["cosine"] for row in result["pairwise_cosines"]}
        self.assertEqual(cosines["adversarial", "opposing"], -1.)
        self.assertIsNone(cosines["constant", "zero"])
        weighted = gradients.analyze_gradients(self.generator, self.critic, self.noise, objective="wgan-gp",
                                               loss_terms=terms, weights={"opposing": -2.})
        self.assertEqual(weighted["combined_norm"], 3.)
        self.assertEqual(weighted["alignment_ratio"], 1.)
        self.assertEqual(weighted["terms"]["opposing"]["gradient_norm"], 2.)

    def test_zero_total_and_bad_weights(self):
        result = gradients.analyze_gradients(self.generator, self.critic, self.noise, weights={"adversarial": 0.})
        self.assertIsNone(result["alignment_ratio"])
        with self.assertRaisesRegex(ValueError, "Unknown term"):
            gradients.analyze_gradients(self.generator, self.critic, self.noise, weights={"typo": 0.})
        with self.assertRaisesRegex(ValueError, "floating-point scalar"):
            gradients.analyze_gradients(self.generator, self.critic, self.noise, loss_terms=lambda **kw: {"map": kw["fake"]})

    def test_example_module_and_deterministic_minibatch(self):
        parser = argparse.ArgumentParser()
        gradients.register(parser.add_subparsers(dest="command"))
        example = Path(__file__).resolve().parents[1] / "examples" / "gradient_objectives.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gen, disc = root / "generator.keras", root / "critic.keras"
            self.generator.save(gen)
            self.critic.save(disc)
            images = root / "images"
            images.mkdir()
            for i in range(3):
                Image.fromarray(np.full((1, 1), 30 * i, dtype=np.uint8)).save(images / f"{i}.png")
            out = root / "report.json"
            args = parser.parse_args(["gradients", str(gen), str(disc), "--real", str(images), "--loss-file", str(example),
                                      "--weight", "channel_mean=0.25", "--batch-size", "2", "--out", str(out)])
            gradients.run(args)
            first = json.loads(out.read_text())
            gradients.run(args)
            self.assertEqual(first, json.loads(out.read_text()))
            self.assertEqual(first["terms"]["channel_mean"]["weight"], 0.25)
            self.assertEqual(first["batch_size"], 2)
            self.assertEqual(len(first["image_ids"]), 2)
