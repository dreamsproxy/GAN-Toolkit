import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gan_toolkit import comparison


class CheckpointComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.exports = self.root / "exports"
        self.real = self.root / "real"
        self.output = self.root / "scores"
        self.real.mkdir()
        for i in range(6):
            (self.real / f"{i}.png").touch()
        for epoch in (10, 2):
            folder = self.exports / f"epoch-{epoch}"
            folder.mkdir(parents=True)
            (folder / "generator.keras").touch()
        self.extractor = object()
        self.feature_matrix = np.arange(18, dtype=float).reshape(6, 3)
        self.reference = Mock(return_value=self.feature_matrix)
        self.fake_features = Mock(return_value=self.feature_matrix)
        self.build_model = Mock(return_value=self.extractor)
        for library, name, mock in (
            (comparison.features, "build_inception_model", self.build_model),
            (comparison.features, "extract_image_paths", self.reference),
            (comparison.features, "extract_features", self.fake_features),
        ):
            replacement = patch.object(library, name, mock)
            replacement.start()
            self.addCleanup(replacement.stop)

    def sample(self, checkpoint, destination, **settings):
        destination.mkdir()
        return {
            "model_sha256": checkpoint.parent.name,
            "latent_shape": [16],
            "latent_sha256": f"noise-{settings['seed']}-{settings['count']}",
        }

    def test_common_inputs_and_sorted_epochs(self):
        with patch.object(comparison.sampling, "sample_generator", side_effect=self.sample), \
             patch.object(comparison.critics, "load_critic", return_value=object()), \
             patch.object(comparison.critics, "score_image_directory",
                          return_value=np.zeros(6)) as scorer:
            manifest = comparison.compare_checkpoints(self.real, self.exports, self.output,
                                                      count=6, seed=11, critic="fixed.keras")
        self.build_model.assert_called_once()
        self.reference.assert_called_once()
        self.assertIs(self.reference.call_args.kwargs["model"], self.extractor)
        self.assertTrue(all(c.kwargs["model"] is self.extractor for c in self.fake_features.call_args_list))
        self.assertEqual(scorer.call_count, 3)  # One real pass and one fake pass per checkpoint.
        with (self.output / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["epoch"] for row in rows], ["2", "10"])
        self.assertEqual({row["latent_sha256"] for row in rows}, {"noise-11-6"})
        self.assertTrue(all(abs(float(row["fid"])) < 1e-9 for row in rows))
        self.assertTrue(all(float(row["roc_auc"]) == 0.5 for row in rows))
        self.assertEqual(json.loads((self.output / "comparison.json").read_text()), manifest)
        self.assertTrue((self.output / "epoch-10.json").is_file())

    def test_mismatched_latents_do_not_publish_partial_reports(self):
        def incompatible(checkpoint, destination, **settings):
            manifest = self.sample(checkpoint, destination, **settings)
            manifest["latent_sha256"] = checkpoint.parent.name
            return manifest

        with patch.object(comparison.sampling, "sample_generator", side_effect=incompatible):
            with self.assertRaisesRegex(ValueError, "different latent bank"):
                comparison.compare_checkpoints(self.real, self.exports, self.output, count=6)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".gan-comparison-*")), [])


if __name__ == "__main__":
    unittest.main()
