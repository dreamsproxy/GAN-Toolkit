import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gan_toolkit import workspace_viewer as viewer


class ArtifactPreviewTests(unittest.TestCase):
    def test_history_summary_and_text_manifests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history = root / "history.json"
            history.write_text(json.dumps([{"epoch": 2, "critic_loss": 1.25}]))
            info, body = viewer.artifact_preview(history)
            self.assertIn("Last epoch 2", info)
            self.assertIn("Critic loss 1.25", info)
            self.assertIn('"epoch": 2', body)
            manifest = root / "manifest.yaml"
            manifest.write_text("images: train\n")
            self.assertEqual(viewer.artifact_preview(manifest)[1], "images: train\n")

    def test_large_metrics_preview_and_binary_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = root / "metrics.csv"
            report.write_bytes(b"x" * viewer.PREVIEW_BYTES + b"excluded-tail")
            _, body = viewer.artifact_preview(report)
            self.assertIn("Preview limited", body)
            self.assertNotIn("excluded-tail", body)
            model = root / "critic.keras"
            model.touch()
            with mock.patch.object(Path, "open", side_effect=AssertionError("binary read")):
                self.assertIn("Keras model", viewer.artifact_preview(model)[1])
            self.assertIn("critic.keras", viewer.artifact_preview(root)[1])

    def test_numeric_metrics_and_incomplete_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "metrics.json"
            report.write_text('{"fid": 3.25, "n_fake": 12}')
            self.assertIn("FID 3.25", viewer.artifact_preview(report)[0])
            report.write_text('{"fid":')
            self.assertEqual(viewer.artifact_preview(report)[1], '{"fid":')
