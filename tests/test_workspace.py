import json
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest.mock import patch

from gan_toolkit.workspace import scan_workspace


class WorkspaceDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def write(self, name, content=""):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_partial_runs_and_checkpoint_order_with_unrelated_reports(self):
        newer = self.write("runs/alpha/exports/epoch-10/critic.keras")
        older = self.write("runs/alpha/exports/epoch-2/generator.keras")
        self.write("old project/00000004/c_model.keras")
        self.write("old project/00000004/g_model.keras")
        self.write("other/run.json", '{"template":"mlp"}')
        self.write("runs/alpha/history.json", "[]")
        stray = self.write("reports/orphan.csv")
        result = scan_workspace(self.root)
        self.assertEqual([r.path.name for r in result.runs], ["old project", "other", "alpha"])
        alpha = result.runs[-1]
        self.assertEqual([s.epoch for s in alpha.checkpoints], [2, 10])
        self.assertEqual(alpha.checkpoints[0].generator, older)
        self.assertIsNone(alpha.checkpoints[0].critic)
        self.assertEqual(alpha.checkpoints[1].critic, newer)
        self.assertIn(stray, {asset.path for asset in result.assets})
        self.assertNotIn(stray, {a.path for r in result.runs for a in r.assets})
        self.assertEqual(result.runs[1].metadata["template"], "mlp")

    def test_generated_manifests_explicit_paths_only_and_fixed_pools(self):
        model = self.write("runs/a/generator.keras", "do not deserialize")
        self.write("runs/a/run.json", json.dumps({"data_dir": str(self.root / "fruit")}))
        self.write("runs/b/generator.keras")
        self.write("fruit/orange/one.jpg")
        self.write("fruit/red/two.jpg")
        self.write("data/validation/class-a/x.png")
        self.write("data/validation/class-b/y.png")
        self.write("samples/a/sampling.json", json.dumps({"model_path":str(model)}))
        self.write("samples/a/0000.png")
        self.write("samples/old/sampling.json", json.dumps({"model_file":"generator.keras","model_sha256":"hash"}))
        self.write("samples/old/0000.png")
        metrics = self.write("reports/heldout.json", json.dumps({"fid":4, "fake":"samples/a"}))
        result = scan_workspace(self.root)
        manifest = next(a for a in result.runs[0].assets if a.role == "sample")
        self.assertEqual(manifest.model_path, str(model))
        self.assertEqual(manifest.file_mtime_ns, (self.root / "samples/a/sampling.json").stat().st_mtime_ns)
        self.assertIn(metrics, {a.path for a in result.runs[0].assets})
        self.assertNotIn(metrics, {a.path for a in result.runs[1].assets})
        observed = {(a.path.relative_to(self.root).as_posix(), a.role)
                    for a in result.assets if a.kind == "images"}
        self.assertEqual(observed, {("samples/a", "generated"), ("samples/old", "generated"),
                                    ("data/validation", "real"), ("fruit", "train")})
        self.assertEqual({a.path for a in result.runs[0].assets if a.kind == "images"},
                         {self.root / "samples/a", self.root / "fruit"})
        self.assertFalse(any(a.kind == "images" for a in result.runs[1].assets))

    def test_external_reports_strong_identity_and_cache_listing(self):
        self.write("run A/critic.keras")
        self.write("run B/critic.keras")
        model = "run A/critic.keras"
        html = self.write("results/sub/fields.html")
        manifest = self.write("results/sub/fields.json", json.dumps({"critics":[{"model":model}]}))
        self.write("results/sub/fields.npz")
        self.write("results/auc.json", json.dumps({"roc_auc": .5, "inputs":{"model":model}}))
        self.write("other/report.json", json.dumps({"roc_auc": .5, "inputs":{"model":"critic.keras"}}))
        self.write("cache/demo.npz")
        self.write("run A/first-failure/failure.json")
        self.write("run A/analysis/corruption.json")
        self.write("run A/analysis/pairs/00001.npz")
        result = scan_workspace(self.root)
        first = result.runs[0]
        self.assertEqual(first.path.name, "run A")
        self.assertIn((html, "fields"), {(a.path, a.role) for a in first.assets if a.kind == "report"})
        self.assertIn((manifest, "manifest"), {(a.path, a.kind) for a in first.assets})
        self.assertEqual({a.path for a in first.assets if a.role=="auc"},{self.root/"results/auc.json"})
        self.assertEqual([a.path for a in result.assets if a.kind=="cache"],[self.root/"cache/demo.npz"])
        self.assertEqual([a.path for a in first.assets if a.kind=="failure"], [self.root/"run A/first-failure"])
        self.assertFalse(any(a.kind=="report" for a in result.runs[1].assets))

    def test_comparison_epoch_metrics_are_data_in_manual_and_managed_bundles(self):
        self.write("run/generator.keras")
        for folder in ("manual comparison", "analysis/compare/attempt-a"):
            self.write(f"run/{folder}/comparison.json", "{}")
            self.write(f"run/{folder}/summary.csv", "epoch,fid")
            self.write(f"run/{folder}/epoch-0001.json", json.dumps({"fid": 1, "epoch": 1, "checkpoint": "epoch-0001"}))
        standalone = self.write("run/final-metrics.json", json.dumps({"fid": 3, "fake": "images"}))
        result = scan_workspace(self.root)
        assets = result.runs[0].assets
        self.assertEqual({a.path for a in assets if a.role == "evaluate"}, {standalone})
        epochs = [a for a in assets if a.path.name == "epoch-0001.json"]
        self.assertEqual(len(epochs), 2)
        self.assertTrue(all((a.kind, a.role) == ("data", "compare") for a in epochs))

    def test_does_not_open_model_or_image_data_or_follow_file_symlinks(self):
        model = self.write("r/critic.keras")
        image = self.write("images/heldout/z.jpg")
        self.write("r/run.json", "{bad json")
        try:
            (self.root / "loop").symlink_to(self.root, target_is_directory=True)
            (self.root / "r/generator.keras").symlink_to(model)
        except OSError:
            self.skipTest("symlinks unavailable")
        original = Path.open
        def checked(path, *args, **kwargs):
            self.assertNotIn(path, {model, image})
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", checked):
            result = scan_workspace(self.root)
        self.assertEqual(len(result.runs), 1)
        self.assertIsNone(result.runs[0].generator)
        self.assertEqual(result.runs[0].metadata, {})
        self.assertEqual(len([a for a in result.assets if a.kind == "images"]), 1)
        with self.assertRaises(CancelledError):
            scan_workspace(self.root, cancelled=lambda: True)
