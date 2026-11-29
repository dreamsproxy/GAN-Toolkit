import json
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from gan_toolkit.cli import parser_for_cli
from gan_toolkit.workspace import Asset, Checkpoint, Run, Workspace
from gan_toolkit.workspace_plan import Inputs, build_plan, current, infer_inputs, record_success, unchanged


class WorkspacePlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="plan with spaces ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "runs" / "demo"
        self.folder.mkdir(parents=True)
        self.real = self.images("data/validation")
        self.train = self.images("data/train")
        self.fake = self.images("samples/fake")
        gen = self.folder / "generator.keras"
        gen.write_bytes(b"test fixture")
        critic = self.folder / "critic.keras"
        config = {"module": "keras.layers", "class_name": "Conv2D", "config": {
            "name": "map", "filters": 1, "padding": "same", "data_format": "channels_last",
            "strides": [1, 1], "kernel_size": [3, 3], "dilation_rate": [1, 1]},
            "build_config": {"input_shape": [None, 8, 8, 2]}}
        with zipfile.ZipFile(critic, "w") as archive:
            archive.writestr("config.json", json.dumps({"config": {"output_layers": ["map", 0, 0],
                                                                   "layers": [config]}}))
        epochs = []
        for epoch in (3, 11):
            folder = self.folder / "exports" / f"epoch-{epoch}"
            folder.mkdir(parents=True)
            c, g = folder / "critic.keras", folder / "generator.keras"
            c.write_bytes(b"test checkpoint")
            g.write_bytes(b"test checkpoint")
            epochs.append(Checkpoint(folder, epoch, g, c))
        self.run = Run(self.folder, gen, critic, tuple(epochs), metadata={"objective": "wgan-gp", "score_reduction": "sum"})
        self.workspace = Workspace(self.root, (self.run,), (Asset(self.real, "images", "real"),
                                                           Asset(self.train, "images", "train")))
        self.inputs = Inputs(real=self.real, train=self.train, seed=6, count=3)

    def images(self, name):
        path = self.root / name
        path.mkdir(parents=True)
        for i in range(4):
            (path / f"{i}.png").write_bytes(f"{name}/{i}".encode())
        return path

    def plan(self, **opts):
        return {a.key: a for a in build_plan(self.workspace, self.run, replace(self.inputs, **opts))}

    def test_action_arguments_parse_and_share_dependencies(self):
        actions = self.plan()
        parser = parser_for_cli()
        for action in actions.values():
            with self.subTest(action=action.key):
                self.assertEqual(action.status, "ready", action.reason)
                self.assertEqual(str(action.output), str(action.output.resolve()))
                parser.parse_args(action.argv)
        self.assertEqual(actions["fake-features"].dependencies, ("sample",))
        self.assertEqual(set(actions["evaluate"].dependencies), {"fake-features", "real-features"})
        self.assertEqual(actions["timeline"].dependencies, ("sample",))
        grad = parser.parse_args(actions["gradients"].argv)
        self.assertEqual((grad.reducer, grad.objective), ("sum", "wgan-gp"))
        self.assertEqual(parser.parse_args(actions["compare"].argv).count, 3)
        self.assertFalse((self.folder / "analysis").exists())

    def test_no_ambiguous_input_inference(self):
        resolved = infer_inputs(self.workspace, self.run)
        self.assertEqual((resolved.real, resolved.train, resolved.generated), (self.real, self.train, None))
        ws = replace(self.workspace, assets=(*self.workspace.assets, Asset(self.fake, "images", "real")))
        self.assertIsNone(infer_inputs(ws, self.run).real)
        ws = replace(self.workspace, runs=(*self.workspace.runs, Run(self.root / "different")))
        self.assertEqual(infer_inputs(ws, self.run), Inputs())
        alias = self.plan(real=self.train)
        self.assertEqual(alias["neighbors"].status, "blocked")
        self.assertEqual(self.plan(generated=self.real)["auc"].status, "blocked")
        manual = self.plan(generated=self.fake)
        self.assertEqual(manual["sample"].status, "blocked")
        self.assertEqual(manual["fake-features"].dependencies, ())

    def test_recorded_training_dataset_scopes_inferred_holdout(self):
        self.run = replace(self.run, metadata={"data_dir": str(self.train)})
        other = self.images("another-dataset/validation")
        ws = replace(self.workspace, assets=(Asset(other, "images", "real"),))
        self.assertIsNone(infer_inputs(ws, self.run).real)
        ws = replace(ws, assets=(*ws.assets, Asset(self.real, "images", "real")))
        self.assertEqual(infer_inputs(ws, self.run).real, self.real)

    def test_generated_pool_requires_matching_generator_or_an_explicit_choice(self):
        from gan_toolkit.workspace import scan_workspace
        early = self.images("runs/demo/samples/early")
        final = self.images("runs/demo/samples/final")
        (early / "sampling.json").write_text(json.dumps({"model_path": str(self.run.checkpoints[0].generator)}))
        manifest = final / "sampling.json"
        def inferred():
            workspace = scan_workspace(self.root)
            run = next(r for r in workspace.runs if r.path == self.folder)
            return infer_inputs(workspace, run).generated
        self.assertIsNone(inferred())
        manifest.write_text(json.dumps({"model_file": "generator.keras"}))
        self.assertIsNone(inferred())
        manifest.write_text(json.dumps({"model_path": str(self.run.generator)}))
        self.assertEqual(inferred(), final)
        later = manifest.stat().st_mtime_ns + 5_000_000_000
        os.utime(self.run.generator, ns=(later, later))
        self.assertIsNone(inferred())
        critic_run = replace(self.run, generator=None, checkpoints=(), assets=(Asset(early, "images", "generated"),))
        self.assertEqual(infer_inputs(self.workspace, critic_run).generated, early)

    def test_new_export_invalidates_compare_until_workspace_refreshes(self):
        old = self.plan()["compare"]
        self.assertTrue(unchanged(old))
        added = self.folder / "exports" / "epoch-17"
        added.mkdir()
        generator = added / "generator.keras"
        generator.write_bytes(b"new checkpoint")
        self.assertFalse(unchanged(old))
        self.assertEqual(self.plan()["compare"].status, "blocked")
        self.run = replace(self.run, checkpoints=(*self.run.checkpoints, Checkpoint(added, 17, generator)))
        fresh = self.plan()["compare"]
        self.assertEqual(fresh.status, "ready")
        self.assertNotEqual(fresh.signature, old.signature)

    def test_preexisting_reports_are_visible_without_being_verified_outputs(self):
        older = self.folder / "prior" / "evaluate.json"
        managed = self.folder / "analysis" / "auc" / ("a" * 20) / "report.json"
        compare_epoch = self.folder / "analysis" / "compare" / ("b" * 20 + "-2") / "result" / "epoch-0001.json"
        self.run = replace(self.run, assets=(Asset(compare_epoch, "report", "evaluate"), Asset(managed, "report", "auc")))
        self.assertIsNone(self.plan()["evaluate"].prior_report)
        self.run = replace(self.run, assets=(*self.run.assets, Asset(older, "report", "evaluate")))
        actions = self.plan()
        self.assertEqual(actions["evaluate"].prior_report, older)
        self.assertEqual(actions["evaluate"].status, "ready")
        self.assertIsNone(actions["auc"].prior_report)

    def test_score_reduction_override_is_scoped_to_scoring_workflows(self):
        parser = parser_for_cli()
        recorded = self.plan()
        over = self.plan(reducer="mean")
        for key in ("auc", "gradients", "timeline"):
            self.assertEqual(parser.parse_args(recorded[key].argv).reducer, "sum")
            self.assertEqual(parser.parse_args(over[key].argv).reducer, "mean")
            self.assertNotEqual(recorded[key].signature, over[key].signature)
        self.assertEqual(recorded["evaluate"].signature, over["evaluate"].signature)
        self.run = replace(self.run, metadata={})
        self.assertEqual(parser.parse_args(self.plan()["auc"].argv).reducer, "mean")
        self.assertEqual(parser.parse_args(self.plan(reducer="sum")["auc"].argv).reducer, "sum")
        with self.assertRaisesRegex(ValueError, "mean or sum"):
            self.plan(reducer="invalid")

    def test_opaque_or_partial_model_and_spatial_override(self):
        self.run.critic.write_bytes(b"opaque critic")
        self.run = replace(self.run, metadata={})
        actions = self.plan()
        self.assertEqual(actions["corruption"].status, "blocked")
        self.assertEqual(actions["gradients"].status, "blocked")
        self.assertEqual(actions["auc"].status, "ready")
        self.assertEqual(self.plan(field_output="2")["corruption"].status, "ready")
        self.run = replace(self.run, generator=None, checkpoints=())
        self.assertEqual(self.plan()["evaluate"].status, "blocked")
        self.assertEqual(self.plan(generated=self.fake)["evaluate"].status, "ready")

    def test_changed_sources_and_partial_outputs_invalidate_plan(self):
        actions = self.plan()
        old = actions["real-features"]
        old.receipt.parent.mkdir(parents=True)
        old.output.write_bytes(b"feature fixture")
        self.assertFalse(current(old))
        self.assertNotEqual(self.plan()["real-features"].output, old.output)
        record_success(old)
        self.assertTrue(current(old))
        self.assertEqual(self.plan()["real-features"].status, "complete")
        old.output.write_bytes(b"modified cache")
        self.assertFalse(current(old))
        self.assertNotEqual(self.plan()["evaluate"].signature, actions["evaluate"].signature)
        self.assertTrue(unchanged(old))
        for p in self.real.iterdir():
            p.write_bytes(b"different input")
        self.assertFalse(unchanged(old))
        self.assertNotEqual(self.plan()["real-features"].signature, old.signature)
        self.run.critic.write_bytes(b"changed weights")
        self.assertNotEqual(self.plan()["auc"].signature, actions["auc"].signature)

    def test_incomplete_sample_batch_never_receives_receipt(self):
        sample = self.plan()["sample"]
        sample.output.mkdir(parents=True)
        (sample.output / "sampling.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "every requested sample"):
            record_success(sample)
        self.assertFalse(sample.receipt.exists())
