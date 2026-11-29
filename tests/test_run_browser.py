import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import tkinter as tk
    from gan_toolkit import run_browser as browser
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk unavailable")
class BrowserViewTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("Desktop display unavailable")
        self.addCleanup(self.root.destroy)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run_path = self.base / "runs" / "patch demo"
        self.run_path.mkdir(parents=True)
        (self.run_path / "generator.keras").write_bytes(b"fixture")
        (self.run_path / "run.json").write_text('{"objective":"logistic"}')
        self.opens, self.queues, self.changes, self.manual = [], [], [], []
        self.settings = {}
        self.browser = browser.RunBrowser(
            self.root, self.base, on_workspace=self.changes.append,
            on_open=self.opens.append, on_run=lambda *args: self.queues.append(args),
            on_manual=lambda *args: self.manual.append(args),
            load_options=lambda root, run: self.settings.get((root, run), {}),
            save_options=lambda root, run, options: self.settings.update({(root, run): options}))
        self.addCleanup(self.browser.close)
        self.browser.frame.pack(fill="both", expand=True)
        self.until(lambda: self.browser.actions)

    def until(self, predicate):
        until = time.monotonic() + 10
        while not predicate() and time.monotonic() < until:
            self.root.update()
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_scan_queue_and_open_files(self):
        view = self.browser
        self.assertEqual(view.run.path, self.run_path)
        self.assertIn("sample", view.jobs_tree.get_children())
        view.jobs_tree.selection_set("sample")
        view._queue()
        run, actions, selected, on_finish = self.queues.pop()
        self.assertEqual(run, view.run)
        self.assertEqual(selected, ["sample"])
        self.assertGreater(len(actions), 1)
        self.assertTrue(callable(on_finish))
        view.set_busy(True)
        view._queue(all_missing=True)
        self.assertFalse(self.queues)
        view.set_busy(False)
        view._queue(all_missing=True)
        self.assertEqual(set(self.queues[-1][2]), {a.key for a in actions if a.status == "ready"})
        view.file_filter.set("run.json")
        view._open_file()
        self.assertEqual(self.opens[-1], self.run_path / "run.json")
        view.show_workspace_files()
        self.assertIsNone(view.run)
        self.assertEqual(view.tabs.tab(view.analysis_tab, "state"), "disabled")

    def test_input_overrides_and_workspace_switch(self):
        view = self.browser
        real = self.base / "unlabeled"
        real.mkdir()
        view.input_vars["real"].set("unlabeled")
        view.input_vars["count"].set("9")
        self.assertEqual(view.input_vars["reducer"].get(), browser.RUN_REDUCER)
        view.input_vars["reducer"].set("sum")
        view.apply_inputs()
        self.until(lambda: view.actions)
        self.assertEqual(self.settings[(self.base, self.run_path)], {"real": str(real), "count": 9, "reducer": "sum"})
        self.assertEqual(view.inputs.real, real)
        view.jobs_tree.selection_set("real-features")
        view._manual()
        self.assertEqual(self.manual[-1][0], "features")
        self.assertEqual(self.manual[-1][1]["images"], real)
        cache = self.manual[-1][1]["cache"]
        self.assertEqual(cache.parent, self.run_path / "manual")
        self.assertEqual(cache.suffix, ".npz")
        view.jobs_tree.selection_set("sample")
        view._manual()
        self.assertEqual(self.manual[-1][1]["output_dir"].parent, self.run_path / "manual")
        view.reset_inputs()
        self.assertEqual(self.settings[(self.base, self.run_path)], {})
        self.assertEqual(view.input_vars["reducer"].get(), browser.RUN_REDUCER)
        view._change(real)
        self.until(lambda: view.catalog is not None and view.catalog.root == real)
        self.assertIsNone(view.run)
        self.assertEqual(self.changes[-1], real)

    def test_prior_report_is_reviewable_and_only_runs_if_selected(self):
        view = self.browser
        prior = self.run_path / "previous-report.html"
        action = next(a for a in view.actions if a.key == "sample")
        view.actions = [replace(action, prior_report=prior)]
        view._fill_jobs()
        self.assertEqual(view.jobs_tree.item("sample", "values")[1], "Prior report")
        view._open_job()
        self.assertEqual(self.opens, [prior])
        view._queue(all_missing=True)
        self.assertFalse(self.queues)
        view._queue()
        self.assertEqual(self.queues[-1][2], ["sample"])

        folder = self.run_path / "analysis"
        report = folder / "report.html"
        data = folder / "summary.json"
        view.actions = [replace(action, status="complete", output=folder, artifacts=(data, report))]
        view._fill_jobs()
        view._open_job()
        self.assertEqual(self.opens[-1], report)
        view.actions = [replace(action, status="complete", output=folder, artifacts=(data,))]
        view._fill_jobs()
        view._open_job()
        self.assertEqual(self.opens[-1], data)

    def test_filtering_does_not_run_or_open_anything(self):
        view = self.browser
        view.filter.set("no such run")
        self.assertIsNone(view.run)
        self.assertEqual(view.runs_tree.get_children(), ())
        self.assertIn("No runs match", view.summary.get())
        view.filter.set("patch")
        keys = view.runs_tree.get_children()
        self.assertEqual(len(keys), 1)
        self.assertEqual(view.run.path, self.run_path)
        self.assertEqual(self.queues, [])
        self.assertEqual(self.opens, [])
