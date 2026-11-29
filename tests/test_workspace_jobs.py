import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gan_toolkit import workspace_jobs as jobs
from gan_toolkit import __version__
from gan_toolkit.workspace_plan import Action, current


class WorkspaceJobTests(unittest.TestCase):
    def setUp(self):
        self.files = TemporaryDirectory(prefix="workspace jobs ")
        self.addCleanup(self.files.cleanup)
        self.root = Path(self.files.name)
        (self.root / "real.csv").write_text("score\n3\n4\n")
        (self.root / "fake.csv").write_text("score\n1\n2\n")

    def action(self, key, dependencies=(), *, bad=False, attempt="abc"):
        parent = self.root / "run" / "analysis" / key / attempt
        output = parent / "report.json"
        # Relative inputs explicitly exercise the child's workspace cwd. Normal
        # browser plans use absolute paths for reproducibility.
        argv = ("auc", "missing.csv" if bad else "real.csv", "fake.csv", "--out", str(output))
        return Action(key=key, label=key.title(), status="ready", reason="", argv=argv, output=output,
                      dependencies=dependencies, signature="abc", artifacts=(output,), receipt=parent / "receipt.json")

    def test_real_cli_and_resume_with_dependency_closure(self):
        first = self.action("score")
        second = self.action("followup", ("score",))
        events = []
        result = jobs.run_jobs(self.root, [second, first], ["followup"], on_event=events.append)
        self.assertEqual(result, {"score": "completed", "followup": "completed"})
        self.assertEqual(json.loads(first.output.read_text())["roc_auc"], 1)
        self.assertTrue(current(first))
        self.assertTrue(current(second))
        self.assertTrue((first.receipt.parent / "job.log").is_file())
        self.assertEqual([event.text for event in events if event.kind == "status"],
                         ["running", "completed", "running", "completed"])
        with patch.object(jobs, "_execute", side_effect=AssertionError("launched an existing result")):
            self.assertEqual(jobs.run_jobs(self.root, [first, second], ["followup"]),
                             {"score": "skipped", "followup": "skipped"})
            self.assertEqual(jobs.run_jobs(self.root, [self.action("score", attempt="abc-2")], ["score"]),
                             {"score": "blocked"})
        self.assertEqual(list(self.root.rglob(".work-*")), [])

    def test_failure_blocks_only_dependent_work(self):
        bad = self.action("bad", bad=True)
        waiting = self.action("waiting", ("bad",))
        third = self.action("independent")
        self.assertEqual(jobs.run_jobs(self.root, [waiting, third, bad], ["waiting", "independent"]),
                         {"bad": "failed", "waiting": "blocked", "independent": "completed"})
        self.assertFalse(waiting.receipt.parent.exists())
        self.assertFalse(bad.output.exists())
        self.assertFalse(bad.receipt.exists())
        self.assertIn("missing.csv", (bad.receipt.parent / "job.log").read_text())

    def test_concurrent_sessions_and_clean_cancellation(self):
        action = self.action("long")
        retry = self.action("long", attempt="abc-2")
        cancel = threading.Event()
        started = threading.Event()
        actual_popen = subprocess.Popen
        result = {}
        def slow(args, **kwargs):
            script = ("import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text('unfinished'); "
                      "print('waiting-for-user',flush=True); time.sleep(60)")
            return actual_popen([sys.executable, "-u", "-c", script, args[-1]], **kwargs)

        def watch(event):
            if event.kind == "log" and event.text.strip() == "waiting-for-user":
                started.set()

        def run():
            result.update(jobs.run_jobs(self.root, [action], ["long"], cancel=cancel, on_event=watch))

        with patch.object(jobs.subprocess, "Popen", side_effect=slow):
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            try:
                self.assertTrue(started.wait(timeout=10))
                self.assertEqual(jobs.run_jobs(self.root, [retry], ["long"]), {"long": "blocked"})
            finally:
                cancel.set()
                thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, {"long": "cancelled"})
        self.assertFalse(action.output.exists())
        self.assertFalse(action.receipt.exists())
        self.assertFalse(retry.receipt.parent.exists())
        self.assertEqual(list(self.root.rglob(".work-*")), [])

    def test_changed_input_during_processing_prevents_publication(self):
        task = self.action("changing")
        with patch.object(jobs.plan, "unchanged", side_effect=[True, False]):
            self.assertEqual(jobs.run_jobs(self.root, [task], ["changing"]), {"changing": "blocked"})
        self.assertFalse(task.output.exists())
        self.assertFalse(task.receipt.exists())

    def test_data_directory_cannot_shadow_active_toolkit(self):
        (self.root / "gan_toolkit.py").write_text("raise RuntimeError('wrong toolkit')")
        env = jobs.worker_env()
        env.pop("PYTHONSAFEPATH", None)  # Also exercise Python 3.10's search-path semantics.
        for version in [(3, 10), sys.version_info]:
            with self.subTest(version=version), patch.object(jobs.sys, "version_info", version):
                argv = jobs.worker_command(["--version"])
            output = subprocess.check_output(argv, env=env, cwd=self.root, text=True)
            self.assertEqual(output.strip(), __version__)

    def test_selection_and_preservation_of_existing_results(self):
        task = self.action("existing")
        self.assertEqual(jobs.run_jobs(self.root, [task], []), {})
        self.assertFalse(task.receipt.parent.exists())
        with self.assertRaisesRegex(ValueError, "Unknown"):
            jobs.run_jobs(self.root, [task], ["typo"])
        cyclic = self.action("cycle", ("cycle",))
        with self.assertRaisesRegex(ValueError, "Circular"):
            jobs.run_jobs(self.root, [cyclic])
        task.receipt.parent.mkdir(parents=True)
        task.output.write_text("user-owned")
        self.assertEqual(jobs.run_jobs(self.root, [task]), {"existing": "blocked"})
        self.assertEqual(task.output.read_text(), "user-owned")
