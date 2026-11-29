import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gan_toolkit import desktop_settings as settings


class DesktopSettingsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "user settings"
        self.first = self.root / "first"
        self.second = self.root / "second"
        self.first.mkdir()
        self.second.mkdir()
        patched = patch.object(settings, "_directory", return_value=self.config)
        patched.start()
        self.addCleanup(patched.stop)

    def test_explicit_last_and_missing_folder(self):
        self.assertEqual(settings.initial_workspace(), Path.cwd())
        settings.remember_workspace(self.first)
        self.assertEqual(settings.initial_workspace(), self.first)
        self.assertEqual(settings.initial_workspace(self.second), self.second)
        self.first.rmdir()
        self.assertEqual(settings.initial_workspace(), Path.cwd())
        with self.assertRaises(ValueError):
            settings.initial_workspace(self.first)

    def test_run_choices_are_isolated_by_workspace_and_run(self):
        other = self.first / "other"
        settings.save_options(self.first, self.first / "run", {"count": 12, "real": self.second})
        self.assertEqual(settings.load_options(self.first, self.first / "run"), {"count": 12, "real": str(self.second)})
        self.assertEqual(settings.load_options(self.first, other), {})
        self.assertEqual(settings.load_options(self.second, self.first / "run"), {})
        settings.save_options(self.first, other, {})
        path = settings._run_file(self.first, other)
        path.write_text(json.dumps({"options": []}), encoding="utf-8")
        self.assertEqual(settings.load_options(self.first, other), {})
