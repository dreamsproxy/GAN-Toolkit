import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from gan_toolkit import gui


def initial_form(command):
    parser, _ = gui.workflow_parsers()[command]
    return parser, {a.dest: gui.initial_value(a) for a in parser._actions if a.dest != "help"}


class FormArgumentTests(unittest.TestCase):
    def test_timeline_accepts_exports_or_individual_critics(self):
        parser, values = initial_form("timeline")
        values.update(real="real pool", generated="fixed images", output_dir="timeline report",
                      exports="checkpoint exports", critic=[("", ""), ("", "")])
        parsed = parser.parse_args(gui.form_arguments(parser, values))
        self.assertEqual(parsed.exports, Path("checkpoint exports"))
        values["exports"] = ""
        values["critic"] = [("earlier", "first checkpoint.keras"), ("later", "second checkpoint.keras")]
        parsed = parser.parse_args(gui.form_arguments(parser, values))
        self.assertEqual(parsed.critic, [["earlier", "first checkpoint.keras"], ["later", "second checkpoint.keras"]])
        for action in parser._actions:
            if action.dest in ("real", "generated", "exports"):
                self.assertEqual(gui.path_kind("timeline", action), "dir")
        values["exports"] = "checkpoint exports"
        with self.assertRaises(ValueError):
            gui.form_arguments(parser, values)

    def test_corruption_form_with_external_pairs(self):
        parser, values = initial_form("corruption")
        values.update(clean_dir="clean images", corrupted_dir="paired images", mask_dir="resized masks",
                      output_dir="new report", critic="saved critic.keras")
        parsed = parser.parse_args(gui.form_arguments(parser, values))
        self.assertEqual(parsed.corrupted_dir, Path("paired images"))
        self.assertEqual(parsed.mask_dir, Path("resized masks"))
        for action in parser._actions:
            if action.dest in ("clean_dir", "corrupted_dir", "mask_dir"):
                self.assertEqual(gui.path_kind("corruption", action), "dir")

    def test_corruption_preview_can_summarize_without_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "corruption.json"
            summary = dict(images=1, valid_contrasts=0, inside_mean=None, outside_mean=0,
                           contrast=None, adjusted_contrast=None, control_mean=None)
            report.write_text(json.dumps(dict(summary=summary, examples=[])))
            heading, cards, note = gui.preview_for([report])
            self.assertEqual(cards[0].detail, "undefined")
            self.assertIn("0 of 1", note)

    def test_optional_defaults_and_windows_paths(self):
        parser, values = initial_form("train")
        values.update(data_dir=r"C:\my data\train", output_dir="output folder", record_failures=True)
        argv = gui.form_arguments(parser, values)
        self.assertEqual(argv, [values["data_dir"], "output folder", "--record-failures"])
        parsed = parser.parse_args(argv)
        self.assertTrue(parsed.record_failures)
        self.assertEqual(parsed.export_every, 0)

    def test_repeatable_pairs_stay_distinct(self):
        parser, values = initial_form("agreement")
        values.update(calibration_dir="separate set", output_dir="outputs",
                      critic=[("critic one", "some path.keras"), ("critic two", "file.keras")],
                      pool=[("held-out", "held out"), ("", "")], image_size="32 64")
        parsed = parser.parse_args(gui.form_arguments(parser, values))
        self.assertEqual(parsed.critic, [["critic one", "some path.keras"], ["critic two", "file.keras"]])
        self.assertEqual(parsed.pool, [["held-out", "held out"]])
        self.assertEqual(parsed.image_size, [32, 64])
        values["pool"][1] = ("incomplete", "")
        with self.assertRaisesRegex(ValueError, "Complete each --pool"):
            gui.form_arguments(parser, values)

    def test_individual_weights_and_validation(self):
        parser, values = initial_form("gradients")
        for action in parser._actions:
            if action.required and not action.option_strings:
                values[action.dest] = action.dest + ".keras"
        values["weight"] = [("aux=0.2",), ("other=0",)]
        self.assertEqual(parser.parse_args(gui.form_arguments(parser, values)).weight, ["aux=0.2", "other=0"])
        values["batch_size"] = "0"
        with self.assertRaisesRegex(ValueError, "positive"):
            gui.form_arguments(parser, values)

    def test_id_only_gallery_preserves_distance_and_id(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = Path(directory) / "gallery.html"
            gallery.write_text('<table><tbody><tr><td>g&amp;1.png</td><td>t.png</td>'
                               '<td>0.012</td><td>h.png</td><td>0.3</td></tr></tbody></table>')
            _, cards, note = gui.preview_for([gallery])
            self.assertEqual(cards[0].detail, "g&1.png")
            self.assertEqual(cards[1].detail, "t.png\nDistance 0.012")
            self.assertIn("IDs only", note)
            self.assertTrue(all(not c.image for c in cards))

    def test_headless_launch_gives_actionable_error(self):
        with mock.patch.object(gui, "tk", None):
            with self.assertRaisesRegex(ValueError, "Tk support"):
                gui.launch()


class DesktopInteractionTests(unittest.TestCase):
    def setUp(self):
        if gui.tk is None:
            self.skipTest("Tk is unavailable")
        try:
            root = gui.tk.Tk()
        except gui.tk.TclError as exc:
            self.skipTest(f"No graphical display: {exc}")
        self.app = gui.Workbench(root)
        self.addCleanup(self.app.close)

    def test_gui_renders_report_thumbnails(self):
        from gan_toolkit.neighbors import neighbors
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = []
            roots = []
            for label, color in (("train", "red"), ("heldout", "green"), ("generated", "blue")):
                images = root / label
                images.mkdir()
                Image.new("RGB", (32, 16), color).save(images / "patch.png")
                cache = root / (label + ".npz")
                np.savez(cache, features=[[2., 1.]], protocol="test", image_ids=["patch.png"])
                inputs.append(cache)
                roots.append(images)
            out = root / "gallery"
            neighbors(*inputs, out, train_root=roots[0], heldout_root=roots[1], generated_root=roots[2])
            self.app.display_reports(gui.report_files({"output_dir": out}))
            self.assertEqual(self.app.report_paths[0].name, "gallery.html")
            self.assertEqual([image.width() for image in self.app.thumbnails], [148, 148, 148])
            self.app.display_reports([])
            self.assertFalse(self.app.thumbnails)

    def test_reopen_timeline_enters_workflow_and_draws_trends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("timeline.html", "timeline.csv", "timeline-images.csv"):
                (root / name).touch()
            report = root / "timeline.json"
            scores = [dict(real={"score": value}, generated={"score": -value},
                           gap=2 * value, midpoint=0, label=f"epoch-{epoch}", epoch=epoch)
                      for epoch, value in [(2, 1), (5, 3), (12, 4)]]
            report.write_text(json.dumps({"checkpoints": scores}))
            with mock.patch.object(gui.filedialog, "askopenfilename", return_value=str(root / "timeline-images.csv")):
                self.app.browse_report()
            self.assertEqual(self.app.command, "timeline")
            self.assertEqual(self.app.report_paths[0].name, "timeline.html")
            self.assertEqual(self.app.tabs.index("current"), 2)
            self.assertEqual(len(self.app.thumbnails), 3)

    def test_reopen_masked_corruption_report_shows_projected_response(self):
        from gan_toolkit.corruption_report import write_report

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.zeros((8, 8, 3), dtype="uint8")
            mask = np.zeros((8, 8), dtype=bool)
            mask[1:3, 2:5] = True
            altered = image.copy()
            altered[mask] = 127
            np.savez(root / "pair.npz", clean=image, corrupted=altered, mask=mask, response=mask.astype(float))
            stats = dict(inside_mean=1, outside_mean=0, contrast=1, control_mean=0, adjusted_contrast=1)
            data = dict(protocol={"mode": "paired"}, summary=dict(stats, images=1, valid_contrasts=1),
                        examples=[dict(stats, image_id="sample.png", archive="pair.npz")])
            (root / "corruption.json").write_text(json.dumps(data))
            write_report(root, data)
            with mock.patch.object(gui.filedialog, "askopenfilename", return_value=str(root / "corruption.json")):
                self.app.browse_report()
            self.assertEqual(self.app.command, "corruption")
            self.assertEqual([card.label for card in gui.preview_for(self.app.report_paths)[1]],
                             ["Corrupted input", "Corruption mask", "Response overlay"])
            self.assertEqual(len(self.app.thumbnails), 3)

    def test_run_inspect_and_revisit_workflow(self):
        app = self.app
        # Instantiate each real form, including the repeatable path and weight editors.
        for index, command in enumerate(app.names):
            app.nav.selection_clear(0, "end")
            app.nav.selection_set(index)
            app.select()
            self.assertEqual(app.command, command)
            app.forms[command].values()
        app.nav.selection_clear(0, "end")
        app.nav.selection_set(app.names.index("auc"))
        app.select()
        with tempfile.TemporaryDirectory(prefix="workbench demo ") as temporary:
            base = Path(temporary)
            real, fake, out = base / "real.csv", base / "fake.csv", base / "result.json"
            real.write_text("score\n0.9\n0.8\n", encoding="utf-8")
            fake.write_text("score\n0.1\n0.2\n", encoding="utf-8")
            for name, path in (("real", real), ("fake", fake), ("out", out)):
                app.forms["auc"].variables[name].set(str(path))
            app.run_button.invoke()
            self.assertIsNotNone(app.process)
            deadline = time.monotonic() + 30
            while app.process is not None and time.monotonic() < deadline:
                app.root.update()
                time.sleep(.02)
            self.assertEqual(app.status.get(), "Completed", app.log.get("1.0", "end"))
            self.assertEqual(json.loads(out.read_text())["roc_auc"], 1.0)
            self.assertEqual(app.tabs.index("current"), 2)
            self.assertEqual(app.report_paths, [out])
            app.open_selected()
            dialogs = [w for w in app.root.winfo_children() if isinstance(w, gui.tk.Toplevel)]
            self.assertEqual(dialogs[0].title(), out.name)
            dialogs[0].destroy()
