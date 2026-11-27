import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gan_toolkit.timeline_report import _axis, write_report


class TimelineReportTest(unittest.TestCase):
    def test_irregular_epochs_and_undefined_statistics(self):
        checkpoints = []
        for epoch, entropy in [(1, .1), (2, None), (10, .6)]:
            cohort = dict(score=0, total_variation=0, laplacian_energy=None,
                          centered_entropy=entropy, dc_fraction=0)
            checkpoints.append(dict(label=f"<seed {epoch}>", epoch=epoch, real=cohort, generated=cohort,
                                    gap=0, midpoint=0, field_shape=[1, 2]))
        report = dict(checkpoints=checkpoints, settings={"reducer": "mean"},
                      pools={"real": {"count": 1}, "generated": {"count": 1}})
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "timeline.html"
            write_report(dest, report)
            page = dest.read_text(encoding="utf-8")
        self.assertEqual(_axis(checkpoints), ([1, 2, 10], "Epoch"))
        self.assertIn("&lt;seed 1&gt;", page)
        self.assertIn("M76.00,134.60 M492.00,67.60", page)
        self.assertIn("No defined measurements", page)
        self.assertIn("122.22", page)
        self.assertNotIn("<script", page)
        checkpoints[-1]["epoch"] = None
        self.assertEqual(_axis(checkpoints), ([1, 2, 3], "Checkpoint order"))
