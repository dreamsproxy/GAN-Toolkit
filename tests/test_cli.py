import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gan_toolkit.cli import main


class CliTests(unittest.TestCase):
    def test_evaluate_and_auc_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = np.arange(48, dtype=float).reshape(12, 4)
            np.save(root / "real.npy", features)
            np.save(root / "fake.npy", features + 1)
            result = root / "reports" / "metrics.json"
            self.assertEqual(main(["evaluate", str(root / "real.npy"), str(root / "fake.npy"),
                                   "--out", str(result)]), 0)
            report = json.loads(result.read_text())
            self.assertAlmostEqual(report["fid"], 4, places=5)
            self.assertEqual(report["n_real"], 12)
            self.assertIn("coverage", report["prdc"])
            (root / "real.csv").write_text("image,score\na,0.9\nb,0.5\n")
            (root / "fake.csv").write_text("image,score\nc,0.5\nd,0.2\n")
            main(["auc", str(root / "real.csv"), str(root / "fake.csv"), "--out", str(result)])
            self.assertAlmostEqual(json.loads(result.read_text())["roc_auc"], .875)

    def test_incompatible_feature_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / (key + ".npz") for key in ["a", "b"]]
            for path in paths:
                np.savez(path, features=np.zeros((8, 3)), protocol=path.name)
            with self.assertRaises(SystemExit):
                main(["evaluate", *map(str, paths)])


if __name__ == "__main__":
    unittest.main()
