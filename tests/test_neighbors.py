import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gan_toolkit import features
from gan_toolkit.neighbors import _nearest, neighbors, register, run


class NeighborTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cache(self, name, points, ids=None, protocol="test-features"):
        path = self.root / (name + ".npz")
        ids = ids if ids is not None else [f"{name}-{i}.png" for i in range(len(points))]
        np.savez(path, protocol=protocol, features=np.array(points, dtype=float).reshape(-1, 1), image_ids=ids)
        return path

    def test_dense_reference_agrees_at_ties_and_partial_tiles(self):
        q = np.array([[1.], [10.], [2.], [8.], [-3.]])
        ref = np.array([[0.], [2.], [4.], [12.]])
        dense = abs(q - ref.T)
        for block in (1, 2, 3, 20):
            index, distance = _nearest(q, ref, block_size=block)
            np.testing.assert_array_equal(index, dense.argmin(axis=1))
            np.testing.assert_allclose(distance, dense.min(axis=1))

    def test_cli_gallery_and_all_control_distances(self):
        train = self.cache("train", [0, 12])
        heldout = self.cache("heldout", [4, 15])
        generated = self.cache("generated", [1, 14], ["a&b.png", "z.png"])
        image_root = self.root / "images"
        image_root.mkdir()
        for image_id in ("a&b.png", "z.png"):
            Image.new("RGB", (4, 5), "navy").save(image_root / image_id)
        out = self.root / "report"
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command"))
        run(parser.parse_args(["neighbors", *map(str, (train, heldout, generated, out)),
                               "--generated-root", str(image_root), "--gallery-count", "1", "--block-size", "1"]))
        with (out / "neighbors.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([float(row["distance"]) for row in rows], [1, 2, 3, 1, 4, 3])
        self.assertEqual([(r["query_id"], r["neighbor_id"]) for r in rows[:2]],
                         [("a&b.png", "train-0.png"), ("z.png", "train-1.png")])
        html = (out / "gallery.html").read_text()
        self.assertIn("data:image/jpeg;base64,", html)
        self.assertIn("a&amp;b.png", html)
        self.assertNotIn("z.png", html)
        self.assertNotIn(str(self.root), html)
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["distance_summary"]["heldout_to_train"]["median"], 3.5)
        with self.assertRaises(FileExistsError):
            neighbors(train, heldout, generated, out)

    def test_unbalanced_dir_and_cache_references(self):
        train_dir = self.root / "train_images"
        train_dir.mkdir()
        for i in range(9):
            Image.new("L", (2, 2), i).save(train_dir / f"{i}.png")
        heldout = self.cache("heldout", [1, 5, 9], protocol=features.FEATURE_PROTOCOL)
        generated = self.cache("generated", [3, 5], protocol=features.FEATURE_PROTOCOL)
        def extract(paths, *, model, batch_size):
            return np.asarray([[int(p.stem)] for p in paths])
        with patch.object(features, "build_inception_model") as model, patch.object(features, "extract_image_paths", side_effect=extract) as extractor:
            first = neighbors(train_dir, heldout, generated, self.root / "out", seed=23)
            second = neighbors(train_dir, heldout, generated, self.root / "again", seed=23)
        self.assertEqual(first["reference_count"], 3)
        self.assertEqual(first["train_ids"], second["train_ids"])
        self.assertEqual(model.call_count, 2)
        self.assertTrue(all(len(call.args[0]) == 3 for call in extractor.call_args_list))

    def test_bad_cache_and_overlapping_real_splits(self):
        train = self.cache("train", [0, 1], ["x.png", "y.png"])
        heldout = self.cache("heldout", [0, 1], ["x.png", "y.png"])
        out = self.root / "report"
        images = self.root / "images"
        images.mkdir()
        for name in ("x.png", "y.png"):
            Image.new("L", (1, 1)).save(images / name)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            neighbors(train, heldout, train, out, train_root=images, heldout_root=images)
        for ids, protocol in [(["../leak.png", "y"], "test-features"), (["x", "x"], "test-features"),
                              (["x", "y"], "incompatible")]:
            with self.subTest(ids=ids, protocol=protocol), self.assertRaises(ValueError):
                bad = self.cache("bad", [0, 1], ids, protocol)
                neighbors(train, bad, heldout, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
