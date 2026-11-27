import base64
import io
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image

from gan_toolkit.corruption_report import write_report


class _Figures(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = {}

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            attrs = dict(attrs)
            self.images.setdefault(attrs["alt"], []).append(attrs["src"])


class CorruptionReportTests(unittest.TestCase):
    def test_standalone_images_and_zero_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = np.full((4, 6, 1), 25, dtype=np.uint8)
            np.savez(root / "pair.npz", clean=clean, corrupted=clean, mask=np.zeros((4, 6), bool),
                     field_mask=np.zeros((2, 3)), response=np.zeros((2, 3)))
            stats = dict(inside_mean=None, outside_mean=0, contrast=None, control_mean=None, adjusted_contrast=None)
            write_report(root, dict(examples=[dict(archive="pair.npz", image_id="a/<sample>.png", **stats)],
                                    summary=dict(images=1, valid_contrasts=0, **stats),
                                    protocol=dict(mode="paired", seed=0, controls=10)))
            page = (root / "corruption.html").read_text()
            figures = _Figures()
            figures.feed(page)
            self.assertEqual(set(figures.images), {"Clean input", "Corrupted input", "Corruption mask",
                                                   "Absolute field change", "Response overlay"})
            self.assertTrue(all(uris[0].startswith("data:image/png;base64,") for uris in figures.images.values()))
            self.assertIn("a/&lt;sample&gt;.png", page)
            self.assertIn("Undefined", page)
            self.assertNotIn("nan", page.lower())

    def test_response_strength_uses_one_scale_for_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = np.zeros((4, 6, 3), dtype=np.uint8)
            mask = np.zeros((4, 6), bool)
            mask[:2, :2] = True
            stats = dict(inside_mean=1., outside_mean=0., contrast=1., control_mean=0., adjusted_contrast=1.)
            examples = []
            for index, amplitude in enumerate([1., 2.]):
                archive = f"pair-{index}.npz"
                np.savez(root / archive, clean=clean, corrupted=clean, mask=mask,
                         field_mask=np.zeros((2, 3)), response=np.array([[amplitude, 0, 0], [0, 0, 0]]))
                examples.append(dict(archive=archive, image_id=f"pair-{index}", **stats))
            write_report(root, dict(examples=examples, summary=dict(images=2, valid_contrasts=2, **stats),
                                    protocol=dict(mode="paired", seed=0, controls=10)))
            figures = _Figures()
            figures.feed((root / "corruption.html").read_text())
            colors = []
            for uri in figures.images["Absolute field change"]:
                with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
                    colors.append(image.getpixel((0, 0)))
            self.assertGreater(colors[1][0], colors[0][0])


if __name__ == "__main__":
    unittest.main()
