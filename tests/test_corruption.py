import argparse
import csv
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from gan_toolkit import corruption


class PixelCritic:
    input_shape = (None, 6, 10, 1)

    def __call__(self, batch, training=False):
        return batch[..., 0]


class CorruptionTests(unittest.TestCase):
    def test_exact_projection_preserves_tiny_mask_area_on_noninteger_grid(self):
        mask = np.zeros((3, 5), dtype=bool)
        mask[1, 2] = True
        expected = np.full((2, 2), 1 / 15)
        np.testing.assert_allclose(corruption.project_mask(mask, (2, 2)), expected)
        clean = np.zeros((3, 5, 1))
        row, *_ = corruption._measure(clean, mask[..., None], mask, np.arange(4).reshape(2, 2),
                                      10, np.random.default_rng(0))
        self.assertEqual(row["status"], "uniform_field_mask")
        self.assertIsNone(row["contrast"])
        for shape in [(1, 7), (11, 2), (1, 1), (3, 5)]:
            self.assertAlmostEqual(corruption.project_mask(mask, shape).mean(), mask.mean())

    def test_controls_preserve_area_and_flat_response_has_zero_contrast(self):
        clean = np.zeros((2, 3, 1), np.uint8)
        mask = np.zeros(clean.shape[:2], bool)
        mask[1, 1] = True
        fake = clean.copy()
        fake[mask] = 200
        info, footprint, shifts, contrasts = corruption._measure(
            clean, fake, mask, 5. * mask, 20, np.random.default_rng(1))
        self.assertEqual((info['inside_mean'], info['outside_mean'], info['contrast']), (5., 0., 5.))
        self.assertEqual(len(set(map(tuple, shifts))), 5)
        self.assertNotIn((0, 0), map(tuple, shifts))
        np.testing.assert_allclose(contrasts, -1)
        self.assertAlmostEqual(info['adjusted_contrast'], 6)
        flat, *_ = corruption._measure(clean, fake, mask, np.ones((2, 3)), 0, np.random.default_rng(1))
        self.assertEqual(flat['contrast'], 0)
        self.assertIsNone(flat['adjusted_contrast'])
        for current_mask, reason in [(np.ones_like(mask), 'full_mask'), (np.zeros_like(mask), 'empty_mask'),
                                     (mask, 'unchanged_input')]:
            row, *_ = corruption._measure(clean, clean, current_mask, footprint, 9, np.random.default_rng(1))
            self.assertEqual(row['status'], reason)
            self.assertIsNone(row['contrast'])

    def _prepare(self, root):
        for name in ('clean', 'paired', 'masks'):
            (root / name / 'sub').mkdir(parents=True)
        for j in range(2):
            base = np.full((6, 10), j, np.uint8)
            mask = np.zeros_like(base)
            mask[2:4, 3:6] = 1
            for name, data in [('clean', base), ('paired', base + 7 * mask), ('masks', mask)]:
                Image.fromarray(data).save(root / name / 'sub' / f'{j}.png')
        (root / 'critic.keras').write_bytes(b'test')

    def _args(self, root, output, *options):
        parser = argparse.ArgumentParser()
        corruption.register(parser.add_subparsers())
        return parser.parse_args(['corruption', str(root / 'clean'), str(root / output),
                                  '--critic', str(root / 'critic.keras'), '--value-range', 'zero-255',
                                  *map(str, options)])

    def test_paired_inputs_emit_known_response_and_bounded_archives(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._prepare(root)
            args = self._args(root, 'report', '--corrupted-dir', root / 'paired', '--mask-dir', root / 'masks',
                              '--preview-count', 1)
            with patch.object(corruption, 'load_critic', return_value=PixelCritic()):
                corruption.run(args)
            report = json.loads((root / 'report/corruption.json').read_text())
            with (root / 'report/corruption.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(report['summary']['valid_contrasts'], 2)
            self.assertEqual(report['summary']['inside_mean'], 7.0)
            self.assertEqual(report['summary']['outside_mean'], 0.0)
            self.assertEqual(report['summary']['images_with_changes_outside_mask'], 0)
            self.assertEqual(rows[0]['image_id'], 'sub/0.png')
            self.assertEqual(len(report['examples']), 1)
            with np.load(root / 'report' / rows[0]['archive']) as a:
                np.testing.assert_array_equal(a['mask'], a['response'] > 0)
                self.assertEqual(a['clean'].shape, (6, 10, 1))
            with np.load(root / 'report' / rows[1]['archive']) as a:
                self.assertEqual(set(a), {'mask', 'control_shifts', 'control_contrasts'})
            self.assertTrue((root / 'report/corruption.html').is_file())
            with self.assertRaises(FileExistsError):
                corruption.run(args)

    def test_failed_geometry_leaves_no_partial_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._prepare(root)
            Image.new('L', (4, 6)).save(root / 'masks/sub/1.png')
            args = self._args(root, 'out', '--corrupted-dir', root/'paired', '--mask-dir', root/'masks')
            with patch.object(corruption, 'load_critic', return_value=PixelCritic()):
                with self.assertRaisesRegex(ValueError, 'dimensions'):
                    corruption.run(args)
            self.assertFalse(args.output_dir.exists())

    def test_generated_corruptions_are_id_stable_and_preserve_alpha(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.zeros((5, 9, 4), np.uint8)
            pixels[..., 3] = np.arange(9)
            path = root / 'a.png'
            Image.fromarray(pixels).save(path)
            def pair():
                return corruption._pair(path, root, None, None, (9, 5), "RGBA", .3,
                                        corruption._rng(1, "a.png", "patch"))[:3]
            clean, altered, mask = pair()
            np.testing.assert_array_equal(np.any(clean != altered, axis=-1), mask)
            np.testing.assert_array_equal(altered[..., 3], clean[..., 3])
            np.testing.assert_array_equal(mask, pair()[2])

    @unittest.skipUnless(find_spec('tensorflow'), 'requires TensorFlow')
    def test_saved_spatial_model_with_named_output(self):
        from tensorflow import keras

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._prepare(root)
            x = keras.Input((6, 10, 1))
            spatial = keras.layers.Conv2D(1, 1, use_bias=False, kernel_initializer='ones', name='spatial')(x)
            scalar = keras.layers.GlobalAveragePooling2D(name='scalar')(spatial)
            model = keras.Model(x, [scalar, spatial])
            model.save(root / 'critic.keras')
            corruption.run(self._args(root, 'out', '--field-output', 'spatial', '--preview-count', 0))
            data = json.loads((root / 'out/corruption.json').read_text())
            self.assertEqual(data['summary']['valid_contrasts'], 2)
            self.assertGreater(data['summary']['adjusted_contrast'], 0)
