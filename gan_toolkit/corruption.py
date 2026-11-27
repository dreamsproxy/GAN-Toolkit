"""Localize a frozen spatial critic's response to a known, masked image change."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from . import __version__, fields
from .corruption_report import write_report
from .critics import _input_geometry, load_critic
from .features import image_paths
from .training import _digest


def register(subparsers):
    from .cli import positive

    parser = subparsers.add_parser("corruption", help="Compare critic responses inside and outside a corruption mask")
    parser.add_argument("clean_dir", type=Path, help="Directory of clean source images")
    parser.add_argument("output_dir", type=Path, help="New output directory for reports and saved masks")
    parser.add_argument("--critic", required=True, type=Path, help="Frozen spatial critic (.keras)")
    parser.add_argument("--corrupted-dir", type=Path, help="Registered corrupted images with matching relative paths")
    parser.add_argument("--mask-dir", type=Path, help="Binary masks matching clean image IDs (PNG masks also accepted)")
    parser.add_argument("--patch-fraction", type=float, default=0.25, help="Synthetic patch side as a fraction of each image dimension")
    parser.add_argument("--controls", type=int, default=16, help="Number of random translated masks per image (0 disables)")
    parser.add_argument("--preview-count", type=int, default=6, help="Maximum paired image galleries to include")
    parser.add_argument("--save-pairs", action="store_true", help="Keep full input pairs and response arrays for every image")
    parser.add_argument("--limit", type=positive, help="Maximum number of clean images to select")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")
    parser.add_argument("--image-size", nargs=2, type=positive, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--field-output", help="Keras output name or zero-based index for a multi-output critic")
    parser.add_argument("--definitions", type=Path, help="Trusted Python file defining custom Keras layers")
    return parser


def _rng(seed, image_id, purpose):
    key = json.dumps([seed, image_id, purpose], ensure_ascii=False).encode("utf-8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))


def _area_axis(array, length, axis):
    # Evaluate the continuous integral of piecewise-constant pixels at bin edges.
    values = np.moveaxis(array, axis, 0)
    old = values.shape[0]
    if length == old:
        return array
    prefix = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)])
    edges = np.linspace(0, old, length + 1)
    left = np.floor(edges).astype(np.intp)
    integrals = prefix[left] + (edges - left)[:, None] * values[np.minimum(left, old - 1)]
    return np.moveaxis(np.diff(integrals, axis=0) * (length / old), 0, axis)


def project_mask(mask, shape):
    """Fraction of each uniform field cell covered by the input mask."""
    fractions = _area_axis(mask.astype(np.float64), shape[0], 0)
    return np.clip(_area_axis(fractions, shape[1], 1), 0., 1.)


def _mean_in_out(response, weights):
    inside = float(np.sum(response * weights) / np.sum(weights))
    outside = float(np.sum(response * (1.0 - weights)) / np.sum(1.0 - weights))
    return inside, outside, inside - outside


def _measure(clean, corrupted, mask, response, controls, rng):
    projected = project_mask(mask, response.shape)
    changed = np.any(clean != corrupted, axis=-1)
    n_inside = int(np.count_nonzero(changed & mask))
    n_outside = int(np.count_nonzero(changed & ~mask))
    status = "ok"
    if not np.any(mask):
        status = "empty_mask"
    elif np.all(mask):
        status = "full_mask"
    elif not n_inside:
        status = "changes_outside_mask_only" if n_outside else "unchanged_input"
    elif np.allclose(projected, projected.flat[0], atol=1e-13, rtol=0):
        status = "uniform_field_mask"

    values = dict(status=status, mask_fraction=float(mask.mean()), changed_inside_pixels=n_inside,
                  changed_outside_pixels=n_outside, changed_outside_fraction=(
                      n_outside / (n_inside + n_outside) if n_inside + n_outside else None),
                  inside_mean=None, outside_mean=None, contrast=None, control_mean=None, adjusted_contrast=None)
    offsets = np.empty((0, 2), dtype=np.int64)
    null = np.empty(0, dtype=np.float64)
    if status == "ok":
        inside, outside, contrast = _mean_in_out(response, projected)
        # Unique nonidentity translations of this image's own field-grid mask
        # preserve mask area and weight distribution. The control may overlap the original.
        count = min(controls, response.size - 1)
        if count:
            flat = 1 + rng.choice(response.size - 1, size=count, replace=False)
            offsets = np.column_stack(np.unravel_index(flat, response.shape))
            null = np.asarray([_mean_in_out(response, np.roll(projected, tuple(offset), axis=(0, 1)))[2]
                               for offset in offsets])
        values.update(inside_mean=inside, outside_mean=outside, contrast=contrast,
                      control_mean=float(null.mean()) if count else None,
                      adjusted_contrast=contrast - float(null.mean()) if count else None)
    values["controls_used"] = len(null)
    return values, projected, offsets, null


def _read(path, mode):
    with Image.open(path) as src:
        return ImageOps.exif_transpose(src).convert(mode)


def _resize_image(image, size):
    pixels = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    return pixels[..., None] if pixels.ndim == 2 else pixels


def _pair(source, clean_root, corrupt_root, mask_root, size, mode, fraction, rng):
    image_id = source.relative_to(clean_root)
    native_clean = _read(source, mode)
    clean = _resize_image(native_clean, size)
    height, width = clean.shape[:2]
    if corrupt_root is None:
        ph, pw = (min(max(1, n - 1), max(1, round(n * fraction))) for n in (height, width))
        y = int(rng.integers(height - ph + 1))
        x = int(rng.integers(width - pw + 1))
        mask = np.zeros((height, width), dtype=bool)
        mask[y:y + ph, x:x + pw] = True
        corrupted = clean.copy()
        # Preserve alpha, including on synthetic four-channel model inputs.
        corrupted[mask, :3] = 255 - clean[mask, :3]
        return clean, corrupted, mask, "", "", 0
    cp = corrupt_root / image_id
    mp = mask_root / image_id
    if not mp.is_file():
        mp = mp.with_suffix(".png")
    if not cp.is_file() or not mp.is_file():
        raise ValueError(f"Missing corresponding corrupted image or mask for {image_id.as_posix()}")
    native_corrupted = _read(cp, mode)
    image_mask = _read(mp, "L")
    if len({native_clean.size, native_corrupted.size, image_mask.size}) != 1:
        raise ValueError(f"Clean, corrupted and mask must have matching oriented dimensions for {image_id}")
    raw_mask = np.asarray(image_mask)
    levels = np.unique(raw_mask)
    if len(levels[levels > 0]) > 1:
        raise ValueError(f"Expected a binary mask (zero background, one positive value) for {image_id}")
    native_change = np.asarray(native_clean) != np.asarray(native_corrupted)
    if native_change.ndim == 3:
        native_change = np.any(native_change, axis=-1)
    native_outside = int(np.count_nonzero(native_change & (raw_mask == 0)))
    mask = np.asarray(image_mask.resize(size, Image.Resampling.NEAREST)) > 0
    return (clean, _resize_image(native_corrupted, size), mask, cp.relative_to(corrupt_root).as_posix(),
            mp.relative_to(mask_root).as_posix(), native_outside)


def _score(model, pixels, value_range, field_output, batch_size):
    # Each input sees only identical companions, including for fixed-batch models.
    batch = np.broadcast_to(pixels, (batch_size, *pixels.shape))
    return fields.field_batch(model, batch, value_range, field_output=field_output)[0]


def _input_hash(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def run(args):
    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if (args.corrupted_dir is None) != (args.mask_dir is None):
        raise ValueError("Provide both --corrupted-dir and --mask-dir for paired inputs.")
    if args.corrupted_dir and args.patch_fraction != .25:
        raise ValueError("--patch-fraction applies only to synthetic corruption.")
    if not 0 < args.patch_fraction < 1:
        raise ValueError("--patch-fraction must be greater than 0 and less than 1.")
    if min(args.controls, args.preview_count, args.seed) < 0:
        raise ValueError("Controls, preview count and seed must be nonnegative.")
    roots = [p.resolve() for p in (args.clean_dir, args.corrupted_dir, args.mask_dir) if p is not None]
    for i, path in enumerate(roots):
        if not path.is_dir():
            raise ValueError(f"Missing input directory: {path}")
        if any(path == other or path.is_relative_to(other) or other.is_relative_to(path) for other in roots[i + 1:]):
            raise ValueError("Use separate, non-nested directories for clean, corrupted and mask inputs.")
    selected = image_paths(args.clean_dir, limit=args.limit, seed=args.seed)
    model = load_critic(args.critic)
    (height, width), mode = _input_geometry(model, args.image_size)
    inference_batch = int(model.input_shape[0] or 1)
    protocol = dict(inference_batch=inference_batch, mode="external" if args.mask_dir else "patch-inversion", seed=args.seed, controls=args.controls,
                    image_size=[height, width], image_mode=mode, value_range=args.value_range,
                    field_output=args.field_output, patch_fraction=args.patch_fraction if not args.mask_dir else None,
                    limit=args.limit, preview_count=args.preview_count, save_pairs=args.save_pairs,
                    clean_dir=str(args.clean_dir), corrupted_dir=str(args.corrupted_dir) if args.corrupted_dir else None,
                    mask_dir=str(args.mask_dir) if args.mask_dir else None,
                    mask_projection="Area fractions of uniform field cells across the full resized input",
                    control="Unique nonidentity toroidal shifts of the projected mask, without replacement",
                    summary_weighting="Arithmetic mean per eligible image. Mixed inside/outside changes included.")
    report = dict(toolkit_version=__version__, critic=dict(path=str(args.critic), sha256=_digest(args.critic)),
                  protocol=protocol, examples=[])
    keys = ("inside_mean", "outside_mean", "contrast", "control_mean", "adjusted_contrast")
    totals = {k: 0.0 for k in keys}
    counts = {k: 0 for k in keys}
    statuses = {}
    outside_images = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".gan-corruption-") as tmp:
        stage = Path(tmp) / "report"
        (stage / "pairs").mkdir(parents=True)
        with (stage / "corruption.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for index, source in enumerate(selected):
                image_id = source.relative_to(args.clean_dir).as_posix()
                clean, corrupted, mask, cp, mp, native_outside = _pair(
                    source, args.clean_dir, args.corrupted_dir, args.mask_dir, (width, height), mode,
                    args.patch_fraction, _rng(args.seed, image_id, "patch"))
                first = _score(model, clean, args.value_range, args.field_output, inference_batch)
                second = _score(model, corrupted, args.value_range, args.field_output, inference_batch)
                if first.shape != second.shape:
                    raise ValueError(f"Field dimensions differ between the clean and corrupted views for {image_id}")
                response = np.abs(second - first)
                measured, projected, shifts, null = _measure(clean, corrupted, mask, response, args.controls,
                                                            _rng(args.seed, image_id, "control"))
                archive = f"pairs/{index:06d}.npz"
                arrays = dict(mask=mask, control_shifts=shifts, control_contrasts=null)
                if index < args.preview_count or args.save_pairs:
                    arrays.update(clean=clean, corrupted=corrupted, field_mask=projected, response=response)
                np.savez_compressed(stage / archive, **arrays)
                row = dict(image_id=image_id, corrupted_id=cp, mask_id=mp, archive=archive,
                           clean_sha256=_input_hash(clean), corrupted_sha256=_input_hash(corrupted),
                           mask_sha256=_input_hash(mask), field_height=response.shape[0], field_width=response.shape[1],
                           native_changed_outside_pixels=native_outside, **measured)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                if index < args.preview_count:
                    report["examples"].append(row)
                status = measured["status"]
                statuses[status] = statuses.get(status, 0) + 1
                outside_images += int(measured["changed_outside_pixels"] > 0)
                for k in keys:
                    if measured[k] is not None:
                        totals[k] += measured[k]
                        counts[k] += 1
        report["summary"] = dict(images=len(selected), valid_contrasts=counts["contrast"], status_counts=statuses,
                                 images_with_changes_outside_mask=outside_images,
                                 **{k: totals[k] / counts[k] if counts[k] else None for k in keys})
        (stage / "corruption.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_report(stage, report)
        stage.rename(output)
    print(output / "corruption.html")
