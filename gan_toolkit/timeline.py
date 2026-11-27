"""Track the spatial response of a sequence of critics on two fixed image pools."""

import csv
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__, fields
from .critics import _input_geometry, load_critic
from .features import image_paths, load_image_batch
from .training import _digest


METRICS = ("score", "dc_fraction", "centered_entropy", "total_variation", "laplacian_energy")


def register(subparsers):
    from .cli import add_image_options, positive

    parser = subparsers.add_parser("timeline", help="Track spatial critic fields on fixed image pools across checkpoints")
    parser.add_argument("real", type=Path, help="Fixed real-image directory")
    parser.add_argument("generated", type=Path, help="Fixed generated-image directory")
    parser.add_argument("output_dir", type=Path, help="New report directory")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--exports", type=Path, help="Directory of numbered checkpoint folders in chronological order")
    sources.add_argument("--critic", nargs=2, action="append", metavar=("LABEL", "MODEL"),
                         help="Repeat in the desired order for explicitly named .keras critics")
    parser.add_argument("--reducer", choices=["mean", "sum"], default="mean", help="Per-image spatial score reducer")
    parser.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")
    parser.add_argument("--image-size", nargs=2, type=positive, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--field-output", help="Name or zero-based index of the spatial output of a multi-output critic")
    parser.add_argument("--definitions", type=Path, help="Trusted Python module registering custom Keras objects")
    add_image_options(parser)
    return parser


def _checkpoints(exports, critics):
    if bool(exports) == bool(critics):
        raise ValueError("Choose either --exports or one or more --critic entries.")
    if critics:
        ordered = []
        labels = set()
        for label, model in critics:
            if not label.strip() or label in labels:
                raise ValueError("Checkpoint labels must be unique and nonempty.")
            ordered.append((label, None, Path(model)))
            labels.add(label)
        return ordered

    if not exports.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {exports}")
    by_epoch = {}
    for folder in exports.iterdir():
        match = re.fullmatch(r"(?:epoch-)?([0-9]+)", folder.name)
        if not folder.is_dir() or not match:
            continue
        models = [path for path in (folder / "critic.keras", folder / "c_model.keras") if path.is_file()]
        if len(models) != 1:
            raise ValueError(f"Expected exactly one critic.keras or c_model.keras in {folder}.")
        epoch = int(match[1])
        if epoch in by_epoch:
            raise ValueError(f"Duplicate checkpoint epoch {epoch} in {exports}.")
        by_epoch[epoch] = (folder.name, epoch, models[0])
    if not by_epoch:
        raise ValueError(f"No numbered critic checkpoints found in {exports}.")
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def field_statistics(maps, reducer):
    """One value per image for each metric. Undefined quantities use NaN internally."""
    maps = np.asarray(maps, dtype=np.float64)
    axes = (1, 2)
    mean = maps.mean(axis=axes)
    score = maps.sum(axis=axes) if reducer == "sum" else mean
    energy = np.square(maps).mean(axis=axes)
    dc = np.divide(np.square(mean), energy, out=np.full_like(mean, np.nan), where=energy > 0)

    magnitude = np.abs(maps - mean[:, None, None])
    mass = magnitude.sum(axis=axes)
    varying = np.ptp(maps, axis=axes) > 0
    probabilities = np.divide(magnitude, mass[:, None, None], out=np.zeros_like(maps),
                              where=mass[:, None, None] > 0)
    logp = np.log(probabilities, out=np.zeros_like(maps), where=probabilities > 0)
    entropy = -(probabilities * logp).sum(axis=axes) / np.log(maps.shape[1] * maps.shape[2])
    entropy[~varying] = np.nan

    tv = np.zeros_like(mean)
    for axis in axes:
        if maps.shape[axis] > 1:
            tv += np.abs(np.diff(maps, axis=axis)).mean(axis=axes)

    lap_energy = np.full_like(mean, np.nan)
    if min(maps.shape[1:]) >= 3:
        lap = (maps[:, :-2, 1:-1] + maps[:, 2:, 1:-1] + maps[:, 1:-1, :-2]
               + maps[:, 1:-1, 2:] - 4 * maps[:, 1:-1, 1:-1])
        lap_energy = np.square(lap).mean(axis=axes)
    return dict(score=score, dc_fraction=dc, centered_entropy=entropy,
                total_variation=tv, laplacian_energy=lap_energy)


def _pool_stats(model, paths, root, known_hashes, args, size, mode, batch_size, expected_grid, writer, checkpoint, pool):
    totals = dict.fromkeys(METRICS, 0.0)
    counts = dict.fromkeys(METRICS, 0)
    label, epoch, _ = checkpoint
    for start in range(0, len(paths), batch_size):
        selected = paths[start:start + batch_size]
        pixels = load_image_batch(selected, size, mode=mode)
        for path, image in zip(selected, pixels):
            image_id = path.relative_to(root).as_posix()
            digest = hashlib.sha256(np.ascontiguousarray(image, dtype=np.uint8)).hexdigest()
            if known_hashes.setdefault(image_id, digest) != digest:
                raise ValueError(f"Image changed between checkpoints in {pool}: {image_id}")
        if len(selected) < batch_size:
            padding = np.repeat(pixels[-1:], batch_size - len(selected), axis=0)
            pixels = np.concatenate((pixels, padding), axis=0)
        maps = fields.field_batch(model, pixels, args.value_range, field_output=args.field_output)[:len(selected)]
        grid = maps.shape[1:]
        if expected_grid is None:
            expected_grid = grid
        if grid != expected_grid:
            raise ValueError(f"Spatial field grid {grid} differs from {expected_grid} at {label}.")
        metrics = field_statistics(maps, args.reducer)
        for key, values in metrics.items():
            defined = np.isfinite(values)
            if np.isinf(values).any():
                raise ValueError(f"Overflow computing {key} at {label}.")
            totals[key] += float(values[defined].sum())
            counts[key] += int(defined.sum())
        for index, path in enumerate(selected):
            image_id = path.relative_to(root).as_posix()
            values = [float(metrics[k][index]) if np.isfinite(metrics[k][index]) else None for k in METRICS]
            writer.writerow([label, epoch, pool, image_id, known_hashes[image_id], *values])
    return ({key: totals[key] / counts[key] if counts[key] else None for key in METRICS}, counts, expected_grid)


def run(args):
    from .timeline_report import write_report

    output = args.output_dir
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if args.seed < 0:
        raise ValueError("Seed must be nonnegative.")
    checkpoints = _checkpoints(args.exports, args.critic)
    roots = {"real": args.real, "generated": args.generated}
    paths = {pool: image_paths(root, limit=args.limit, seed=args.seed) for pool, root in roots.items()}
    hashes = {pool: {} for pool in roots}
    settings = dict(reducer=args.reducer, value_range=args.value_range, field_output=args.field_output,
                    batch_size=args.batch_size, limit=args.limit, seed=args.seed, image_policy="fixed images",
                    image_protocol="Pillow EXIF transpose, mode conversion, bilinear resize; SHA-256 of resized uint8 HWC",
                    tail_policy="Repeat the last image to fill the batch. Discard padded outputs.",
                    ordering="numeric epoch" if args.exports else "explicit critic order")
    report = dict(toolkit_version=__version__, settings=settings, pools={}, checkpoints=[],
                  metric_definitions={
                      "score": "Spatial mean or sum of the raw field per image.",
                      "dc_fraction": "Squared mean divided by mean square. Undefined for an all-zero field.",
                      "centered_entropy": "Entropy of normalized absolute deviations from the field mean, divided by log(cell count). Undefined for constant fields.",
                      "total_variation": "Sum of mean absolute horizontal and vertical differences. A singleton axis contributes zero.",
                      "laplacian_energy": "Mean square of the four-neighbor Laplacian on interior cells. Undefined for grids smaller than three along either axis.",
                      "aggregation": "Arithmetic mean over defined images. Counts accompany each pool and metric.",
                      "gap": "Real mean score minus generated mean score.",
                      "midpoint": "Average of real and generated mean scores, with equal pool weight.",
                  })
    output.parent.mkdir(parents=True, exist_ok=True)
    geometry, grid, batch_size = None, None, None
    with TemporaryDirectory(dir=output.parent, prefix=".gan-timeline-") as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        with (stage / "timeline-images.csv").open("w", encoding="utf-8", newline="") as per_image, \
                (stage / "timeline.csv").open("w", encoding="utf-8", newline="") as summary:
            sample_writer, summary_writer = csv.writer(per_image), csv.writer(summary)
            sample_writer.writerow(["checkpoint", "epoch", "pool", "image_id", "input_sha256", *METRICS])
            summary_writer.writerow(["checkpoint", "epoch", "model_sha256", "gap", "midpoint",
                                     *(f"{p}_{k}" for p in roots for k in METRICS),
                                     *(f"{p}_{k}_count" for p in roots for k in METRICS)])
            for checkpoint in checkpoints:
                label, epoch, path = checkpoint
                fingerprint = _digest(path)
                model = load_critic(path)
                size, mode = _input_geometry(model, args.image_size)
                if geometry is not None and geometry != (size, mode):
                    raise ValueError(f"Checkpoint {label} requires different input geometry.")
                geometry = (size, mode)
                fixed_batch = model.input_shape[0]
                if batch_size is None:
                    batch_size = int(fixed_batch) if fixed_batch is not None else args.batch_size
                if fixed_batch is not None and fixed_batch != batch_size:
                    raise ValueError(f"Checkpoint {label} requires batch size {fixed_batch}. Earlier checkpoints were "
                                     f"scored with {batch_size}. Select compatible critics and use --batch-size "
                                     f"{fixed_batch} if the first critic accepts dynamic batches.")
                row = dict(label=label, epoch=epoch, model=str(path), sha256=fingerprint,
                           model_batch_size=fixed_batch, defined_counts={})
                for pool, root in roots.items():
                    row[pool], row["defined_counts"][pool], grid = _pool_stats(
                        model, paths[pool], root, hashes[pool], args, size, mode, batch_size, grid, sample_writer, checkpoint, pool)
                row["field_shape"] = list(grid)
                real, fake = row["real"]["score"], row["generated"]["score"]
                row.update(gap=real - fake, midpoint=(real + fake) / 2)
                report["checkpoints"].append(row)
                summary_writer.writerow([label, epoch, fingerprint, row["gap"], row["midpoint"],
                                         *(row[p][k] for p in roots for k in METRICS),
                                         *(row["defined_counts"][p][k] for p in roots for k in METRICS)])
                del model
        settings.update(image_size=list(geometry[0]), mode=geometry[1], effective_batch_size=batch_size)
        report["pools"] = {key: dict(directory=str(root), count=len(paths[key]), image_hashes=hashes[key])
                           for key, root in roots.items()}
        (stage / "timeline.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_report(stage / "timeline.html", report)
        stage.rename(output)
    print(output / "timeline.html")
