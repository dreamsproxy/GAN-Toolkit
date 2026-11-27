"""Measure paired scalar agreement of frozen critics on identical model inputs."""

import csv
import hashlib
import html
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

from . import __version__
from .critics import _input_geometry, _reduce_output, load_critic
from .features import image_paths, load_image_batch
from .training import _digest


def register(subparsers):
    from .cli import add_image_options, positive

    parser = subparsers.add_parser("agreement", help="Compare frozen critic scores on the same images")
    parser.add_argument("calibration_dir", type=Path, help="Disjoint real images for median/IQR calibration")
    parser.add_argument("output_dir", type=Path, help="New report directory")
    parser.add_argument("--critic", nargs=2, action="append", metavar=("LABEL", "MODEL"),
                        required=True, help="Repeat for at least two trusted .keras critics")
    parser.add_argument("--pool", nargs=2, action="append", metavar=("LABEL", "IMAGES"),
                        required=True, help="Repeat for held-out real or generated image directories")
    parser.add_argument("--raw-margin", type=float, default=0.1, help="Inclusive tolerance in original score units")
    parser.add_argument("--normalized-margin", type=float, default=0.1, help="Inclusive tolerance in calibration IQR units")
    parser.add_argument("--reducer", choices=["mean", "sum"], default="mean")
    parser.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")
    parser.add_argument("--image-size", nargs=2, type=positive, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--definitions", type=Path, help="Trusted Python file with custom Keras objects")
    add_image_options(parser)
    return parser


def _named_paths(pairs, kind):
    result = {}
    for label, path in pairs:
        if not label.strip() or label in result:
            raise ValueError(f"Each {kind} must have a unique, nonempty label: {label!r}")
        result[label] = Path(path)
    return result


def _score_pool(model, paths, size, mode, *, value_range, reducer, batch_size):
    """Hash the exact input to each inference call to verify pairing across critics."""
    hashes, scores = [], []
    for start in range(0, len(paths), batch_size):
        batch = load_image_batch(paths[start:start + batch_size], size, mode=mode)
        if value_range == "minus-one-one":
            batch = batch / 127.5 - 1.0
        elif value_range == "zero-one":
            batch = batch / 255.0
        hashes.extend(hashlib.sha256(image.astype("<f4", copy=False)).hexdigest() for image in batch)
        scores.append(_reduce_output(model(batch, training=False), len(batch), reducer))
    return np.concatenate(scores), hashes


def _differences(first, second, margin):
    difference = first - second
    absolute = np.abs(difference)
    return dict(mean_signed_difference=float(np.mean(difference)),
                mean_absolute_difference=float(np.mean(absolute)),
                median_absolute_difference=float(np.median(absolute)),
                max_absolute_difference=float(np.max(absolute)),
                fraction_within_margin=float(np.mean(absolute <= margin)))


def pair_metrics(first, second, normalized_first, normalized_second, raw_margin, normalized_margin):
    """The signed difference is first minus second; undefined quantities are None."""
    correlation = None
    if np.ptp(first) > 0 and np.ptp(second) > 0:
        correlation = float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])
    normalized = None
    if normalized_first is not None and normalized_second is not None:
        normalized = _differences(normalized_first, normalized_second, normalized_margin)
    return dict(spearman_rho=correlation, raw=_differences(first, second, raw_margin),
                normalized=normalized)


def _write_scores(path, pools, paths, hashes, scores, normalized):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pool", "image_id", "input_sha256", "critic", "raw", "normalized"])
        for pool_name, directory in pools.items():
            for index, image in enumerate(paths[pool_name]):
                image_id = image.relative_to(directory).as_posix()
                for name in scores:
                    adjusted = normalized[name][pool_name]
                    writer.writerow((pool_name, image_id, hashes[pool_name][index], name,
                                     scores[name][pool_name][index], None if adjusted is None else adjusted[index]))


def _write_matrix(path, report):
    names = list(report["critics"])
    labels = {name: html.escape(name) for name in names}
    settings = report["settings"]
    parts = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Critic agreement</title><style>
body{font:16px/1.5 system-ui;margin:2rem;color:#192d33}table{border-collapse:collapse}
td,th{border:1px solid #a8b9bc;padding:.6rem;text-align:left}td{white-space:nowrap}
th{background:#edf3f2}small{color:#35565d}</style><h1>Critic agreement</h1>""",
             f"<p>Raw tolerance {settings['raw_margin']:g} score units. "
             f"Normalized tolerance {settings['normalized_margin']:g} calibration IQR units. "
             "Percentages show the share of paired images within each tolerance. "
             "n/a indicates an undefined statistic.</p>",
             '<p><a href="paired_scores.csv">Per-image scores (CSV)</a> &middot; '
             '<a href="agreement.json">Full report (JSON)</a></p>']
    for pool, summary in report["pools"].items():
        pairs = {frozenset((pair["first"], pair["second"])): pair for pair in summary["pairs"]}
        parts.append(f"<h2>{html.escape(pool)}</h2><p>{summary['count']} paired images</p><table>"
                     '<thead><tr><th scope="col">Critic</th>')
        parts.extend(f'<th scope="col">{labels[name]}</th>' for name in names)
        parts.append("</tr></thead><tbody>")
        for first in names:
            parts.append(f'<tr><th scope="row">{labels[first]}</th>')
            for second in names:
                if first == second:
                    parts.append("<td>Self</td>")
                    continue
                pair = pairs[frozenset((first, second))]
                raw = pair["raw"]
                normalized = pair["normalized"]
                percent = "n/a" if normalized is None else f"{normalized['fraction_within_margin']:.1%}"
                rho = "n/a" if pair["spearman_rho"] is None else f"{pair['spearman_rho']:.3f}"
                difference = raw["mean_signed_difference"] * (1 if first == pair["first"] else -1)
                parts.append(f"<td>Raw {raw['fraction_within_margin']:.1%}<br>Normalized {percent}<br>"
                             f"<small>Rank correlation {rho}<br>Mean row minus column {difference:.4g}</small></td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
    parts.append("</html>")
    path.write_text("".join(parts), encoding="utf-8")


def agreement_report(calibration_dir, output_dir, *, critic, pool, raw_margin=0.1, normalized_margin=0.1,
                     reducer="mean", value_range="minus-one-one", image_size=None, batch_size=32,
                     limit=None, seed=0):
    """Score each preselected pool with one model at a time; commit a complete report."""
    models, evaluation = _named_paths(critic, "critic"), _named_paths(pool, "evaluation pool")
    if len(models) < 2 or not evaluation:
        raise ValueError("Agreement requires at least two critics and one evaluation pool.")
    if any(not np.isfinite(value) or value < 0 for value in [raw_margin, normalized_margin]):
        raise ValueError("Agreement margins must be finite and nonnegative.")
    if reducer not in {"mean", "sum"} or value_range not in {"zero-one", "minus-one-one", "zero-255"}:
        raise ValueError("Unknown critic reducer or input value range.")
    if batch_size < 1 or seed < 0:
        raise ValueError("Use a positive batch size and a nonnegative seed.")
    if "calibration" in evaluation:
        raise ValueError("The pool label 'calibration' is reserved.")
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    pools = {"calibration": Path(calibration_dir), **evaluation}
    paths = {name: image_paths(directory, seed=seed, limit=limit) for name, directory in pools.items()}
    if len(paths["calibration"]) < 2:
        raise ValueError("Use at least two disjoint real images for calibration.")

    geometry, fingerprints, scores, normalized, model_info = None, {}, {}, {}, {}
    for name, model_path in models.items():
        model = load_critic(model_path)
        size, mode = _input_geometry(model, image_size)
        if geometry is not None and geometry != (size, mode):
            raise ValueError("Critics must accept identical image sizes and channel modes.")
        geometry = (size, mode)
        scores[name] = {}
        for group, selected in paths.items():
            values, hashes = _score_pool(model, selected, size, mode, value_range=value_range,
                                        reducer=reducer, batch_size=batch_size)
            if group in fingerprints and fingerprints[group] != hashes:
                raise ValueError(f"Inputs in {group!r} changed while scoring critics.")
            fingerprints[group] = hashes
            scores[name][group] = values
        del model
        if len(scores) == 1:
            calibration_hashes = set(fingerprints["calibration"])
            for group in evaluation:
                if calibration_hashes.intersection(fingerprints[group]):
                    raise ValueError(f"Calibration images overlap with {group!r} after preprocessing.")
        q25, median, q75 = np.percentile(scores[name]["calibration"], [25, 50, 75])
        iqr = float(q75 - q25)
        normalized[name] = {group: (values - median) / iqr if iqr > 0 else None
                            for group, values in scores[name].items()}
        model_info[name] = dict(model=str(model_path), model_sha256=_digest(model_path), median=float(median), iqr=iqr,
                                normalization_status="ok" if iqr > 0 else "zero_calibration_iqr")

    summaries = {}
    for group, directory in evaluation.items():
        pairs = []
        for first, second in combinations(models, 2):
            stats = pair_metrics(scores[first][group], scores[second][group],
                                 normalized[first][group], normalized[second][group],
                                 raw_margin, normalized_margin)
            same_checkpoint = model_info[first]["model_sha256"] == model_info[second]["model_sha256"]
            pairs.append(dict(first=first, second=second, same_checkpoint=same_checkpoint, **stats))
        summaries[group] = dict(directory=str(directory), count=len(paths[group]), pairs=pairs)
    report = dict(toolkit_version=__version__, calibration=dict(directory=str(calibration_dir),
                  count=len(paths["calibration"]), method="(raw - calibration median) / calibration IQR"),
                  settings=dict(raw_margin=raw_margin, normalized_margin=normalized_margin, reducer=reducer,
                                value_range=value_range, image_size=list(size), image_mode=mode,
                                seed=seed, limit=limit, batch_size=batch_size),
                  critics=model_info, pools=summaries, paired_scores="paired_scores.csv", matrix="agreement.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".gan-agreement-") as temporary:
        stage = Path(temporary) / "report"
        stage.mkdir()
        _write_scores(stage / "paired_scores.csv", pools, paths, fingerprints, scores, normalized)
        _write_matrix(stage / "agreement.html", report)
        (stage / "agreement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    return report


def run(args):
    options = {key: value for key, value in vars(args).items() if key not in {"command", "definitions"}}
    agreement_report(**options)
    print(args.output_dir)
