"""Inspect exact feature-space neighbors of generated images against two real splits."""

import base64
import csv
import html
import io
import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.distance import cdist

from . import __version__, features


@dataclass
class _Split:
    ids: list[str]
    root: Path | None
    protocol: str
    matrix: np.ndarray | None


def _image_path(root, image_id):
    path = (root / image_id).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing image or path outside the supplied root: {image_id}")
    return path


def _load_split(source, root):
    source = Path(source)
    if source.is_dir():
        if root is not None:
            raise ValueError(f"An image root is only used with a feature cache: {source}")
        ids = [p.relative_to(source).as_posix() for p in features.image_paths(source)]
        return _Split(ids, source.resolve(), features.FEATURE_PROTOCOL, None)
    if source.suffix.lower() != ".npz":
        raise ValueError(f"Expected an image directory or an ID-bearing .npz feature cache: {source}")
    with np.load(source, allow_pickle=False) as cache:
        if not {"features", "protocol", "image_ids"} <= set(cache.files):
            raise ValueError(f"Cache must contain features, protocol, and image_ids: {source}")
        matrix, ids, protocol = cache["features"], cache["image_ids"], cache["protocol"]
    if matrix.ndim != 2 or min(matrix.shape) < 1 or matrix.dtype.kind not in "iuf":
        raise ValueError(f"Expected a nonempty numeric N x D feature matrix: {source}")
    if not all(np.isfinite(matrix[i:i + 2048]).all() for i in range(0, len(matrix), 2048)):
        raise ValueError(f"Nonfinite features: {source}")
    if ids.shape != (len(matrix),) or ids.dtype.kind != "U" or protocol.shape != () or protocol.dtype.kind != "U":
        raise ValueError(f"Expected one string image ID per feature row and a scalar string protocol: {source}")
    ids = ids.tolist()
    if not str(protocol) or len(set(ids)) != len(ids):
        raise ValueError(f"Cache needs a feature protocol and unique image IDs: {source}")
    for image_id in ids:
        if (not image_id or "\0" in image_id or "\\" in image_id or PureWindowsPath(image_id).drive
                or image_id != Path(image_id).as_posix() or image_id == "." or Path(image_id).is_absolute()
                or ".." in Path(image_id).parts):
            raise ValueError(f"Expected a relative image ID in {source}: {image_id!r}")
    if root is not None:
        root = Path(root).resolve()
        if not root.is_dir():
            raise ValueError(f"Image root does not exist: {root}")
    return _Split(ids, root, str(protocol), matrix)


def _select(split, count, rng):
    if count == len(split.ids):
        return split
    indices = np.sort(rng.choice(len(split.ids), count, replace=False))
    matrix = split.matrix[indices] if split.matrix is not None else None
    return _Split([split.ids[i] for i in indices], split.root, split.protocol, matrix)


def _nearest(query, reference, block_size):
    """Exact Euclidean neighbors. Ties follow the input manifest order."""
    indices = np.zeros(len(query), dtype=np.int64)
    distances = np.full(len(query), np.inf)
    for i in range(0, len(query), block_size):
        batch = query[i:i + block_size]
        best = distances[i:i + len(batch)]
        best_indices = indices[i:i + len(batch)]
        for j in range(0, len(reference), block_size):
            tile = cdist(batch, reference[j:j + block_size], metric="euclidean")
            index = tile.argmin(axis=1)
            distance = tile[np.arange(len(batch)), index]
            update = distance < best
            best[update] = distance[update]
            best_indices[update] = j + index[update]
    if not np.isfinite(distances).all():
        raise ValueError("Feature distances overflowed. Check the scale of the input features.")
    return indices, distances


def _image_cell(split, index):
    image_id = split.ids[index]
    label = html.escape(image_id)
    if split.root is None:
        return f"<td>{label}</td>"
    path = _image_path(split.root, image_id)
    with Image.open(path) as image:
        thumbnail = ImageOps.exif_transpose(image).convert("RGB")
        thumbnail.thumbnail((160, 144), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        thumbnail.save(buffer, format="JPEG", quality=80)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<td><img alt="" src="data:image/jpeg;base64,{encoded}"><span>{label}</span></td>'


def _gallery(splits, matches, count):
    train, heldout, generated = splits
    train_idx, train_d = matches[0]
    heldout_idx, heldout_d = matches[1]
    control_idx, control_d = matches[2]
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Nearest-neighbor gallery</title>
<style>body{font:1rem/1.5 system-ui,sans-serif;max-width:72rem;margin:2rem auto;padding:0 1rem;color:#182924}
h1,h2{line-height:1.15}section{overflow-x:auto}table{border-collapse:collapse;width:100%}td,th{text-align:left;
padding:.6rem;border-bottom:1px solid #ccd5ce;vertical-align:top}td span{display:block;overflow-wrap:anywhere}
img{max-width:10rem;height:auto;display:block}p{max-width:70ch}</style><main><h1>Nearest-neighbor gallery</h1>''',
             f"<p>Each real reference pool contains {len(train.ids)} images. Distances are Euclidean in the "
             "supplied feature space. Each table shows the closest matches to training images first. "
             "The CSV includes all queries. Visually inspect unusually close matches for possible copying.</p>"]
    if any(s.root is None for s in splits):
        parts.append("<p>Supply the original image root for each cache to embed its thumbnails. "
                     "Caches without a root display image IDs.</p>")
    parts.append("<h2>Generated images</h2><section><table><thead><tr><th>Generated</th><th>Nearest training</th>"
                 "<th>Distance</th><th>Nearest held-out</th><th>Distance</th></tr></thead><tbody>")
    for i in np.argsort(train_d, kind="stable")[:count]:
        parts.extend(("<tr>", _image_cell(generated, i), _image_cell(train, train_idx[i]),
                      f"<td>{train_d[i]:.5g}</td>", _image_cell(heldout, heldout_idx[i]),
                      f"<td>{heldout_d[i]:.5g}</td></tr>"))
    parts.append("</tbody></table></section><h2>Held-out control</h2><section><table><thead><tr>"
                 "<th>Held-out</th><th>Nearest training</th><th>Distance</th></tr></thead><tbody>")
    for i in np.argsort(control_d, kind="stable")[:count]:
        parts.extend(("<tr>", _image_cell(heldout, i), _image_cell(train, control_idx[i]),
                      f"<td>{control_d[i]:.5g}</td></tr>"))
    parts.append("</tbody></table></section></main></html>")
    return "\n".join(parts)


def neighbors(train, heldout, generated, output_dir, *, train_root=None, heldout_root=None,
              generated_root=None, batch_size=32, block_size=256, reference_count=None,
              gallery_count=24, seed=0):
    """Write paired generated/reference matches and a held-out-to-training control."""
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if min(batch_size, block_size, gallery_count) < 1 or seed < 0:
        raise ValueError("Batch, block and gallery sizes must be positive and seed nonnegative.")
    if Path(train).resolve() == Path(heldout).resolve():
        raise ValueError("Training and held-out inputs must be distinct.")
    splits = [_load_split(path, root) for path, root in
              ((train, train_root), (heldout, heldout_root), (generated, generated_root))]
    if len({s.protocol for s in splits}) != 1:
        raise ValueError("Feature protocols differ between inputs.")
    available = [len(s.ids) for s in splits]
    count = min(available[:2]) if reference_count is None else reference_count
    if not 1 <= count <= min(available[:2]):
        raise ValueError("reference_count must fit in both real reference pools.")
    full_paths = [None if s.root is None else [_image_path(s.root, image_id) for image_id in s.ids]
                  for s in splits[:2]]
    if all(paths is not None for paths in full_paths) and set(full_paths[0]).intersection(full_paths[1]):
        raise ValueError("Training and held-out sources contain overlapping image paths.")
    rng = np.random.default_rng(seed)
    splits[:2] = [_select(s, count, rng) for s in splits[:2]]
    extractor = None
    for s in splits:
        if s.matrix is None:
            if extractor is None:
                extractor = features.build_inception_model()
            paths = [_image_path(s.root, image_id) for image_id in s.ids]
            s.matrix = features.extract_image_paths(paths, batch_size=batch_size, model=extractor)
    if len({s.matrix.shape[1] for s in splits}) != 1:
        raise ValueError("Feature dimensions differ between inputs.")
    train_set, heldout_set, generated_set = splits
    pairs = [("generated", generated_set, "train", train_set),
             ("generated", generated_set, "heldout", heldout_set),
             ("heldout", heldout_set, "train", train_set)]
    matches = [_nearest(query.matrix, ref.matrix, block_size) for _, query, _, ref in pairs]
    summary = dict(toolkit_version=__version__, feature_protocol=train_set.protocol,
                   distance="euclidean", dimensions=train_set.matrix.shape[1], seed=seed,
                   available=dict(zip(("train", "heldout", "generated"), available)),
                   reference_count=count, train_ids=train_set.ids, heldout_ids=heldout_set.ids,
                   gallery_count=gallery_count, distance_summary={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".gan-neighbors-") as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        with (stage / "neighbors.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("query_split", "query_id", "reference_split", "neighbor_id", "distance"))
            for (qname, query, rname, ref), (indices, d) in zip(pairs, matches):
                writer.writerows((qname, image_id, rname, ref.ids[j], distance)
                                 for image_id, j, distance in zip(query.ids, indices, d))
                summary["distance_summary"][f"{qname}_to_{rname}"] = dict(
                    queries=len(d), mean=float(np.mean(d)), median=float(np.median(d)),
                    p05=float(np.quantile(d, .05)), p95=float(np.quantile(d, .95)))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "gallery.html").write_text(_gallery(splits, matches, gallery_count), encoding="utf-8")
        stage.rename(output)
    return summary


def register(subparsers):
    from .cli import positive

    parser = subparsers.add_parser("neighbors", help="Inspect nearest training and held-out images")
    parser.add_argument("train", type=Path, help="Training directory or .npz cache with image IDs")
    parser.add_argument("heldout", type=Path, help="Held-out directory or .npz cache with image IDs")
    parser.add_argument("generated", type=Path, help="Generated directory or .npz cache with image IDs")
    parser.add_argument("output_dir", type=Path, help="New directory for the gallery and tabular matches")
    for name in ("train", "heldout", "generated"):
        parser.add_argument(f"--{name}-root", type=Path, help=f"Original images for the {name} cache thumbnails")
    parser.add_argument("--reference-count", type=positive, help="Number drawn from each real split (default: smaller pool size)")
    parser.add_argument("--gallery-count", type=positive, default=24, help="Maximum rows displayed per gallery table")
    parser.add_argument("--block-size", type=positive, default=256, help="Distance tile side")
    parser.add_argument("--batch-size", type=positive, default=32, help="Feature extraction batch size")
    parser.add_argument("--seed", type=int, default=0, help="Reference sampling seed")
    return parser


def run(args):
    options = vars(args).copy()
    options.pop("command")
    neighbors(**options)
    print(args.output_dir)
