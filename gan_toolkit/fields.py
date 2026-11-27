"""Inspect a spatial critic and compare its response to a translated input."""

import base64
import html
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from . import __version__
from .critics import _input_geometry, load_critic
from .features import load_image_batch
from .training import _digest


def register(subparsers):
    parser = subparsers.add_parser("fields", help="View a spatial critic's response before and after translation")
    parser.add_argument("image", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for fields.html, fields.json and fields.npz")
    parser.add_argument("--critic", type=Path, required=True, help="Trusted .keras spatial critic")
    parser.add_argument("--compare-critic", type=Path, help="Second critic or checkpoint with the same input geometry")
    parser.add_argument("--field-output", help="Spatial output name or zero-based index for a multi-output critic")
    parser.add_argument("--shift-y", type=int, default=0, help="Translate down by this many input pixels")
    parser.add_argument("--shift-x", type=int, default=1, help="Translate right by this many input pixels")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                        help="Resize geometry for critics with dynamic image dimensions")
    parser.add_argument("--value-range", choices=["minus-one-one", "zero-one", "zero-255"], default="minus-one-one")
    parser.add_argument("--definitions", type=Path, help="Trusted Python file defining custom Keras layers")
    return parser


def _translate(pixels, dy, dx):
    height, width = pixels.shape[:2]
    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError("The translation must leave some of the input image in view.")
    result = np.zeros_like(pixels)
    target = (slice(max(dy, 0), height + min(dy, 0)), slice(max(dx, 0), width + min(dx, 0)))
    source = (slice(max(-dy, 0), height - max(dy, 0)), slice(max(-dx, 0), width - max(dx, 0)))
    result[target] = pixels[source]
    return result


def _spatial_output(model, output, selector):
    if selector is None:
        if isinstance(output, (list, tuple, dict)):
            raise ValueError("Select a spatial score map with --field-output for a multi-output critic.")
        return output
    selector = str(selector)
    if isinstance(output, dict):
        if selector in output:
            return output[selector]
        raise ValueError(f"Unknown field output {selector!r}. Available dictionary keys: {list(output)}")
    outputs = list(output) if isinstance(output, (list, tuple)) else [output]
    names = list(getattr(model, "output_names", None) or [])
    if selector in names and len(names) == len(outputs):
        return outputs[names.index(selector)]
    if selector.isascii() and selector.isdecimal() and int(selector) < len(outputs):
        return outputs[int(selector)]
    raise ValueError(f"Unknown field output {selector!r}. Available names: {names}, indices: 0 to {len(outputs) - 1}")


def field_batch(model, pixels, value_range, field_output=None):
    """Return finite BHW spatial fields for a batch of channels-last pixels in [0,255]."""
    batch = np.asarray(pixels, dtype=np.float32)
    if batch.ndim != 4 or any(size == 0 for size in batch.shape):
        raise ValueError("Expected a nonempty NHWC image batch.")
    if value_range == "minus-one-one":
        batch = batch / 127.5 - 1
    elif value_range == "zero-one":
        batch = batch / 255
    elif value_range != "zero-255":
        raise ValueError("Unknown critic input value range.")
    output = _spatial_output(model, model(batch, training=False), field_output)
    values = np.asarray(output)
    if values.dtype.name == "bfloat16":
        values = values.astype(np.float32)
    if values.ndim == 4 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 3 or values.shape[0] != len(batch) or values.shape[1] * values.shape[2] <= 1:
        raise ValueError("Expected a spatial score map (B,H,W) or (B,H,W,1). Scalar scores cannot form a heatmap.")
    if values.dtype.kind not in "ifu" or not np.isfinite(values).all():
        raise ValueError("The critic produced a nonfinite or nonnumeric spatial field.")
    return values.astype(np.float64, copy=False)


def _field(model, pixels, value_range, field_output=None):
    return field_batch(model, pixels[None], value_range, field_output)[0]


def _align(translated, size, shift):
    """Sample the translated field at each reference center plus the applied displacement."""
    h, w = translated.shape
    y, x = np.indices((h, w), dtype=np.float64)
    target_y = y + shift[0] * h / size[0]
    target_x = x + shift[1] * w / size[1]
    overlap = (target_y >= 0) & (target_y <= h - 1) & (target_x >= 0) & (target_x <= w - 1)
    aligned = map_coordinates(translated, [target_y, target_x], order=1, mode="nearest", prefilter=False)
    aligned[~overlap] = np.nan
    return aligned, overlap


def _measure(model, pixels, moved, value_range, shift, field_output=None):
    raw = _field(model, pixels, value_range, field_output)
    shifted = _field(model, moved, value_range, field_output)
    if raw.shape != shifted.shape:
        raise ValueError("The spatial field shape changed between the two views.")
    aligned, overlap = _align(shifted, pixels.shape[:2], shift)
    delta = aligned - raw
    valid_delta = delta[overlap]
    arrays = dict(raw=raw, translated=shifted, centered=raw - raw.mean(),
                  translated_centered=shifted - shifted.mean(), aligned=aligned,
                  difference=delta, overlap=overlap)
    stats = dict(field_shape=list(raw.shape), raw_mean=float(raw.mean()), translated_mean=float(shifted.mean()),
                 raw_std=float(raw.std()), overlap_cells=int(overlap.sum()), total_cells=raw.size,
                 mean_absolute_difference=float(np.abs(valid_delta).mean()) if valid_delta.size else None,
                 root_mean_square_difference=float(np.sqrt(np.mean(valid_delta ** 2))) if valid_delta.size else None)
    return arrays, stats


def _image_uri(pixels):
    image = Image.fromarray(np.squeeze(pixels, axis=-1) if pixels.ndim == 3 and pixels.shape[-1] == 1 else pixels)
    image.thumbnail((700, 700))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _heatmap(values, limit):
    """Use a diverging palette with a fixed zero and an explicit missing-data color."""
    valid = np.isfinite(values)
    scaled = np.clip(np.where(valid, values, 0) / (limit or 1.0), -1, 1)
    neutral = np.array([246, 244, 236])
    ends = np.where(scaled[..., None] < 0, [22, 93, 145], [184, 64, 22])
    rgb = np.rint(neutral + np.abs(scaled[..., None]) * (ends - neutral)).astype("uint8")
    rgb[~valid] = [47, 52, 58]
    return rgb


def _limit(records, keys):
    limit = 0.0
    for arrays in records:
        for key in keys:
            values = arrays[key]
            valid = np.isfinite(values)
            if valid.any():
                limit = max(limit, float(np.abs(values[valid]).max()))
    return limit


def _overlay(pixels, colors):
    """Blend the spatial field with the source image under the same uniform-grid assumption."""
    image = pixels[..., 0] if pixels.shape[-1] == 1 else pixels
    source = Image.fromarray(image).convert("RGB")
    field = Image.fromarray(colors).resize(source.size, Image.Resampling.NEAREST)
    return np.asarray(Image.blend(source, field, 0.5))


def _figure(title, pixels):
    return (f'<figure><img src="{_image_uri(pixels)}" alt="{html.escape(title, quote=True)}">'
            f'<figcaption>{html.escape(title)}</figcaption></figure>')


def _html(report, records, pixels, moved):
    scales = report["color_limits"]
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Spatial critic explorer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6f1;color:#202c30;font:16px/1.55 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:2rem clamp(1rem,4vw,3rem)}h1,h2{line-height:1.15}
h1{font-size:clamp(2rem,5vw,3.6rem);margin:0 0 1rem}h2{margin:2.4rem 0 .6rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem}
figure{margin:0;background:white;border:1px solid #d3d8d6;padding:.7rem}img{display:block;width:100%;height:160px;
object-fit:contain;background:#eeefea;image-rendering:pixelated}figcaption{margin-top:.5rem;font-weight:600}
section{border-top:1px solid #acb7b5;margin-top:1.5rem}.legend{display:inline-block;width:6rem;height:10px;
background:linear-gradient(90deg,#165d91,#f6f4ec,#b84016)}code{overflow-wrap:anywhere}
</style><main><h1>Spatial critic explorer</h1>''',
             f'<p>{html.escape(report["image"])} &middot; Input size {pixels.shape[0]} &times; {pixels.shape[1]} pixels</p>',
             '<div class="grid">', _figure("Input", pixels), _figure("Translated input", moved), '</div>',
             f'<p>Translation in input pixels &nbsp; x = {report["shift_x"]}, y = {report["shift_y"]}. '
             'Positive values move the image right and down. Exposed input pixels are filled with zero before normalization.</p>',
             '<p><span class="legend"></span> Blue is negative, cream is zero and orange is positive. '
             'Each type of map shares a symmetric scale across all views and checkpoints. Dark gray is outside the overlap.</p>']
    for item, arrays in zip(report["critics"], records):
        parts.extend([f'<section><h2>{html.escape(item["label"])}</h2><code>{html.escape(item["model"])}</code>',
                      f'<p>Field {item["field_shape"][0]} &times; {item["field_shape"][1]} &middot; '
                      f'Raw mean {item["raw_mean"]:.5g} &middot; Translated mean {item["translated_mean"]:.5g}</p>',
                      '<div class="grid">'])
        for name, caption, scale in (("raw", "Raw field", "raw"), ("translated", "Raw translated field", "raw"),
                                     ("centered", "Mean-centered field", "centered"),
                                     ("translated_centered", "Mean-centered translated field", "centered"),
                                     ("difference", "Aligned translated minus original", "difference")):
            parts.append(_figure(f"{caption} (±{scales[scale]:.4g})", _heatmap(arrays[name], scales[scale])))
        colors = _heatmap(arrays["centered"], scales["centered"])
        parts.append(_figure("Mean-centered field over input", _overlay(pixels, colors)))
        mae = item["mean_absolute_difference"]
        score = "unavailable" if mae is None else f"{mae:.5g}"
        parts.append(f'</div><p>Mean absolute aligned difference {score} over {item["overlap_cells"]} '
                     f'of {item["total_cells"]} field cells.</p></section>')
    parts.extend(['<section><h2>How alignment is measured</h2><p>',
                  html.escape(report["geometry"]), '</p></section></main></html>'])
    return "".join(parts)


def run(args):
    output = Path(args.output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    paths = [args.critic] + ([args.compare_critic] if args.compare_critic else [])
    shift = (args.shift_y, args.shift_x)
    records, critics = [], []
    for index, path in enumerate(paths):
        model = load_critic(path)
        size, mode = _input_geometry(model, args.image_size)
        if index == 0:
            first_geometry = (size, mode)
            pixels = load_image_batch([args.image], size, mode=mode)[0]
            moved = _translate(pixels, *shift)
        elif (size, mode) != first_geometry:
            raise ValueError("Both critics must accept the same input size and channel mode.")
        fields, stats = _measure(model, pixels, moved, args.value_range, shift, args.field_output)
        prefix = f"critic_{index + 1}"
        records.append(fields)
        critics.append(dict(label=f"Critic {index + 1}", array_prefix=prefix, model=str(path),
                            sha256=_digest(path), **stats))
    limits = dict(raw=_limit(records, ["raw", "translated"]),
                  centered=_limit(records, ["centered", "translated_centered"]),
                  difference=_limit(records, ["difference"]))
    report = dict(toolkit_version=__version__, image=str(args.image), image_sha256=_digest(args.image),
                  input_shape=list(pixels.shape), value_range=args.value_range, field_output=args.field_output,
                  shift_y=shift[0], shift_x=shift[1],
                  color_limits=limits, critics=critics,
                  geometry="The grid is assumed to cover the input uniformly. At each original field center, "
                           "the translated field is bilinearly sampled at the center plus the shift scaled to field "
                           "cells. Only in-grid sampling locations enter the difference. The mask measures center "
                           "overlap. Receptive fields near the border can still see padding. Critics with cropped "
                           "or nonuniform grids need a model-specific coordinate mapping.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".gan-fields-") as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage / "fields.html").write_text(_html(report, records, pixels.astype("uint8"), moved.astype("uint8")),
                                            encoding="utf-8")
        (stage / "fields.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        arrays = {f'{item["array_prefix"]}_{name}': array
                  for item, fields in zip(critics, records) for name, array in fields.items()}
        np.savez_compressed(stage / "fields.npz", **arrays)
        stage.rename(output)
    print(output / "fields.html")
