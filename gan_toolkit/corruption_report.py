"""Render a local report of paired image corruptions and spatial critic responses."""

from html import escape
from urllib.parse import quote

import numpy as np
from PIL import Image

from .fields import _figure


_COLUMNS = (
    ("inside_mean", "Inside mask"),
    ("outside_mean", "Outside mask"),
    ("contrast", "Inside minus outside"),
    ("control_mean", "Shifted-mask contrast"),
    ("adjusted_contrast", "Above control"),
)

_STYLE = """
:root {color-scheme:light; font:16px/1.5 system-ui,sans-serif; color:#223131; background:#f5f6f2}
* {box-sizing:border-box}
body {margin:0}
main {max-width:1180px; margin:auto; padding:2rem clamp(1rem,4vw,3rem)}
h1,h2,h3 {line-height:1.2; color:#193b37}
h1 {font-size:clamp(1.8rem,5vw,3rem); margin:.5rem 0}
h2 {margin:2rem 0 .5rem}
p {max-width:86ch; margin:.5rem 0 1rem}
a {color:#145d54} nav a {margin-right:1rem}
.scroll {overflow-x:auto}
table {border-collapse:collapse; width:100%; background:white; font-variant-numeric:tabular-nums}
th,td {text-align:right; padding:.6rem; border-bottom:1px solid #becdc6; vertical-align:bottom}
th {font-size:.88rem; color:#34514b}
.example {margin:1.5rem 0; padding:1rem; background:#fff; border:1px solid #ced6d0}
h3 {margin:0 0 .9rem; overflow-wrap:anywhere}
.views {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr)); gap:.65rem}
figure {margin:0}
img {display:block; width:100%; height:10rem; object-fit:contain; background:#eceeeb; image-rendering:pixelated}
figcaption {font-size:.9rem; font-weight:600; margin:.35rem 0}
.example .scroll {margin-top:.7rem}
.scale {background:linear-gradient(90deg,#1d2533,#ffc04a); display:inline-block; width:6rem; height:.75rem}
"""


def _table(record):
    headers = "".join(f'<th scope="col">{name}</th>' for _, name in _COLUMNS)
    cells = []
    for key, _ in _COLUMNS:
        value = record[key]
        cells.append("<td>Undefined</td>" if value is None else f"<td>{value:.5g}</td>")
    return (f'<div class="scroll"><table><thead><tr>{headers}</tr></thead>'
            f'<tbody><tr>{"".join(cells)}</tr></tbody></table></div>')


def _thumbnail(pixels, *, discrete=False):
    image = Image.fromarray(pixels[..., 0] if pixels.ndim == 3 and pixels.shape[-1] == 1 else pixels)
    image.thumbnail((360, 360), Image.Resampling.NEAREST if discrete else Image.Resampling.LANCZOS)
    return np.asarray(image)


def _views(arrays, limit):
    response = arrays["response"]
    strength = np.clip(response / limit, 0, 1) if limit else np.zeros_like(response)
    dark = np.array([29, 37, 51])
    bright = np.array([255, 192, 74])
    colors = np.rint(dark + strength[..., None] * (bright - dark)).astype(np.uint8)
    changed = _thumbnail(arrays["corrupted"])
    rgb = Image.fromarray(changed).convert("RGB")
    # Blend only where a field cell changed. Preserve the original image for a flat response.
    opacity = Image.fromarray(np.rint(strength * 200).astype(np.uint8)).resize(rgb.size, Image.Resampling.NEAREST)
    overlay = Image.composite(Image.new("RGB", rgb.size, tuple(bright.tolist())), rgb, opacity)
    return "".join([
        _figure("Clean input", _thumbnail(arrays["clean"])),
        _figure("Corrupted input", changed),
        _figure("Corruption mask", _thumbnail(arrays["mask"].astype(np.uint8) * 255, discrete=True)),
        _figure("Absolute field change", _thumbnail(colors, discrete=True)),
        _figure("Response overlay", np.asarray(overlay)),
    ])


def write_report(stage, report):
    """Write an offline HTML report. Limit memory use to one illustrated pair at a time."""
    examples = report["examples"]
    limit = 0.0
    for example in examples:
        with np.load(stage / example["archive"], allow_pickle=False) as arrays:
            limit = max(limit, float(np.max(arrays["response"])))
    summary = report["summary"]
    protocol = report["protocol"]
    with (stage / "corruption.html").open("w", encoding="utf-8") as out:
        out.write(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                  f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                  f'<title>Corruption localization</title><style>{_STYLE}</style></head><body><main>'
                  '<h1>Corruption localization</h1>'
                  '<p>How strongly does the critic respond inside the altered region compared with the rest of the image?</p>'
                  '<nav aria-label="Report files"><a href="corruption.csv">All per-image measurements (CSV)</a>'
                  '<a href="corruption.json">Protocol and summary (JSON)</a></nav>'
                  f'<h2>Cohort results</h2><p>{summary["images"]} image pairs &middot; '
                  f'{summary["valid_contrasts"]} with defined contrast &middot; '
                  f'Corruption mode <code>{escape(str(protocol["mode"]))}</code></p>')
        out.write(_table(summary))
        if protocol["mode"] == "external" and "images_with_changes_outside_mask" in summary:
            outside = summary["images_with_changes_outside_mask"]
            out.write(f'<p>{outside} of {summary["images"]} supplied pairs have changed input pixels outside '
                      'the mask after preprocessing. Check the per-image CSV for differences before and after resizing.</p>')
        out.write('<p>Each image contributes one measurement to the cohort means when the value is defined. '
                  'The response at a field cell is the absolute difference between its clean and corrupted outputs. '
                  'Inside and outside means weight each cell by the fraction of its area covered or uncovered '
                  'by the mask, assuming the field grid uniformly covers the image.</p>'
                  '<p>The control moves the mask on the field grid, wrapping it at the edges, while keeping '
                  'the response fixed. It preserves mask area. Above control subtracts the mean shifted-mask '
                  'contrast from the observed contrast. Positive values indicate that the location of the '
                  'actual mask captures more response than the sampled control locations. A receptive field '
                  'can extend beyond the mask.</p>')
        if examples:
            out.write(f'<h2>Image pairs</h2><p>Showing {len(examples)} of {summary["images"]}. '
                      'White pixels mark the corruption mask. The overlay adds amber to the corrupted image '
                      'in proportion to the absolute field change.</p>'
                      f'<p><span class="scale"></span> &nbsp; 0 to {limit:.5g} '
                      'in critic field units across all displayed pairs.</p>')
        for example in examples:
            with np.load(stage / example["archive"], allow_pickle=False) as arrays:
                archive_url = quote(str(example["archive"]), safe="/")
                out.write(f'<section class="example"><h3>{escape(example["image_id"])}</h3>'
                          f'<div class="views">{_views(arrays, limit)}</div>{_table(example)}'
                          f'<p><a href="{archive_url}">Paired inputs, mask and response arrays (NPZ)</a></p></section>')
        out.write('</main></body></html>\n')
