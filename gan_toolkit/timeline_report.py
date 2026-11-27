"""Standalone charts of spatial field statistics across frozen checkpoints."""

from html import escape

# Values are cohort means over per-image statistics.
MORPHOLOGY = (
    ("dc_fraction", "Offset energy fraction", "Squared spatial mean divided by mean squared field value."),
    ("centered_entropy", "Centered entropy", "Normalized entropy of absolute deviations from the field mean."),
    ("total_variation", "Total variation", "Horizontal plus vertical mean absolute differences in field units."),
    ("laplacian_energy", "Laplacian energy", "Mean squared four-neighbor Laplacian over interior cells, in squared field units."),
)

STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#f5f6f3;color:#192e2b;font:16px/1.5 system-ui,sans-serif}
main {max-width:1120px;margin:auto;padding:2rem clamp(1rem,4vw,3rem)}
header {border-bottom:2px solid #26584e;padding-bottom:1.25rem}
h1 {font-size:clamp(2rem,5vw,3.3rem);line-height:1.08;margin:.35rem 0 1rem}
h2 {font-size:1.45rem;margin:1.8rem 0 .6rem}h3 {font-size:1.1rem;margin:0}
p {margin:.4rem 0}a {color:#075f59;text-underline-offset:.18em}
nav {display:flex;gap:1rem;flex-wrap:wrap;margin-top:.7rem}
.grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:1rem}
article {border:1px solid #cbd5ce;padding:.9rem;background:#fff}
.hint,article p {font-size:.9rem;color:#435853}
svg {display:block;width:100%;height:auto;margin-top:.6rem}svg text {font:12px system-ui,sans-serif;fill:#435853}
.legend {display:flex;gap:1.4rem;flex-wrap:wrap;font-size:.86rem;margin-top:.5rem}
.key {display:inline-block;width:1.7rem;border-top:3px solid #126b61;vertical-align:middle;margin-right:.35rem}
.secondary {border-color:#a34320;border-top-style:dashed}
.table-wrap {overflow-x:auto}table {border-collapse:collapse;width:100%;white-space:nowrap}
td,th {text-align:right;border-bottom:1px solid #c8d2cc;padding:.42rem .7rem;font-variant-numeric:tabular-nums}
th:first-child,td:first-child {text-align:left}th {background:#eaf0eb}
@media print {body {background:white}.grid {grid-template-columns:repeat(2,1fr)}article,tr {break-inside:avoid}}
"""


def _number(value):
    return "Undefined" if value is None else format(value, ".5g")


def _axis(checkpoints):
    epochs = [c.get("epoch") for c in checkpoints]
    if all(isinstance(epoch, int) for epoch in epochs) and all(a < b for a, b in zip(epochs, epochs[1:])):
        return epochs, "Epoch"
    return list(range(1, len(checkpoints) + 1)), "Checkpoint order"


def _chart(title, description, series, checkpoints, axis, axis_title, bounded=False):
    """Break lines on undefined measurements and keep explicit epoch spacing."""
    values = [v for _, sequence in series for v in sequence if v is not None]
    panel = [f'<article><h3>{title}</h3><p>{description}</p>']
    if not values:
        return "".join(panel) + "<p>No defined measurements for this statistic.</p></article>"
    low, high = (0., 1.) if bounded else (min(values), max(values))
    if low == high:
        padding = max(abs(low) * .05, 1e-6) if low else 1.
        low, high = low - padding, high + padding
    left, right, top, bottom = 76, 492, 14, 148

    def x(value):
        if axis[-1] == axis[0]:
            return (left + right) / 2
        return left + (value - axis[0]) / (axis[-1] - axis[0]) * (right - left)

    def y(value):
        return bottom - (value - low) / (high - low) * (bottom - top)

    panel.append(f'<svg viewBox="0 0 510 192" role="img" aria-label="{escape(title)} against {axis_title}">')
    for tick in (low, low / 2 + high / 2, high):
        py = y(tick)
        panel.append(f'<path d="M{left},{py:.2f} H{right}" stroke="#dbe2dc"/>'
                     f'<text x="{left-7}" y="{py+4:.2f}" text-anchor="end">{_number(tick)}</text>')
    # Choose actual checkpoint ticks. Keep labels well separated with uneven epoch schedules.
    ticks = [axis[0]]
    for candidate in axis[1:-1]:
        if x(candidate) - x(ticks[-1]) >= 90 and x(axis[-1]) - x(candidate) >= 90:
            ticks.append(candidate)
    if len(axis) > 1:
        ticks.append(axis[-1])
    for tick in ticks:
        panel.append(f'<text x="{x(tick):.2f}" y="{bottom+17}" text-anchor="middle">{tick}</text>')
    panel.append(f'<text x="{(left+right)/2}" y="187" text-anchor="middle">{axis_title}</text>')
    for index, (name, sequence) in enumerate(series):
        color = ("#126b61", "#a34320")[index]
        dash = ' stroke-dasharray="6 4"' if index else ""
        path, markers = [], []
        start = True
        for checkpoint, xv, value in zip(checkpoints, axis, sequence):
            if value is None:
                start = True
                continue
            px, py = x(xv), y(value)
            path.append(f'{"M" if start else "L"}{px:.2f},{py:.2f}')
            start = False
            label = f"{escape(str(checkpoint['label']))} / {name} / {_number(value)}"
            if index:
                markers.append(f'<rect x="{px-2.75:.2f}" y="{py-2.75:.2f}" width="5.5" height="5.5" '
                               f'fill="white" stroke="{color}"><title>{label}</title></rect>')
            else:
                markers.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.8" '
                               f'fill="{color}"><title>{label}</title></circle>')
        panel.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        panel.extend(markers)
    panel.append('</svg><div class="legend">')
    for index, (name, _) in enumerate(series):
        panel.append(f'<span><i class="key{" secondary" if index else ""}"></i>{name}</span>')
    return "".join(panel) + '</div></article>'


def _cohorts(checkpoints, metric):
    return [(label, [c[cohort][metric] for c in checkpoints])
            for label, cohort in (("Real", "real"), ("Generated", "generated"))]


def write_report(path, report):
    """Write a self-contained dashboard adjacent to the underlying data exports."""
    checkpoints = report["checkpoints"]
    axis, axis_title = _axis(checkpoints)
    reducer = escape(str(report["settings"]["reducer"]))
    pools = report["pools"]
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width,initial-scale=1">'
             f'<title>Spatial field timeline</title><style>{STYLE}</style></head><body><main>'
             '<header><h1>Spatial field timeline</h1>',
             f'<p>{len(checkpoints)} checkpoints evaluated on fixed pools of '
             f'{pools["real"]["count"]} real and {pools["generated"]["count"]} generated images. '
             f'Per-image scores use the spatial {reducer}.</p>'
             '<nav><a href="timeline.csv">Checkpoint CSV</a><a href="timeline-images.csv">Per-image CSV</a>'
             '<a href="timeline.json">Full report</a></nav></header>',
             '<h2>Critic scores</h2><div class="grid">',
             _chart("Cohort means", "Mean per-image score within each fixed pool.",
                    _cohorts(checkpoints, "score"), checkpoints, axis, axis_title),
             _chart("Separation and shared drift", "Gap is real minus generated. Midpoint is their average.",
                    [(name, [c[key] for c in checkpoints]) for name, key in (("Gap", "gap"), ("Midpoint", "midpoint"))],
                    checkpoints, axis, axis_title), '</div><h2>Field structure</h2>',
             '<p class="hint">Each cohort mean uses images with a defined value. A gap in a curve marks a checkpoint '
             'where that statistic is undefined for the whole cohort.</p><div class="grid">']
    for key, title, desc in MORPHOLOGY:
        parts.append(_chart(title, desc, _cohorts(checkpoints, key), checkpoints, axis, axis_title,
                            bounded=key in {"dc_fraction", "centered_entropy"}))
    parts.append('</div><h2>Checkpoint scores</h2><div class="table-wrap"><table><thead><tr>')
    for heading in ("Checkpoint", "Order", "Epoch", "Field grid", "Real", "Generated", "Gap", "Midpoint"):
        parts.append(f'<th scope="col">{heading}</th>')
    parts.append('</tr></thead><tbody>')
    for i, checkpoint in enumerate(checkpoints, 1):
        height, width = checkpoint["field_shape"]
        epoch = checkpoint.get("epoch")
        parts.append(f'<tr><th scope="row">{escape(str(checkpoint["label"]))}</th><td>{i}</td>'
                     f'<td>{epoch if epoch is not None else "Unspecified"}</td><td>{height} &times; {width}</td>')
        for v in (checkpoint["real"]["score"], checkpoint["generated"]["score"], checkpoint["gap"], checkpoint["midpoint"]):
            parts.append(f'<td>{_number(v)}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div></main></body></html>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
