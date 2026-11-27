"""Extract small desktop previews from the same reports saved by the CLI."""

import base64
import io
import json
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


@dataclass
class Card:
    label: str
    detail: str
    image: str = ""  # Embedded data URI, exactly as written by the report.


class ReportImages(HTMLParser):
    def __init__(self, gallery, titles=("Input", "Raw field", "Mean-centered field")):
        super().__init__()
        self.gallery = gallery
        self.titles = titles
        self.in_body = False
        self.cell = None
        self.row = []
        self.cards = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.cards and (self.gallery or len(self.cards) == 3):
            return
        if self.gallery:
            if tag == "tbody":
                self.in_body = True
            if self.in_body and tag == "td":
                self.cell = ["", ""]
            if tag == "img" and self.cell is not None:
                self.cell[1] = attrs.get("src", "")
        elif tag == "img":
            label = attrs.get("alt", "")
            # The first critic is the baseline; match whole captions before the scale.
            title = label.partition(" (")[0]
            if title in self.titles:
                self.cards.append(Card(title, label[len(title):].strip(" ()"), attrs.get("src", "")))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[0] += data

    def handle_endtag(self, tag):
        if not self.gallery or self.cards:
            return
        if tag == "td" and self.cell is not None:
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr" and len(self.row) == 5:
            query, train, train_d, heldout, heldout_d = self.row
            self.cards = [
                Card("Generated", query[0], query[1]),
                Card("Nearest training", f"{train[0]}\nDistance {train_d[0]}", train[1]),
                Card("Nearest held-out", f"{heldout[0]}\nDistance {heldout_d[0]}", heldout[1]),
            ]


def _report_cards(path, parser):
    # Read through the first example. Large standalone reports embed many image payloads.
    with path.open(encoding="utf-8") as stream:
        for _ in range(96):
            chunk = stream.read(128 * 1024)
            if not chunk:
                break
            parser.feed(chunk)
            if len(parser.cards) == 3:
                break
    return parser.cards


def _sparkline(x_values, y_values, low, high):
    """Draw a small score trend with its latest point marked."""
    width, height, pad = 148, 64, 5
    chart = Image.new("RGB", (width, height), "#edf0ed")
    draw = ImageDraw.Draw(chart)
    x_min, x_max = min(x_values), max(x_values)
    points = []
    for x, y in zip(x_values, y_values):
        px = (x - x_min) / (x_max - x_min) if x_max != x_min else 0.5
        py = (y - low) / (high - low) if high != low else 0.5
        points.append((pad + px * (width - 2 * pad), height - pad - py * (height - 2 * pad)))
    if len(points) > 1:
        draw.line(points, fill="#24665e", width=2)
    x, y = points[-1]
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#193f39")
    buf = io.BytesIO()
    chart.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _timeline_preview(report):
    checkpoints = report["checkpoints"]
    if not checkpoints:
        return None
    epochs = [item["epoch"] for item in checkpoints]
    spaced = all(value is not None for value in epochs) and all(a < b for a, b in zip(epochs, epochs[1:]))
    x_values = epochs if spaced else list(range(len(checkpoints)))
    real = [item["real"]["score"] for item in checkpoints]
    generated = [item["generated"]["score"] for item in checkpoints]
    gaps = [item["gap"] for item in checkpoints]
    low, high = min(min(real), min(generated)), max(max(real), max(generated))
    cards = []
    for title, ys, scale in (("Real score", real, (low, high)), ("Generated score", generated, (low, high)),
                             ("Real minus generated", gaps, (min(gaps), max(gaps)))):
        cards.append(Card(title, f"Latest {ys[-1]:.4g}", _sparkline(x_values, ys, *scale)))
    note = (f"Real and generated share a vertical scale. Latest midpoint {checkpoints[-1]['midpoint']:.4g}. "
            "Open the full report for spatial field statistics.")
    return f"{checkpoints[0]['label']}  to  {checkpoints[-1]['label']}", cards, note


def _corruption_preview(files):
    report = json.loads(files["corruption.json"].read_text(encoding="utf-8"))
    summary = report["summary"]
    examples = report["examples"]
    def number(value):
        return "undefined" if value is None else f"{value:.4g}"
    note = (f"{summary['valid_contrasts']} of {summary['images']} images have a defined contrast. "
            f"Mean inside minus outside {number(summary['contrast'])}. "
            f"Mean contrast after subtracting the shifted-mask control {number(summary['adjusted_contrast'])}.")
    if examples and "corruption.html" in files:
        cards = _report_cards(files["corruption.html"], ReportImages(
            False, ("Corrupted input", "Corruption mask", "Response overlay")))
        if len(cards) == 3:
            return examples[0]["image_id"], cards, note
    return "Field response by mask", [
        Card("Mean inside", number(summary["inside_mean"])), Card("Mean outside", number(summary["outside_mean"])),
        Card("Shifted-mask contrast", number(summary["control_mean"])),
    ], note


def preview_for(paths):
    files = {p.name: p for p in paths}
    if "timeline.json" in files:
        return _timeline_preview(json.loads(files["timeline.json"].read_text(encoding="utf-8")))
    if "corruption.json" in files:
        return _corruption_preview(files)
    if "fields.html" in files or "gallery.html" in files:
        gallery = "gallery.html" in files
        parser = ReportImages(gallery)
        path = files["gallery.html" if gallery else "fields.html"]
        _report_cards(path, parser)
        if len(parser.cards) == 3:
            if gallery:
                note = ("One or more caches contain IDs only. Supply their original image folders for thumbnails."
                        if any(not c.image for c in parser.cards) else
                        "Closest generated-to-training match in this gallery, measured in feature space.")
                return "Generated sample and nearest matches", parser.cards, note
            notes = ["Blue is negative, cream is zero and orange is positive. Each raw or centered view "
                     "shares its scale across checkpoints."]
            heading = "Spatial fields"
            if "fields.json" in files:
                critic = json.loads(files["fields.json"].read_text(encoding="utf-8"))["critics"][0]
                model = Path(critic["model"])
                label = (Path(model.parent.name) / model.name).as_posix()
                heading += "   /   " + label
                mae = critic["mean_absolute_difference"]
                magnitude = f"{mae:.4g}" if mae is not None else "undefined"
                notes.append(f"After translation, {critic['overlap_cells']} of {critic['total_cells']} field "
                             f"cells overlap. Mean absolute aligned difference: {magnitude}.")
            return heading, parser.cards, " ".join(notes)
    if "agreement.json" in files:
        report = json.loads(files["agreement.json"].read_text(encoding="utf-8"))
        for pool, group in report["pools"].items():
            if not group["pairs"]:
                continue
            pair = group["pairs"][0]
            normalized, rho = pair["normalized"], pair["spearman_rho"]
            settings = report["settings"]
            return f"{pair['first']} vs {pair['second']}   /   {pool}", [
                Card("Within raw margin", f"{pair['raw']['fraction_within_margin']:.1%}"),
                Card("Within normalized margin",
                     f"{normalized['fraction_within_margin']:.1%}" if normalized else "Undefined"),
                Card("Spearman correlation", f"{rho:.3f}" if rho is not None else "Undefined")
            ], (f"{group['count']} paired images. Margins: {settings['raw_margin']:g} raw score units "
                f"and {settings['normalized_margin']:g} calibration IQRs.")
    return None


def thumbnail_png(uri):
    if not uri.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
        return None
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1], validate=True))) as image:
        if max(image.size) > 700:
            return None
        image = image.convert("RGB")
        fitted = ImageOps.contain(image, (148, 116), Image.Resampling.NEAREST)
        tile = Image.new("RGB", (148, 116), "#edf0ed")
        tile.paste(fitted, ((tile.width - fitted.width) // 2, (tile.height - fitted.height) // 2))
        buffer = io.BytesIO()
        tile.save(buffer, "PNG")
        return buffer.getvalue()
