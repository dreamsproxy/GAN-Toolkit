"""Create an offline toy image dataset for the README walkthrough."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(2026)
    for split, count in [("train", 64), ("validation", 32), ("calibration", 32)]:
        directory = args.directory / split
        directory.mkdir()
        for index in range(count):
            canvas = Image.new("RGB", (32, 32), (18, 23, 31))
            draw = ImageDraw.Draw(canvas)
            x, y = rng.integers(1, 13, size=2)
            size = int(rng.integers(7, 17))
            box = (int(x), int(y), int(x) + size, int(y) + size)
            fill = tuple(int(c) for c in rng.integers(70, 250, size=3))
            if index % 2:
                draw.ellipse(box, fill=fill)
            else:
                draw.rectangle(box, fill=fill)
            canvas.save(directory / f"{index:03d}.png")


if __name__ == "__main__":
    main()
