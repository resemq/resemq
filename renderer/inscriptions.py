"""Stationary cup print and monitor time, measured in City.png coordinates."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ASSETS = Path(__file__).parent / "layers"


@lru_cache(maxsize=6)
def _layers(scale):
    # The letter mask carries the curvature of both baselines.
    mask = Image.open(ASSETS / "inscription-mask.png")
    mask = (
        Image.blend(mask, mask.filter(ImageFilter.MaxFilter(3)), 0.215 if scale <= 2 else 0.055)
        .filter(ImageFilter.GaussianBlur(0.39))
        .resize((33 * scale, 17 * scale), Image.Resampling.LANCZOS)
    )
    ink = Image.new("RGB", (5, 1))
    ink.putdata(
        [(255, 199, 124), (255, 185, 111), (247, 179, 115), (234, 167, 108), (219, 152, 106)]
    )
    cup = ink.resize(mask.size, Image.Resampling.BICUBIC)
    cup.putalpha(mask)

    # Cover only the old status marks inside the bar, feathering at both edges.
    y, x = np.mgrid[: 9 * 16, : 30 * 16] / 16
    h = y - 0.022 * x
    opacity = np.minimum.reduce([(x + 1) / 4, 29 - x, h - 1, 7.6 - h]).clip(0, 1)
    bar = Image.new("RGB", (480, 144), (53, 51, 69))
    bar.putalpha(Image.fromarray((255 * opacity).astype("uint8")))
    digits = Image.open(ASSETS / "time-mask.png").resize((194, 58), Image.Resampling.LANCZOS)
    digits = digits.transform(
        bar.size, Image.Transform.AFFINE, (1, 0, -238, -0.022, 1, -35), Image.Resampling.BICUBIC
    )
    digits = digits.filter(ImageFilter.GaussianBlur(1.05))
    bar.paste((225, 176, 136, 255), (0, 0, *bar.size), digits)
    return [
        (594, 758, cup),
        (538, 631, bar.resize((30 * scale, 9 * scale), Image.Resampling.LANCZOS)),
    ]


def apply(im, scale=1, origin=(0, 0)):
    for x, y, layer in _layers(scale):
        im.paste(layer, ((x - origin[0]) * scale, (y - origin[1]) * scale), layer)
