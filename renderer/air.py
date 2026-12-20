"""Small motions in the evening study, in original painting coordinates."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter


def _fade(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=1)
def _sky(data):
    src = Image.frombytes("RGB", (100, 100), data)
    base = np.asarray(src, dtype="f")
    y, x = np.mgrid[655:755, 570:670]
    # Borrow the grain and broken colour of the neighbouring hillside.
    grain = base - np.asarray(src.filter(ImageFilter.GaussianBlur(5)))
    texture = 0.68 * grain[7 + (y - 657) % 41, 12 + (x - 580) % 33]
    texture += 0.52 * grain[8 + (x - 570) % 39, 13 + (y - 655) % 30]
    rows = [665, 675, 685, 695, 700, 705, 710, 715, 720, 725, 730, 735, 740, 744]
    left = np.interp(
        y, rows, [630, 622, 620, 627, 622, 611, 601, 596, 595, 596, 602, 605, 602, 600]
    )
    right = np.interp(
        y, rows, [663, 663, 651, 655, 654, 650, 647, 637, 624, 624, 626, 625, 622, 618]
    )
    mask = _fade((x - left + 2) / 3) * _fade((right - x + 2) / 3) * _fade((y - 664) / 9) * (y < 745)
    # Continue the distant silhouette behind the old plume.
    horizon = np.interp(
        x,
        [596, 602, 608, 610, 615, 619, 621, 624, 628],
        [726, 728, 728, 726, 730, 728, 730, 730, 728],
    )
    hill = _fade((y - horizon + 1.3) / 2.6)
    sky = np.array([139, 100, 141]) + np.clip((y - 675) / 52, 0, 1)[..., None] * [24, 7, 0]
    paint = sky + hill[..., None] * [-64, -34, -22] + texture
    paint += _fade((y - 731) / 14)[..., None] * [29, 16, 6]
    return (base + (paint - base) * mask[..., None]).astype("f")


def _steam(im, t):
    box = (570, 655, 670, 755)
    bg = _sky(im.crop(box).tobytes())
    y, x = np.mgrid[655:755, 570:670].astype("f")
    h = 745 - y
    u = np.maximum(h, 0)
    # The bends rise through the plume while the foot stays fixed at the rim.
    a = u * 0.139 - t * 1.93
    b = u * 0.084 - t * 1.21
    bend = _fade(u / 19)
    path = (
        607
        + 0.006 * u * u
        + bend * (7 * np.sin(a) + 5 * np.sin(b) + 1.2 * np.sin(1.86 * a + 0.6))
        + 2.4 * np.sin(0.24 * u) * np.exp(-u / 17)
    )
    alpha = np.zeros_like(x)
    for k, offset in enumerate((-5.1, -0.8, 1.8, 7.4)):
        phase = k * 1.53
        center = path + offset + bend * (3.8 * np.sin(a + phase) + 2.5 * np.sin(b + phase))
        width = (1.1, 3.8, 1.55, 1.02)[k] * (1 + 0.27 * np.sin(a + phase) + u * 0.006)
        strength = (0.65, 0.51, 0.51, 0.72)[k] * (0.76 + 0.24 * np.cos(b + phase))
        strength *= 1 - _fade((u - 15 - k * 4) / (60 - k * 2))
        d = (x - center) / width
        alpha += (
            (1 - alpha) * strength * (0.78 * np.exp(-0.5 * d * d) + 0.22 * np.exp(-0.095 * d * d))
        )
    alpha *= _fade(h / 3)
    paint = bg + alpha[..., None] * ([255, 174, 125] - bg)
    im.paste(Image.fromarray((paint + 0.5).astype("uint8")), box)


@lru_cache(maxsize=1)
def _water(data):
    src = Image.frombytes("RGB", (480, 158), data)
    base = np.asarray(src, dtype="f")
    y, x = np.mgrid[675:833, 900:1380].astype("f")
    top = np.interp(
        x,
        [900, 980, 1008, 1011, 1080, 1086, 1100, 1140, 1200, 1260, 1320, 1380],
        [771, 762, 759, 742, 751, 761, 760, 756, 743, 724, 701, 680],
    )
    bottom = np.interp(
        x,
        [
            900,
            939,
            960,
            963,
            990,
            994,
            1003,
            1016,
            1045,
            1080,
            1120,
            1170,
            1220,
            1260,
            1300,
            1340,
            1380,
        ],
        [772, 823, 823, 800, 800, 815, 815, 830, 831, 830, 819, 806, 789, 773, 754, 733, 708],
    )
    mask = _fade((y - top) / 5) * _fade((bottom - y) / 6) * _fade((1380 - x) / 15)
    # Separate warm paint from the violet water so only reflected light travels.
    warm = _fade((base[:, :, 0] - base[:, :, 2] + 25) / 135).astype("f")
    light = warm[..., None] * (base - [65, 52, 84])
    return base, light.astype("f"), mask.astype("f"), x - 900, y - 675


def apply(im, t):
    _steam(im, t)
    box = (900, 675, 1380, 833)
    base, light, mask, x, y = _water(im.crop(box).tobytes())
    a = y * 0.97 + 0.092 * x + 1.6 * np.sin(x * 0.038 + y * 0.08) - 2.36 * t
    b = y * 0.58 - 0.067 * x + 1.8 * np.cos(x * 0.054) - 1.63 * t
    c = y * 1.83 + 0.053 * x + 2.8 * t
    dx = (1.08 * np.sin(a) + 1.02 * np.cos(b) + 0.29 * np.sin(c)) * (0.62 + y * 0.004)
    p = np.clip(x + dx, 0, 478.99)
    i = p.astype("i")
    j = y.astype("i")
    shifted = light[j, i] + (light[j, i + 1] - light[j, i]) * (p - i)[..., None]
    gain = 0.98 + 0.13 * np.cos(a) + 0.10 * np.sin(b) + 0.067 * np.sin(c)
    result = base + mask[..., None] * ((0.76 * shifted + 0.24 * light) * gain[..., None] - light)
    im.paste(Image.fromarray(np.clip(result + 0.5, 0, 255).astype("uint8")), box)
