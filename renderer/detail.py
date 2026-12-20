from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw

import desk
import inscriptions
import notebook


def multi(rect, k):
    return tuple(q * k for q in rect)


def local(b, x, y):
    return (b[0] - x, b[1] - y, b[2] - x, b[3] - y)


@lru_cache(None)
def nib(n, scale):
    p = desk.ease(n / 24, 1.15, 1.62)
    if p <= 0:
        return None
    d = 18
    start = desk.bez(desk.stroke[::-1], p)
    a = Image.new("L", (36 * d, 23 * d))
    draw = ImageDraw.Draw(a)
    for k in range(64):
        v = p * (k + 0.5) / 64
        w = 0.23 + 0.37 * np.sin(np.pi * 0.81 * v) ** 0.65
        q = start[k : k + 2] + np.array([0.15, 0.24]) - [490, 815]
        draw.line([tuple(r * d) for r in q], width=max(1, int(d * w)), fill=int(130 + 60 * v))
    return a.resize((36 * scale, 23 * scale), Image.Resampling.LANCZOS)


def update(im, i, masks, scale=1, origin=(0, 0)):
    x, y = origin
    r = multi(local(notebook.inkbox, x, y), scale)
    visible, shadow = (a.crop(local(notebook.inkbox, *desk.D[:2])) for a in masks)
    overlay = notebook.layer(scale)
    size = overlay.size
    target = im.crop(r)
    printed = overlay.getchannel("A")
    trace = nib(min(i, 39), scale)
    if trace is not None:
        off = multi((490 - notebook.inkbox[0], 815 - notebook.inkbox[1]), scale)
        printed.paste(
            255,
            off + multi((36 + 490 - notebook.inkbox[0], 23 + 815 - notebook.inkbox[1]), scale),
            trace,
        )
    alpha = ImageChops.multiply(printed, visible.resize(size, Image.Resampling.BICUBIC))
    shadow = shadow.resize(size, Image.Resampling.BICUBIC)
    ink = overlay.convert("RGB")
    ink.paste((50, 26, 50), (0, 0, *size), shadow)
    target.paste(ink, (0, 0), alpha)
    im.paste(target, r)
    inscriptions.apply(im, scale, origin)
    return im
