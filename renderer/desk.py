"""Painted desk insert in the original 1672 by 941 camera space."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
S = 5


def mask(box, pts, blur=0.35):
    x, y, r, b = box
    a = Image.new("L", ((r - x) * S, (b - y) * S))
    ImageDraw.Draw(a).polygon([(round(S * (u - x)), round(S * (v - y))) for u, v in pts], 255)
    return a.resize((r - x, b - y), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(blur))


def rgb(a):
    return Image.fromarray(np.uint8(np.clip(a, 0, 255)))


def canvas(box):
    x, y, r, b = box
    a = Image.new("RGB", ((r - x) * S, (b - y) * S))
    d = ImageDraw.Draw(a, "RGBA")

    def line(p, c, w=0.65):
        d.line(
            [(round((i - x) * S), round((j - y) * S)) for i, j in p],
            c,
            width=max(1, round(w * S)),
            joint="curve",
        )

    def dot(i, j, r, c):
        i, j = (i - x) * S, (j - y) * S
        d.ellipse((i - S * r, j - S * r, i + S * r, j + S * r), fill=c)

    return a, line, dot


def bez(p, t=1):
    u = np.linspace(0, t, 65)[:, None]
    return (
        (1 - u) ** 3 * p[0] + 3 * u * (1 - u) ** 2 * p[1] + 3 * u * u * (1 - u) * p[2] + u**3 * p[3]
    )


def ground(a, c):
    a.paste(rgb(c).resize(a.size, Image.Resampling.BICUBIC))


def finish(a):
    return a.resize((a.width // S, a.height // S), Image.Resampling.LANCZOS)


D = (350, 748, 660, 890)
M = (385, 628, 570, 746)


@lru_cache(None)
def screen():
    a, line, dot = canvas(M)
    y, x = np.mgrid[628:746, 385:570]
    rng = np.random.default_rng(42)
    edge = np.exp(-(((x + 0.234 * (y - 630) - 411) / 23) ** 2))
    c = (
        np.array([35, 35, 53])
        + edge[..., None] * [30, 14, 4]
        + ((y - 680) / 80)[..., None] * [7, 4, 10]
    )
    ground(a, c + rng.normal(0, 2.4, x.shape)[..., None])
    pts = np.array(json.loads((ROOT / "layers/lights.json").read_text()))
    u, v = ((pts - pts.min(0)) / np.ptp(pts, axis=0)).T

    def proj(i, j):
        return 413 + 151 * i - 23 * j, 633 + 5 * i + 95 * j

    def draw(q, color, w):
        line([proj(*p) for p in q], color, w)

    blue = (136, 179, 201, 125)
    for k in range(3):
        q = np.linspace(0.035, 0.966, 120)
        h = np.polyval(np.polyfit(u, v, 3), (q - 0.10) / 0.80)
        draw(
            zip(q, 0.29 + 0.39 * h + (k - 1) * (0.055 + 0.09 * np.cos(5 * q))),
            blue if k == 1 else (128, 164, 203, 76),
            0.75 if k == 1 else 0.5,
        )
    for i, j in zip(u, v):
        X, Y = proj(0.10 + 0.8 * i, 0.29 + 0.39 * j)
        for rad, op in [(4, 10), (2.3, 25), (1.6, 55), (1, 235)]:
            dot(X, Y, rad, (255, 197, 122, op))
    return finish(a), mask(M, [(412, 633), (565, 638), (543, 740), (394, 733), (390.5, 725)])


@lru_cache(None)
def plate():
    return tuple(
        Image.open(ROOT / "layers" / name).copy() for name in ("desk.png", "page.png", "hand.png")
    )


def ease(t, a, b):
    f = np.clip((t - a) / (b - a), 0, 1)
    return f * f * (3 - 2 * f)


stroke = [(494.7, 833), (502, 827), (513, 821), (520, 821)]


def apply(im, t):

    monitor, matte = screen()
    im.paste(monitor, M[:2], matte)
    base, page, obj = plate()
    desk = base.copy()
    p = ease(t, 1.15, 1.62)
    lift = ease(t, 0.59, 0.97)
    touch = ease(t, 0.95, 1.15)
    release = ease(t, 1.60, 1.87)
    rest = ease(t, 1.78, 2.38)
    path = bez(stroke[::-1], p)
    dx, dy = (
        path[-1]
        - [494.7, 830]
        + [
            -15 + 16 * lift - touch - 2 * release + 6 * rest,
            4 - 9 * lift + 5 * touch - 5 * release + 2 * rest,
        ]
    )
    # Rotate the grip about the nib. Let the sleeve absorb the arm's slide.
    y, x = np.mgrid[748:890, 350:660]
    theta = np.deg2rad(6 * lift + touch - 10 * p - 2 * release + 6 * rest)
    xx = x - dx - 494.7
    yy = y - dy - 830
    u = xx * np.cos(theta) + yy * np.sin(theta) + 494.7
    v = -xx * np.sin(theta) + yy * np.cos(theta) + 830
    f = ease(x + np.maximum(814 - y, 0) * 0.95, 391, 455 + dx)
    u = x + (u - x) * f
    v = y + (v - y) * f
    u = np.clip(u - 350, 0, 308.99)
    v = np.clip(v - 748, 0, 140.99)
    i, j = u.astype(int), v.astype(int)
    a = np.asarray(obj.convert("RGBa"), dtype=float)
    du, dv = (u - i)[..., None], (v - j)[..., None]
    layer = (1 - dv) * ((1 - du) * a[j, i] + du * a[j, i + 1]) + dv * (
        (1 - du) * a[j + 1, i] + du * a[j + 1, i + 1]
    )
    shadow = Image.fromarray(np.uint8(layer[:, :, 3])).filter(ImageFilter.GaussianBlur(1.25))
    sh = Image.new("L", desk.size)
    sh.paste(shadow, (7, 7))
    alpha = np.minimum(np.asarray(sh), np.asarray(page))
    desk.paste((61, 34, 63), (0, 0, *desk.size), Image.fromarray(np.uint8(alpha * 0.59)))
    desk = rgb(layer[:, :, :3] + (1 - layer[:, :, 3:] / 255) * np.asarray(desk))
    region = np.maximum.reduce(
        [
            np.asarray(page),
            np.asarray(obj.getchannel("A")),
            np.uint8(layer[:, :, 3]),
            np.asarray(mask(D, [(452, 773), (460, 773), (467, 783), (452, 782)])),
        ]
    )
    im.paste(desk, D[:2], Image.fromarray(np.minimum(region.astype(int) * 4, 255).astype("uint8")))
    return Image.fromarray(np.uint8(255 - layer[:, :, 3])), Image.fromarray(np.uint8(alpha * 0.59))
