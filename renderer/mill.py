"""Projected timber sails. The two axes come from the painted mill hub and tips."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

box = (1267, 253, 1489, 505)
S = 4
cx, cy = 1376, 374
y, x = np.mgrid[box[1] : box[3], box[0] : box[2]]


def mat(pts, blur=0.5):
    q = Image.new("L", (box[2] - box[0], box[3] - box[1]))
    ImageDraw.Draw(q).polygon([(a - box[0], b - box[1]) for a, b in pts], 255)
    return np.array(q.filter(ImageFilter.GaussianBlur(blur)), dtype="f") / 255


def coords(u, v):
    return np.clip(v - box[1], 0, box[3] - box[1] - 1), np.clip(u - box[0], 0, box[2] - box[0] - 1)


# Inpaint the four original sails using harmonic extension constrained to the open sky.
@lru_cache(None)
def prep():
    m = mat(
        [
            (1320, 446),
            (1360, 382),
            (1318, 359),
            (1330, 332),
            (1375, 354),
            (1419, 285),
            (1441, 297),
            (1399, 365),
            (1436, 390),
            (1436, 414),
            (1423, 411),
            (1421, 386),
            (1386, 365),
            (1373, 375),
            (1364, 392),
            (1371, 395),
            (1334, 457),
        ],
        0.45,
    )
    m = np.maximum(
        m,
        mat(
            [
                (1358, 403),
                (1374, 374),
                (1387, 363),
                (1426, 380),
                (1439, 390),
                (1436, 416),
                (1424, 413),
                (1423, 384),
                (1386, 365),
                (1373, 377),
                (1366, 393),
                (1373, 396),
                (1361, 412),
            ]
        ),
    )
    m = np.maximum(m, mat([(1378, 367), (1420, 288), (1437, 296), (1393, 367)], 1.1))
    m = np.maximum(
        m,
        mat(
            [
                (1370, 393),
                (1373, 394),
                (1361, 419),
                (1335, 457),
                (1320, 446),
                (1352, 393),
                (1368, 382),
            ],
            0.7,
        ),
    )
    m *= 1 - mat(
        [
            (1374, 376),
            (1386, 365),
            (1414, 374),
            (1423, 387),
            (1425, 412),
            (1434, 438),
            (1427, 459),
            (1352, 455),
            (1362, 442),
            (1368, 405),
            (1364, 401),
            (1368, 393),
            (1365, 390),
        ],
        0.6,
    )
    iy, ix = np.where(m > 0.25)
    w = 222
    idx = iy * w + ix
    # iterative sparse four-neighbour relaxation on a small tightly bounded patch
    return (
        idx,
        m.reshape(-1, 1)[idx],
    )


def apply(im, t):
    old = np.array(im.crop(box)).astype("f")
    a = old.copy()
    idx, alpha = prep()
    flat = a.reshape(-1, 3)
    v = flat[idx] * 1.0
    # underlying sky just to the left gives a good starting estimate of the gradient
    flat[idx] = flat[idx - 62 - 222 * 12]
    for _ in range(200):
        flat[idx] = (flat[idx - 1] + flat[idx + 1] + flat[idx - 222] + flat[idx + 222]) * 0.25
    flat[idx] = v + (flat[idx] - v) * np.minimum(1.0, alpha * 2)
    # Carry the surrounding paper grain through the restored patch.
    sky = old[:, 30:45].mean(axis=1)
    sky2 = old[:, 160:176].mean(axis=1)
    sky3 = old[:, 85:98].mean(axis=1)
    tone = (
        sky[:, None, :] + (sky2 - sky)[:, None, :] * np.clip((x - 1303) / 132, 0, 0.84)[:, :, None]
    )
    tone = np.where((y > 405)[:, :, None], sky[:, None, :] + np.asarray([-3, -2, 3]), tone)
    tone = np.where((y < 330)[:, :, None], 0.65 * sky3[:, None, :] + 0.35 * tone, tone)
    n = 2.2 * np.sin(0.18 * x + 0.35 * y) + 0.9 * np.cos(x + 2 * y) + 1.2 * np.sin(x * 11 + y * 5.4)
    blend = np.exp(-(((x - 1388) / 44) ** 2 + ((y - 381) / 37) ** 2)) * 0.65 + 0.26
    blend = np.maximum(blend, 0.55 * np.exp(-(((y - 415) / 32) ** 2)))
    blend = np.clip(blend, 0, 0.95)
    flat[idx] += (tone + n[..., None] - a).reshape(-1, 3)[idx] * blend.reshape(-1, 1)[idx]
    m = mat(
        [(1378, 376), (1395, 376), (1422, 391), (1424, 413), (1419, 413), (1403, 402), (1377, 385)],
        0.8,
    )
    shade = old[coords(1396 + (x % 12), 411 + y % 9)]
    a += (shade - a) * m[..., None] * 0.91
    dark = (31, 25, 47, 247)
    glint = (175, 107, 78, 180)
    black = (36, 27, 51, 220)
    w, h = im.crop(box).size
    frame = Image.new("RGBA", (S * w, S * h))
    pen = ImageDraw.Draw(frame)
    for k in range(4):
        theta = math.pi * (k / 2 - t / 15 - 0.05 * math.sin(math.pi * t / 7.5) ** 2)
        c, s = math.cos(theta), math.sin(theta)

        def xy(u, v, c=c, s=s):
            U = u * c - v * s
            V = u * s + v * c
            return (
                (cx - box[0] + (48 * U + 48 * V) / (1 + 0.079 * V - 0.036 * U)) * S,
                (cy - box[1] + (-76 * U + 26 * V) / (1 + 0.079 * V - 0.036 * U)) * S,
            )

        def ln(p, q, width, color=dark):
            pen.line((xy(*p), xy(*q)), color, width=max(1, int(width * S + 0.5)))

        pen.polygon(
            [
                xy(u, v)
                for u, v in [
                    (0, -0.045),
                    (0.77, -0.019),
                    (1, -0.013),
                    (1, 0.011),
                    (0.49, 0.027),
                    (0, 0.049),
                ]
            ],
            dark,
        )
        pen.polygon(
            [xy(u, v) for u, v in [(0.225, -0.12), (0.225, 0.151), (1, 0.151), (1, -0.12)]],
            (53, 34, 60, 54),
        )
        for v in [-0.12, -0.056, 0.078, 0.151]:
            ln((0.225, v), (1, v), 1.2 if abs(v) > 0.09 else 0.68, black)
        for u in np.linspace(0.225, 1, 16):
            ln((u, -0.12), (u, 0.151), 1.13 if u in [0.225, 1] else 0.74, black)
        ln((0, 0), (1.01, 0), 2.1, dark)
        ln((0.015, -0.017), (0.24, -0.018), 1.05, glint)
        ln((0.23, -0.131), (0.98, -0.131), 0.43, glint)
    u, v = (cx - box[0]) * S, (cy - box[1]) * S
    pen.ellipse((u - 5 * S, v - 4 * S, u + 5 * S, v + 4 * S), dark)
    pen.ellipse((u - 2.7 * S, v - 2.9 * S, u + 1 * S, v + 1 * S), (217, 126, 67, 255))
    frame = frame.resize((w, h), Image.Resampling.LANCZOS)
    out = Image.fromarray(np.uint8(a + 0.5))
    out.paste(frame, mask=frame.getchannel("A"))
    im.paste(out, box[:2])
