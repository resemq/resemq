from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

here = Path(__file__).parent
inkbox = 432, 792, 650, 880


def homography(a, b):
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.extend(([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]))
    return np.append(np.linalg.solve(rows, np.ravel(b)), 1).reshape(3, 3)


points = [(515, 790), (1009, 839), (812, 1160), (389, 1105)]
quad = [(541, 801.7), (638.5, 809.4), (584, 869), (495, 858.6)]
m = homography(points, quad)


def f(x, y):
    p = m @ [x, y, 1]
    return np.round(p[:2] / p[2], 2)


@lru_cache(None)
def plate():
    return (Image.open(here / "layers/writing.png"), Image.open(here / "layers/diagram.png"))


@lru_cache(None)
def layer(scale):
    # Oversample the homography so the narrowest ink strokes survive on the native canvas.
    d = max(6, scale)
    a, b = plate()
    X, Y, W, H = inkbox
    proj = np.linalg.inv(m) @ np.array([[1 / d, 0, X], [0, 1 / d, Y], [0, 0, 1]])
    plateimg = a.transform(
        ((W - X) * d, (H - Y) * d),
        Image.Transform.PERSPECTIVE,
        (proj / proj[2, 2]).ravel()[:8],
        Image.Resampling.BICUBIC,
    )
    dx, dy = np.array([520.15, 821.24]) - f(451, 915)
    lean = np.array([[1 - dx / 153, 0, dx * 674 / 153], [-dy / 153, 1, dy * 674 / 153], [0, 0, 1]])
    proj = np.linalg.inv(lean @ m) @ np.array([[1 / d, 0, X], [0, 1 / d, Y], [0, 0, 1]])
    panel = b.transform(
        plateimg.size,
        Image.Transform.PERSPECTIVE,
        (proj / proj[2, 2]).ravel()[:8],
        Image.Resampling.BICUBIC,
    )

    def settle(ink, gain):
        a = ink.getchannel("A")
        # Compensate for subpixel pencil strokes in the video and profile versions.
        if gain:
            a = Image.blend(a, a.filter(ImageFilter.MaxFilter(3)), gain)
        ink.putalpha(a.filter(ImageFilter.GaussianBlur(0.49)))

    settle(plateimg, 0.21 if scale <= 2 else 0.069)
    settle(panel, 0.052 if scale <= 2 else 0)
    plateimg = Image.alpha_composite(panel, plateimg)
    if d != scale:
        plateimg = plateimg.resize(((W - X) * scale, (H - Y) * scale), Image.Resampling.LANCZOS)
    return plateimg
