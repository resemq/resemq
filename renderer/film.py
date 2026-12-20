import ctypes as ct
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from PIL import Image

import air
import desk
import detail
import mill

root = Path(__file__).resolve().parent
os.chdir(root)
hero = Image.open("layers/painting.png").convert("RGB")
maps = np.load("build/stage.npy", mmap_mode="r")
ink = ct.CDLL("./build/paint.so")
ink.brushes()
ink.expose.argtypes = (ct.c_float, ct.c_void_p, ct.c_void_p)
lights = json.loads(Path("layers/lights.json").read_text())
rng = np.random.default_rng(433)
bounds = []
for j, (x, y) in enumerate(lights):
    dx0, dy0 = max(0, x - 23), max(0, y - 23)
    dy, dx = np.mgrid[dy0 : min(y + 24, 941), dx0 : min(x + 24, 1672)].astype("f")
    d = (dx - x) ** 2 + (dy - y) ** 2
    radius = rng.uniform(0.85, 1.58) if j >= 9 else 1.97
    strength = rng.uniform(0.55, 1.0)
    core = np.exp(-d / (radius * radius * 1.72))
    halo = np.exp(-d / (radius * radius * 26))
    glow = np.exp(-d / (radius * radius * 95))
    bounds.append((x, y, dx0, dy0, core, halo, glow, strength))


def s(u):
    v = max(0.0, min(1.0, u))
    return v * v * (3 - 2 * v)


def lamps(a, t):
    for j, (x, y, dx, dy, core, halo, bloom, amp) in enumerate(bounds):
        dt = t - float(maps[y, x, 7])
        scale = 1 - s((dt - 0.02) / 0.52)
        intensity = (
            amp
            * (1.0 + 0.109 * np.sin(j * 51 + t * 2.35) + 0.051 * np.sin(j * 15 + t * 3.1))
            * (0.21 + 0.79 * scale)
        )
        twinkle = np.exp(-(((dt + 0.05) / 0.157) ** 2)) * 0.75
        tile = a[dy : dy + core.shape[0], dx : dx + core.shape[1]]
        body = tile.astype("f")
        for k, (white, ambient) in enumerate(zip((255, 235, 173), (116, 55, 18))):
            hot = body[:, :, k] + (bloom * 0.24 + halo * 0.68) * (intensity + twinkle) * ambient
            body[:, :, k] = np.maximum(
                hot, hot + (white - hot) * np.minimum(1.0, core * (intensity * 1.75 + twinkle))
            )
        tile[:] = np.uint8(np.clip(body + 0.5, 0, 255))


def monitor(im, t):
    # The fitted trajectory passes through the star plot in the direction of his pencil.
    opacity = s((t - 0.85) / 0.32) * (1 - s((t - 2.23) / 0.77))
    if opacity < 0.001:
        return
    q = s((t - 1.08) / 1.21)
    arr = np.array(im.crop((388, 631, 566, 741))).astype(float)
    v, u = np.mgrid[631:741, 388:566]
    z = (u - 413 + (v - 633) * 0.242) / 152
    fit = np.array(lights, float)
    a, b = ((fit - fit.min(0)) / np.ptp(fit, axis=0)).T
    curve = np.polyval(np.polyfit(a, b, 3), (z - 0.1) / 0.8)
    d = v - 633 - 5 * z - 95 * (0.29 + 0.39 * curve)
    span = np.clip((0.951 - z) * 56, 0, 1) * np.clip((z - 0.944 + 0.901 * q) * 43, 0, 1)
    mark = span * np.exp(-d * d / 1.26)
    dot = np.exp(-((z - 0.946 + 0.901 * q) ** 2 * 151**2 + d * d) / 21)
    arr += (
        dot[..., None] * np.array([115.0, 78.0, 50.0])
        + mark[..., None] * np.array([94.0, 63.0, 45.0])
    ) * opacity
    im.paste(Image.fromarray(np.uint8(arr.clip(0, 255))), (388, 631))


def frame(i, scale=1):
    t = i / 24
    im = hero.copy()
    masks = desk.apply(im, t)
    monitor(im, t)
    air.apply(im, t)
    a = np.asarray(im).copy()
    ink.expose(t, maps.ctypes.data, a.ctypes.data)
    lamps(a, t)
    out = Image.fromarray(a)
    mill.apply(out, t)
    if scale != 1:
        out = out.resize((out.width * scale, out.height * scale), Image.Resampling.LANCZOS)
    return detail.update(out, i, masks, scale)


def render(i):
    image = frame(i)
    image.save(f"build/frames/{i:03}.png", compress_level=1)
    if i == 168:
        image.save("build/One-More-Window.png")
        frame(i, 4).save("build/Leiden.jpg", quality=96, subsampling=0, optimize=True)


if __name__ == "__main__":
    Path("build/frames").mkdir(exist_ok=True)
    # Share the loaded brush field between CPU workers.
    with mp.get_context("fork").Pool(min(7, os.cpu_count() or 1)) as workers:
        workers.map(render, range(180))
