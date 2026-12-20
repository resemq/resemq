"""Store only the tiles that changed since the viewer last saw them."""

import struct
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

w, q = 1056, 86
h = round(w * 941 / 1672)
B = 8


def n3(n):
    return int(n).to_bytes(3, "little")


def chunk(typ, content):
    return typ + struct.pack("<I", len(content)) + content + b"\0" * (len(content) % 2)


def load(f):
    return np.asarray(Image.open(f).resize((w, h), Image.Resampling.LANCZOS))


def encode(crop, mask, x, y, num):
    dst = BytesIO()
    im = Image.fromarray(crop)
    if mask is not None and not np.all(mask):
        im.putalpha(Image.fromarray(mask.astype("uint8") * 255))
    im.save(dst, format="WEBP", quality=q + 4 if num == 0 else q, method=4, exact=False)
    data = dst.getvalue()[12:]
    if data.startswith(b"VP8X"):
        data = data[18:]
    tick = lambda j: round(j * 1000 / 24)
    frame = (
        n3(x // 2)
        + n3(y // 2)
        + n3(im.width - 1)
        + n3(im.height - 1)
        + n3(tick(num + 1) - tick(num))
        + bytes([0 if num else 2])
        + data
    )
    return chunk(b"ANMF", pin(frame) if num else frame)


def read_uint(n):
    return int.from_bytes(n, "little")


def split(data):
    while data:
        n = read_uint(data[4:8])
        yield data[:4], data[8 : 8 + n]
        data = data[8 + n + (n % 2) :]


# These are static print. Retain the already drawn colour when adjacent updates
# hit the same compression tile. Do not mask the steam, pencil, or reflections.
boxes = [(375, 478, 397, 491), (335, 502, 407, 519), (339, 399, 359, 405)]


def pin(b):
    h = b[:16]
    x, y, w, k = [read_uint(h[j : j + 3]) for j in (0, 3, 6, 9)]
    x *= 2
    y *= 2
    w += 1
    k += 1
    rects = [
        (x0 - x, y0 - y, x1 - 1 - x, y1 - 1 - y)
        for x0, y0, x1, y1 in boxes
        if x0 < x + w and y0 < y + k and x < x1 and y < y1
    ]
    if not rects:
        return b
    assert h[15] == 0
    payload = b[16:]
    headers = dict(split(payload))
    assert b"VP8 " in headers
    if b"ALPH" in headers:
        dims = (w - 1).to_bytes(3, "little") + (k - 1).to_bytes(3, "little")
        raw = chunk(b"RIFF", b"WEBP" + chunk(b"VP8X", bytes([16, 0, 0, 0]) + dims) + payload)
        a = Image.open(BytesIO(raw)).getchannel("A")
    else:
        a = Image.new("L", (w, k), 255)
    d = ImageDraw.Draw(a)
    for r in rects:
        d.rectangle(r, fill=0)
    out = BytesIO()
    sub = Image.new("RGBA", (w, k))
    sub.putalpha(a)
    sub.save(out, format="WEBP", method=1, quality=10)
    alpha = dict(split(out.getvalue()[12:]))[b"ALPH"]
    return h + chunk(b"ALPH", alpha) + chunk(b"VP8 ", headers[b"VP8 "])


packets = []
with ThreadPoolExecutor(max_workers=7) as group:
    for i, arr in enumerate(
        group.map(load, [Path("build/frames") / f"{i:03}.png" for i in range(180)])
    ):
        if i == 0:
            canvas = arr.copy()
            packets.append(group.submit(encode, arr, None, 0, 0, i))
            continue
        # Compare against what was actually sent. Long soft changes in the sky accumulate.
        d = np.abs(arr.astype("i2") - canvas)
        err = np.maximum(np.maximum(d[:, :, 0], d[:, :, 1]), d[:, :, 2])
        e = np.pad(err, ((0, -h % B), (0, -w % B))).reshape((h + B - 1) // B, B, -1, B)
        cells = (e.max(axis=(1, 3)) >= 5) | (e.sum(axis=(1, 3)) >= B * B * 1.9)
        # Tiny changes in the steam should not make the surrounding lettering shimmer.
        cells = np.asarray(
            Image.fromarray(np.uint8(cells)).filter(ImageFilter.MaxFilter(3))
        ).astype(bool)
        # Refresh the whole span of the sky during the wash.
        if 25 <= i <= 143:
            change = np.where(cells[: int(h * 0.50 / B)].sum(1) > w * 0.08 / B)[0]
            if len(change):
                for row in change:
                    active = np.flatnonzero(cells[row])
                    cells[row, active[0] : active[-1] + 1] = True
        if i == 144:
            cells[: int(0.51 * h / B) + 1] = True
        iy, ix = np.where(cells)
        x = ix.min() * B
        y = iy.min() * B
        rect = np.s_[y : (iy.max() + 1) * B, x : (ix.max() + 1) * B]
        visible = cells.repeat(B, axis=0).repeat(B, axis=1)[:h, :w][rect]
        np.copyto(canvas[rect], arr[rect], where=visible[:, :, None])
        packets.append(group.submit(encode, arr[rect].copy(), visible.copy(), x, y, i))
body = (
    b"WEBP"
    + chunk(b"VP8X", bytes([18, 0, 0, 0]) + n3(w - 1) + n3(h - 1))
    + chunk(b"ANIM", bytes(6))
    + b"".join(p.result() for p in packets)
)
Path("build/One-More-Window.webp").write_bytes(chunk(b"RIFF", body))
