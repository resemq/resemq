import numpy as np
from PIL import Image, ImageDraw, ImageFilter

src = Image.open("layers/painting.png").convert("RGB")
H, W = src.height, src.width
y, x = np.mgrid[:H, :W].astype("f")
F = np.asarray(src, dtype="f")


def sat(u):
    return np.clip(u, 0, 1)


def s(u):
    v = sat(u)
    return v * v * (3 - 2 * v)


def mix(a, b, f):
    return a + (b - a) * f[..., None]


def pic(v):
    return Image.fromarray(np.uint8(np.clip(v + 0.5, 0, 255)))


def mask(points, blur=0):
    im = Image.new("L", (W, H))
    ImageDraw.Draw(im).polygon(points, 255)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, dtype="f") / 255


def field(t):
    return np.interp(x, *zip(*t)).astype("f")


def noise(w, h):
    return np.asarray(
        Image.fromarray(rng.normal(0, 1, (h, w)).astype("f")).resize(
            (W, H), Image.Resampling.BICUBIC
        )
    )


def blur(v, k):
    return np.array(pic(v).filter(ImageFilter.GaussianBlur(k)), dtype="f")


rng = np.random.default_rng(5353)
# The evening plate supplies only empty upper sky. The join follows the original horizon.
sky0 = Image.open("layers/sky.png").convert("RGB")
E = np.asarray(sky0, dtype="f")
low = blur(E, 19)
E = mix(E, low, s((E[..., 0] - low[..., 0] - 4) / 10))
sy = np.minimum(495, (y * 0.87 + 4)).astype(int)
sx = np.int32(602 + x * 0.34 + np.sin(0.02 * y) * 8) - 520
even = E[sy, sx]
cloud = 5 * noise(63, 80) + 2.5 * noise(225, 248) + noise(685, 620)
even += cloud[..., None] * 0.42
# A separate dusk wash behind the buildings allows the pigment to grow to its architectural edges.
cols = np.array(
    [
        [100, 78, 129],
        [142, 101, 145],
        [183, 122, 149],
        [210, 140, 151],
        [241, 154, 143],
        [255, 182, 114],
    ]
)
dusk = np.stack([np.interp(y, [0, 100, 200, 300, 400, 540], v) for v in cols.T], axis=-1).astype(
    "f"
)
dusk += cloud[..., None]
r, g, b = F.transpose(2, 0, 1)
rafter = mask(
    [
        (0, 0),
        (450, 0),
        (390, 20),
        (282, 67),
        (197, 110),
        (160, 149),
        (160, 195),
        (115, 245),
        (65, 285),
        (0, 392),
    ],
    0.55,
)
rafter *= np.maximum(
    s((111 - r) / 26),
    mask([(0, 0), (451, 0), (371, 33), (278, 68), (183, 112), (99, 209), (54, 280), (0, 377)], 0.6),
)
moon = mask([(238, 176), (284, 176), (284, 225), (237, 226)]) * s((r - 163) / 76)
cut = field(
    [
        (0, 510),
        (590, 490),
        (1050, 429),
        (1217, 411),
        (1370, 442),
        (1420, 410),
        (1520, 329),
        (1672, 330),
    ]
)
haze = s((cut - y) / 151)
haze = np.maximum(
    haze,
    s(
        (
            y * -1
            + field([(0, 298), (1050, 320), (1220, 345), (1340, 375), (1460, 384), (1672, 435)])
        )
        / 53
    ),
)
mill = mask(
    [
        (1322, 348),
        (1332, 335),
        (1373, 357),
        (1420, 286),
        (1439, 298),
        (1396, 361),
        (1438, 384),
        (1432, 442),
        (1320, 457),
        (1350, 387),
        (1320, 361),
    ],
    1,
)
mill *= np.maximum(
    s((135 - r) / 38), mask([(1348, 462), (1375, 370), (1400, 365), (1425, 392), (1425, 443)], 1.2)
)
lock = np.maximum.reduce([rafter, mill, moon])
haze *= 1 - lock
night = mix(F, even, haze)
# Soft aerial perspective beneath the rising quay. Keep the standing roofs clear of the stroke.
quay = s((x - 1450 + cloud * 0.95) / 145) * s((y - 279) / 100) * s((770 - y) / 118)
bank = s((x - 1050) / 500) * s(
    (y - field([(1100, 847), (1280, 779), (1390, 709), (1510, 604), (1620, 479), (1672, 340)])) / 43
)
edge = field(
    [
        (1060, 880),
        (1150, 877),
        (1190, 847),
        (1276, 840),
        (1314, 793),
        (1397, 808),
        (1440, 774),
        (1490, 745),
        (1545, 740),
        (1556, 691),
        (1605, 688),
        (1620, 744),
        (1672, 745),
    ]
)
bank *= s((edge - y) / 33)
lowfog = np.maximum(quay, bank)
horizon = field([(1200, 592), (1460, 492), (1672, 510)])
mist = mix(
    np.array([177, 121, 147], "f"), np.array([98, 79, 123], "f"), s((y - horizon + 90) / 220)
)
mist += cloud[..., None] * 0.98
mist = mix(even, mist, s((y - 296) / 170))
mist = mix(
    mist,
    E[
        np.int32(np.clip(555 + (y - 410) * 0.87, 485, 835)),
        np.clip(np.int32(575 + (x - 1350) * 0.79) - 520, 0, E.shape[1] - 1),
    ],
    s((y - 401) / 150) * s((x - 1450) / 115) * 0.65,
)

night = mix(night, mist, lowfog * 0.97)
# Warm sky only where the curve is to be painted. The roof and mill are in front.
curl = s((380 - y) / 52) * s((x - 217) / 85)
curl = np.maximum(curl, s((x - 1405) / 80) * s((500 - y) / 110))
curl *= 1 - lock
day = mix(F, dusk, curl)
day = mix(day, mist, lowfog * 0.97)
# Keep identity at the open inside of the loop. Also the dark sky to the left of the tip.
crop = np.maximum(
    s((x - 450) / 45)
    * s(
        (
            field(
                [
                    (460, 245),
                    (521, 280),
                    (740, 260),
                    (1000, 263),
                    (1130, 270),
                    (1220, 266),
                    (1335, 368),
                    (1480, 394),
                    (1672, 440),
                ]
            )
            - y
        )
        / 26
    ),
    s((x - 268) / 25)
    * s((field([(268, 170), (348, 207), (450, 294), (601, 294), (700, 80)]) - y) / 32),
)
matte = np.maximum(crop, np.maximum(s((x - 1310) / 115) * s((456 - y) / 65), lowfog))
matte *= 1 - lock
# Let original paper grain show through all the way to the edges of the woodwork.
day = mix(F, day, matte)
# Carry the sunset behind the crane before the structure draws itself.
# Its light is broader than any one girder and has no hard edges.
glow = np.exp(-(((x - 607) / 229) ** 2) - ((y - 195 + 0.24 * (x - 607)) / 82) ** 2)
light = glow[..., None] * np.array([41.0, 22.0, 3.0], dtype="f")
day += light * matte[..., None]
# Directional registration fields. A separate stroke carries each bank of the curling canal.
nk = cloud / 7
tim = np.full((H, W), 6.2, "f")
hx = x + 0.9 * nk
# Start amongst the reflections, climb the right bank, then turn overhead.
ang = np.arctan2((x - 1250) / 440, (y - 345) / 470)
ang = np.where(ang < -0.85, ang + np.pi * 2, ang)
river = np.interp(
    ang,
    [-1.0, -0.38, 0, 0.67, 1.3, 1.7, 2.4, 2.95, 3.7, 4.6],
    [1.27, 1.59, 1.8, 2.28, 2.63, 2.92, 3.32, 3.84, 4.3, 4.71],
).astype("f")
river += 0.042 * nk
# A row of individual houses grows out from the pavement towards the inverted roofline.
pave = field(
    [
        (504, 251),
        (787, 170),
        (972, 119),
        (1120, 119),
        (1225, 131),
        (1350, 195),
        (1440, 226),
        (1530, 296),
    ]
)
offset = y - pave
starts = field(
    [
        (300, 4.21),
        (550, 4.22),
        (850, 4.08),
        (980, 3.88),
        (1200, 3.59),
        (1380, 3.28),
        (1500, 3.14),
        (1672, 2.84),
    ]
)
plots = [
    520,
    605,
    667,
    694,
    732,
    777,
    816,
    865,
    901,
    958,
    980,
    1044,
    1064,
    1128,
    1172,
    1207,
    1248,
    1285,
    1321,
    1355,
    1386,
    1416,
    1449,
    1476,
    1512,
    1560,
    1587,
    1634,
    1673,
]
lotx = hx + np.maximum(0, (x - 1210) * 0.00085) * (y - 174)
idx = np.clip(np.searchsorted(plots, lotx) - 1, 0, len(plots) - 2)
lag = rng.uniform(-0.135, 0.19, len(plots))[idx].astype("f")
house = starts + 0.6 + offset * 0.0062 + lag + 0.020 * nk
house += 0.055 * np.sin(x * 0.49) * s((y - pave) / 12)
# The skeleton draws bay by bay, the jib unfolds last.
truss = 4.64 + (960 - x) * 0.00213 + abs(offset) * 0.002 + 0.035 * nk
house = truss + (house - truss) * s((x - 901) / 67)
jib = mask([(584, 139), (744, 78), (744, 133), (727, 151), (719, 175), (693, 160), (591, 205)], 7)
house = (
    house + (5.24 + (176 - y) * 0.003 + np.maximum(708 - x, 0) * 0.003 + 0.015 * nk - house) * jib
)
roof = s((offset + 15) / 21) * s((x - 477) / 40) * s((1535 - x) / 94) * s((356 - y) / 40)
start2 = 3.44 + (0.0021 * (1390 - x)) + 0.004 * (109 - y) + 0.025 * nk
base = (
    river
    + 0.2
    + (start2 - river - 0.2) * s((x - 920) / 145) * s((1570 - x) / 130) * s((250 - y) / 113)
)
base = base + (4.05 + (970 - x) * 0.00115 + 0.045 * nk - base) * s((1067 - x) / 148) * s(
    (389 - y) / 96
)
tim = base * (1 - roof) + house * roof
tip = mask(
    [(302, 0), (1050, 0), (856, 51), (711, 82), (560, 141), (485, 232), (520, 265), (253, 255)], 3
)
tt = 4.25 + np.clip((960 - x) / 600, 0, 1) * 0.42 + np.maximum(y - 80, 0) * 0.00175 + 0.022 * nk
tim = tim * (1 - tip) + tt * tip
tim += (
    s((x - 486) / 42)
    * s((1003 - x) / 132)
    * s((y - 53) / 48)
    * (np.maximum(tim, 4.49 + (951 - x) * 0.00194 + 0.032 * nk) - tim)
)
tim += (5.28 + (181 - y) * 0.003 + np.maximum(708 - x, 0) * 0.003 + 0.015 * nk - tim) * jib

tim += (
    s((x - 1340) / 117)
    * s((y - 280) / 130)
    * (np.minimum(tim, 2.88 + (520 - y) * 0.002 + 0.052 * nk) - tim)
)
# Blend construction only across lot boundaries. Keep the angular starts of individual rafters.
tim = 0.38 * tim + 0.62 * (blur(tim * 39, 4.2) / 39)
tim += 0.017 * noise(410, 225) + 0.012 * noise(981, 605)
# Gradual lighting of real, persistent sky texture, leaving architectural pixels for the ink stage.
wash = (
    2.28 + np.clip((1550 - x) * 0.0011, 0, 1.55) + 0.2 * np.sin(x * 0.004 + y * 0.005) + 0.055 * nk
)
tone = r * 0.3 + g * 0.6 + b * 0.1


def edges(a):
    return np.clip(abs(a - blur(a, 2)) / 32, 0, 1)


relief = edges(tone)
np.save(
    "build/stage.npy",
    np.ascontiguousarray(np.dstack((night, day, matte, tim, wash, relief, nk, lock)), dtype="f"),
)
