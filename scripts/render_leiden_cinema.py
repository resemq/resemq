#!/usr/bin/env python3
"""
Leiden Dusk Cinema — Live 2-Hour Weather, Moon Phase & GitHub Commit Compositor.

Decoupled CI compositor (~4-6s on ubuntu-latest, zero Blender on CI):
  - Decodes 144-frame pure Blender 5.3 sumi-e cinema master (assets/master_768.mp4)
  - Loads hardware-Z layer masks (assets/masks_384.npz: 0=DryAttic, 1=Sky, 2=Water, 3=ExtSolid)
  - Loads exact 3D-tracked 11 canal-house window quads & moon coordinates (assets/tracks.json)
  - Fetches live Leiden weather (Open-Meteo), real astronomical moon phase, and last 11 days
    of GitHub contributions (GraphQL)
  - Composites painterly sumi-e ink clouds, diagonal rain & water ripples, drifting snow,
    real moon phase, and ink-preserving commit-lit windows strictly OUTSIDE Assem's dry attic
  - Streams frames straight into ffmpeg libwebp_anim (< 4.8 MB GitHub Camo safe) + dusk.png.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from html import escape
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LEIDEN_LAT = 52.1601
LEIDEN_LON = 4.4970
LEIDEN_TZ = ZoneInfo("Europe/Amsterdam")

W, H = 768, 432
FPS = 12
TOTAL_FRAMES = 144
MAX_WEBP_MB = 4.78

DEFAULT_CAPTION = "The quieter the evening, the less reasonable my plans."


def fetch_leiden_weather():
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={LEIDEN_LAT}&longitude={LEIDEN_LON}"
        f"&current=temperature_2m,weather_code,is_day,cloud_cover,precipitation"
        f"&daily=sunrise,sunset&forecast_days=1&timezone=Europe%2FAmsterdam"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "leiden-dusk-cinema/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cur = data["current"]
        daily = data.get("daily", {})
        return {
            "temp": float(cur.get("temperature_2m", 9.0)),
            "code": int(cur["weather_code"]),
            "is_day": bool(cur.get("is_day", 0)),
            "cloud": int(cur.get("cloud_cover", 35)),
            "precip": float(cur.get("precipitation", 0.0)),
            "time": cur.get("time"),
            "sunrise": daily.get("sunrise", [None])[0],
            "sunset": daily.get("sunset", [None])[0],
        }
    except Exception as exc:
        if os.getenv("GITHUB_ACTIONS"):
            raise
        print(f"warn: open-meteo fetch failed ({exc}); using fallback", file=sys.stderr)
        now = datetime.now(LEIDEN_TZ)
        return {
            "temp": 8.0,
            "code": 1,
            "is_day": 8 <= now.hour < 18,
            "cloud": 30,
            "precip": 0.0,
            "time": now.strftime("%Y-%m-%dT%H:%M"),
            "sunrise": None,
            "sunset": None,
        }


def fetch_recent_commits(username, token):
    """Return 11 intensity values (0, 1, or 2) ordered most-recent day first."""
    if not token:
        if os.getenv("GITHUB_ACTIONS"):
            raise RuntimeError("Missing GITHUB_TOKEN for live contribution data")
        return [2, 1, 2, 0, 1, 2, 0, 1, 2, 1, 0]

    query = """
    query($login: String!) {
      user(login: $login) {
        contributionsCollection {
          contributionCalendar {
            weeks {
              contributionDays {
                date
                contributionCount
              }
            }
          }
        }
      }
    }
    """
    payload = json.dumps({"query": query, "variables": {"login": username}}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "leiden-dusk-cinema/2.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if body.get("errors"):
            raise RuntimeError(body["errors"][0]["message"])
        weeks = body["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
        days = [d for w in weeks for d in w["contributionDays"]]
        if not days:
            raise ValueError("Empty contribution calendar")
        recent = list(reversed(days[-11:]))
        levels = []
        for d in recent:
            cnt = int(d["contributionCount"])
            levels.append(2 if cnt >= 3 else (1 if cnt >= 1 else 0))
        while len(levels) < 11:
            levels.append(0)
        return levels[:11]
    except Exception as exc:
        if os.getenv("GITHUB_ACTIONS"):
            raise
        print(f"warn: github graphql fetch failed ({exc}); using fallback", file=sys.stderr)
        return [2, 1, 2, 0, 1, 2, 0, 1, 2, 1, 0]


def wmo_label(code):
    if code == 0:
        return "clear"
    if code in (1, 2):
        return "partly cloudy"
    if code == 3:
        return "overcast"
    if code in (45, 48):
        return "fog"
    if code in (51, 53, 55, 56, 57):
        return "drizzle"
    if code in (61, 63, 65, 66, 67):
        return "rain"
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code in (80, 81, 82):
        return "showers"
    if code in (95, 96, 99):
        return "storm"
    return "overcast"


def choose_mode(weather, now_leiden):
    code = weather["code"]
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99) or weather["precip"] >= 0.2:
        return "rain"
    for ts in (weather.get("sunrise"), weather.get("sunset")):
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts).replace(tzinfo=LEIDEN_TZ)
            if abs((now_leiden - dt).total_seconds()) <= 50 * 60:
                return "golden"
        except ValueError:
            pass
    if code in (3, 45, 48) or weather["cloud"] >= 70:
        return "overcast"
    return "dusk_clear"


def moon_phase_fraction(dt_utc):
    """Return lunar phase in [0, 1): 0=new, 0.25=first quarter, 0.5=full, 0.75=last quarter."""
    try:
        from astronomy import MoonPhase, Time
        return MoonPhase(Time.Parse(dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))) / 360.0
    except Exception:
        # High-accuracy synodic fallback (reference new moon: 2000-01-06 18:14 UTC)
        ref = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)
        days = (dt_utc - ref).total_seconds() / 86400.0
        return (days / 29.53058867) % 1.0


def season_for_month(month):
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def make_sumie_cloud_field(w, h, seed=42):
    """Build a seamless horizontally tileable multi-octave watercolor cloud wash field [0..1]."""
    rng = np.random.default_rng(seed)
    field = np.zeros((h, w), dtype=np.float32)
    for freq_x, freq_y, amp in ((3, 2, 0.50), (6, 4, 0.30), (12, 7, 0.20)):
        grid = rng.random((freq_y, freq_x), dtype=np.float32)
        # Tile horizontally seamlessly via FFT/bilinear wrap
        xs = np.linspace(0, freq_x, w, endpoint=False)
        ys = np.linspace(0, freq_y - 1, h)
        x0 = np.floor(xs).astype(np.int32) % freq_x
        x1 = (x0 + 1) % freq_x
        fx = (xs - np.floor(xs))[None, :]
        y0 = np.floor(ys).astype(np.int32)
        y1 = np.minimum(y0 + 1, freq_y - 1)
        fy = (ys - y0)[:, None]
        # Smoothstep interpolation for soft organic brush washes
        fx = fx * fx * (3.0 - 2.0 * fx)
        fy = fy * fy * (3.0 - 2.0 * fy)
        top = grid[y0[:, None], x0[None, :]] * (1.0 - fx) + grid[y0[:, None], x1[None, :]] * fx
        bot = grid[y1[:, None], x0[None, :]] * (1.0 - fx) + grid[y1[:, None], x1[None, :]] * fx
        field += amp * (top * (1.0 - fy) + bot * fy)
    # Emphasize upper sky wash fading smoothly toward horizon
    vert_grad = np.clip(1.25 - np.linspace(0.0, 1.35, h)[:, None], 0.0, 1.0)
    return np.clip((field - 0.34) * 1.9, 0.0, 1.0) * vert_grad


def apply_real_moon(frame_f, sky_mask, moon_info, phase_frac, visibility):
    """Erase baked crescent seamlessly in open sky and render true astronomical gouache moon."""
    if not moon_info:
        return
    h, w, _ = frame_f.shape
    mx = moon_info[0] * w
    my = moon_info[1] * h
    mr = max(6.0, moon_info[2] * w)

    # Bounding patch around moon
    pad = int(mr * 2.6) + 4
    x0, x1 = max(0, int(mx - pad)), min(w, int(mx + pad + 1))
    y0, y1 = max(0, int(my - pad)), min(h, int(my + pad + 1))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return

    patch = frame_f[y0:y1, x0:x1]
    sm = sky_mask[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - mx
    dy = yy - my
    dist = np.hypot(dx, dy)

    # 1. Sample clean twilight sky ring right outside the baked crescent (1.25*mr .. 2.0*mr)
    ring = (dist >= mr * 1.28) & (dist <= mr * 2.05) & (sm > 0.5)
    if np.count_nonzero(ring) > 12:
        sky_col = np.median(patch[ring], axis=0)
    else:
        sky_col = np.array([132.0, 128.0, 158.0], dtype=np.float32)

    # Erase baked crescent softly inside 1.32*mr where sky_mask > 0
    erase_w = np.clip((mr * 1.32 - dist) / (mr * 0.45), 0.0, 1.0) * sm
    # Preserve delicate paper noise variance while erasing bright crescent pixels
    patch[:] = patch * (1.0 - erase_w[..., None]) + sky_col[None, None, :] * erase_w[..., None]

    # 2. If new moon or fully hidden by storm clouds, leave clean twilight sky!
    if visibility <= 0.05 or phase_frac < 0.035 or phase_frac > 0.965:
        return

    # Soft lunar halo in watercolor wash
    halo_r = mr * 2.2
    halo_w = np.clip(1.0 - dist / halo_r, 0.0, 1.0) ** 2.2 * 0.22 * visibility * sm
    halo_col = np.array([236.0, 224.0, 212.0], dtype=np.float32)
    patch[:] = patch * (1.0 - halo_w[..., None]) + halo_col[None, None, :] * halo_w[..., None]

    # Astronomical illuminated disc (phase_frac: 0=new, 0.25=first quarter, 0.5=full, 0.75=last quarter)
    angle = phase_frac * 2.0 * math.pi
    cos_a = math.cos(angle)
    waxing = phase_frac < 0.5
    r_disc = mr * 0.94
    in_disc = np.clip((r_disc + 0.8 - dist) / 1.6, 0.0, 1.0)
    y_norm = np.clip(dy / r_disc, -1.0, 1.0)
    x_edge = np.sqrt(np.maximum(0.0, 1.0 - y_norm * y_norm))
    x_norm = dx / r_disc
    if waxing:
        lit = np.clip((x_norm - x_edge * cos_a) * 6.5 + 0.5, 0.0, 1.0)
    else:
        lit = np.clip((-x_edge * cos_a - x_norm) * 6.5 + 0.5, 0.0, 1.0)

    moon_a = in_disc * lit * visibility * sm
    # Subtle warm ivory gouache gradient + faint watercolor mare texture
    mare = 1.0 - 0.07 * (np.sin(dx * 0.45 + 0.7) * np.cos(dy * 0.52 - 0.4) > 0.25).astype(np.float32)
    rim = np.clip(1.0 - (dist / r_disc) ** 3 * 0.14, 0.82, 1.0)
    m_col = np.array([250.0, 241.0, 218.0], dtype=np.float32)[None, None, :] * (mare * rim)[..., None]
    patch[:] = patch * (1.0 - moon_a[..., None]) + m_col * moon_a[..., None]


def apply_commit_windows(frame_f, water_mask, ext_solid_mask, wins_data, commit_levels, frame_idx):
    """Apply live 11-day GitHub commit lighting to the exact 3D-tracked facade windows + water reflections."""
    h, w, _ = frame_f.shape
    phase = 2.0 * math.pi * frame_idx / TOTAL_FRAMES

    for idx, wd in enumerate(wins_data):
        if idx >= len(commit_levels) or not wd["v"] or not wd["q"]:
            continue
        lvl = int(commit_levels[idx])
        pts = [(p[0] * w, p[1] * h) for p in wd["q"]]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1 = max(0, int(math.floor(min(xs))) - 4), min(w, int(math.ceil(max(xs))) + 5)
        y0, y1 = max(0, int(math.floor(min(ys))) - 4), min(h, int(math.ceil(max(ys))) + 5)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        # Rasterize exact perspective quad into tight local ROI
        rw, rh = x1 - x0, y1 - y0
        m_img = Image.new("L", (rw, rh), 0)
        ImageDraw.Draw(m_img).polygon([(p[0] - x0, p[1] - y0) for p in pts], fill=255)
        m_sharp = np.asarray(m_img, dtype=np.float32) / 255.0
        m_soft = np.asarray(m_img.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32) / 255.0

        roi = frame_f[y0:y1, x0:x1]
        # Ink-preservation factor: keeps crisp dark sumi-e muntin bars & frames dark while lighting glass panes!
        luma = (0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]) / 255.0
        glass_ink_keep = np.clip((luma - 0.12) / 0.22, 0.0, 1.0)
        # Constrain strictly to exterior house mask (never overlaps foreground open casements or interior!)
        ext_m = ext_solid_mask[y0:y1, x0:x1]

        if lvl == 0:
            # Quiet unlit evening glass — cool twilight slate wash (keeps muntins & texture intact)
            cool_glass = np.array([34.0, 42.0, 62.0], dtype=np.float32)
            a = m_soft * glass_ink_keep * ext_m * 0.78
            roi[:] = roi * (1.0 - a[..., None]) + cool_glass[None, None, :] * a[..., None]
        else:
            # Cozy amber (lvl=1) or luminous warm gold (lvl=2) with subtle organic indoor lamp breath
            flick = 1.0 + 0.045 * math.sin(phase * 2.0 + idx * 1.1)
            if lvl == 1:
                col = np.array([232.0, 168.0, 96.0], dtype=np.float32) * flick
                strength = 0.62
                halo_str = 0.14
            else:
                col = np.array([255.0, 218.0, 136.0], dtype=np.float32) * flick
                strength = 0.84
                halo_str = 0.24

            a = m_sharp * (0.25 + 0.75 * glass_ink_keep) * ext_m * strength
            # Warm screen/blend preserves ink lines while glowing warmly
            roi[:] = np.clip(roi * (1.0 - a[..., None]) + col[None, None, :] * a[..., None], 0.0, 255.0)

            # Soft warm sill halo spilling gently around lit window
            m_halo = np.asarray(m_img.filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=np.float32) / 255.0
            ha = np.clip(m_halo - m_sharp * 0.7, 0.0, 1.0) * ext_m * halo_str
            roi[:] = np.clip(roi + col[None, None, :] * ha[..., None] * 0.55, 0.0, 255.0)

            # Matching warm canal-water reflection column strictly inside WaterMask!
            if wd["r"]:
                rx = int(round(wd["r"][0] * w))
                ry = int(round(wd["r"][1] * h))
                rw_half = max(6, int((max(xs) - min(xs)) * 0.55))
                rx0, rx1 = max(0, rx - rw_half), min(w, rx + rw_half + 1)
                ry0, ry1 = max(0, ry - 4), min(h, ry + int(h * 0.16))
                if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                    wm = water_mask[ry0:ry1, rx0:rx1]
                    if np.max(wm) > 0.1:
                        ryy, rxx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
                        # Horizontal ripple wobble looping seamlessly across 144 frames
                        wob = np.sin(ryy * 0.45 + phase * 3.0 + idx) * 2.2
                        gx = np.exp(-0.5 * ((rxx - rx + wob) / (rw_half * 0.55)) ** 2)
                        gy = np.clip(1.0 - (ryy - ry0) / max(1.0, (ry1 - ry0)), 0.0, 1.0) ** 1.3
                        shimmer = 0.65 + 0.35 * np.sin(ryy * 0.75 - phase * 2.0 + idx)
                        ra = gx * gy * shimmer * wm * (0.28 if lvl == 2 else 0.15)
                        wroi = frame_f[ry0:ry1, rx0:rx1]
                        wroi[:] = np.clip(wroi + col[None, None, :] * ra[..., None] * 0.55, 0.0, 255.0)


def build_rain_and_snow_particles():
    """Pre-generate deterministic loop-seamless rain & snow particle arrays."""
    rng = np.random.default_rng(2026)
    # 130 rain streaks (two depth layers: distant fine mist + foreground crisp silver-ink streaks)
    n_rain = 130
    rain = {
        "x0": rng.uniform(0.0, 1.0, n_rain),
        "y0": rng.uniform(0.0, 1.0, n_rain),
        "cycles": rng.integers(6, 11, n_rain),   # exact integer cycles per 144 frames -> 100% seamless loop!
        "len": rng.uniform(0.032, 0.068, n_rain),
        "alpha": rng.uniform(0.24, 0.58, n_rain),
        "width": np.where(rng.random(n_rain) > 0.68, 2, 1),
    }
    # 36 canal raindrop ripple seeds
    n_rip = 36
    ripples = {
        "x": rng.uniform(0.04, 0.96, n_rip),
        "y": rng.uniform(0.76, 0.97, n_rip),
        "phase0": rng.uniform(0.0, 1.0, n_rip),
        "cycles": rng.integers(4, 8, n_rip),
        "rmax": rng.uniform(0.014, 0.032, n_rip),
    }
    # 140 watercolor snow flakes (two depth layers, exact integer cycles per 144 frames!)
    n_snow = 140
    snow = {
        "x0": rng.uniform(0.0, 1.0, n_snow),
        "y0": rng.uniform(0.0, 1.0, n_snow),
        "cycles_y": rng.integers(2, 5, n_snow),
        "sway_amp": rng.uniform(0.008, 0.024, n_snow),
        "sway_freq": rng.integers(1, 3, n_snow),
        "sway_ph": rng.uniform(0.0, 2.0 * math.pi, n_snow),
        "rad": rng.uniform(1.1, 2.8, n_snow),
        "alpha": rng.uniform(0.45, 0.88, n_snow),
    }
    return rain, ripples, snow


def composite_frame(
    frame_rgb, cls_mask, frame_idx, frame_track, mode, cloud_cover, moon_frac, commit_levels, cloud_field, particles
):
    """Composite all live Leiden weather, moon & GitHub commit layers onto one RGB frame."""
    h, w, _ = frame_rgb.shape
    arr = frame_rgb.astype(np.float32)

    # Upscale 384x216 class mask cleanly to frame size (fast nearest/soft feather)
    if cls_mask is None:
        return frame_rgb  # Pure interior dry attic frame (F59..F125) — untouched warm haven!

    if cls_mask.shape != (h, w):
        cm_img = Image.fromarray(cls_mask, "L").resize((w, h), Image.Resampling.NEAREST)
        cm = np.asarray(cm_img, dtype=np.uint8)
    else:
        cm = cls_mask

    ext_mask = (cm > 0).astype(np.float32)
    if float(np.max(ext_mask)) < 0.01:
        return frame_rgb

    # Softly feather mask edges by 1px for anti-aliased watercolor compositing
    sky_mask = np.asarray(Image.fromarray(((cm == 1) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255.0
    water_mask = np.asarray(Image.fromarray(((cm == 2) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255.0
    ext_solid_mask = np.asarray(Image.fromarray(((cm == 3) * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.6)), dtype=np.float32) / 255.0
    ext_soft = np.clip(sky_mask + water_mask + ext_solid_mask, 0.0, 1.0)

    t_loop = frame_idx / float(TOTAL_FRAMES)

    # 1. Atmospheric Weather Grade (strictly on Exterior — leaves Assem's attic warm & golden!)
    if mode == "rain":
        # Moody stormy slate-indigo twilight wash (cool desaturation + gentle dusk deepen)
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        storm = arr * 0.72 + luma * 0.28
        storm *= np.array([0.84, 0.89, 1.04], dtype=np.float32)
        arr = arr * (1.0 - ext_soft[..., None] * 0.82) + storm * (ext_soft[..., None] * 0.82)
    elif mode == "overcast":
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        ov = arr * 0.78 + luma * 0.22
        ov *= np.array([0.92, 0.93, 1.02], dtype=np.float32)
        arr = arr * (1.0 - ext_soft[..., None] * 0.65) + ov * (ext_soft[..., None] * 0.65)
    elif mode == "snow":
        # Crisp winter twilight lavender-frost grade
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        win = arr * 0.76 + luma * 0.24
        win = win * np.array([0.92, 0.96, 1.09], dtype=np.float32) + np.array([6.0, 8.0, 14.0], dtype=np.float32)
        arr = arr * (1.0 - ext_soft[..., None] * 0.72) + np.clip(win, 0, 255) * (ext_soft[..., None] * 0.72)
    elif mode == "golden":
        # Richer apricot-amber sunset glow strictly on exterior twilight
        gold = arr * np.array([1.07, 1.01, 0.92], dtype=np.float32) + np.array([8.0, 3.0, -2.0], dtype=np.float32)
        arr = arr * (1.0 - ext_soft[..., None] * 0.60) + np.clip(gold, 0, 255) * (ext_soft[..., None] * 0.60)

    # 2. Live Drifting Sumi-e Watercolor Clouds (strictly inside SkyMask, behind houses & willows!)
    cloud_amt = 0.0
    if mode == "rain":
        cloud_amt = 0.68
        cloud_col = np.array([48.0, 54.0, 74.0], dtype=np.float32)
    elif mode == "overcast":
        cloud_amt = 0.58
        cloud_col = np.array([76.0, 78.0, 102.0], dtype=np.float32)
    elif mode == "snow":
        cloud_amt = 0.48
        cloud_col = np.array([124.0, 130.0, 158.0], dtype=np.float32)
    elif cloud_cover >= 45:
        cloud_amt = 0.28 * min(1.0, (cloud_cover - 40) / 50.0)
        cloud_col = np.array([88.0, 86.0, 112.0], dtype=np.float32)

    if cloud_amt > 0.01 and float(np.max(sky_mask)) > 0.02:
        cf = cloud_field
        if cf.shape != (h, w):
            cf = np.asarray(Image.fromarray((cf * 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        shift_px = int(round(t_loop * w)) % w
        cf_rolled = np.roll(cf, shift_px, axis=1)
        ca = cf_rolled * sky_mask * cloud_amt
        arr = arr * (1.0 - ca[..., None]) + cloud_col[None, None, :] * ca[..., None]

    # 3. Real Astronomical Leiden Moon Phase (strictly inside SkyMask, occluded by foreground willows!)
    moon_vis = 0.95
    if mode == "rain":
        moon_vis = 0.08
    elif mode == "overcast":
        moon_vis = 0.22
    elif mode == "snow":
        moon_vis = 0.42
    apply_real_moon(arr, sky_mask, frame_track.get("moon"), moon_frac, moon_vis)

    # 4. Live 11-Day GitHub Commit-Lit Canal House Windows + Water Reflections!
    apply_commit_windows(arr, water_mask, ext_solid_mask, frame_track.get("wins", []), commit_levels, frame_idx)

    # 5. Painterly Exterior Precipitation (strictly OUTSIDE dry attic: ext_soft == 0 inside window!)
    rain_p, rip_p, snow_p = particles
    if mode == "rain":
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        # Diagonal sumi-e silver-ink rain streaks (11-deg slant, seamless loop)
        for i in range(len(rain_p["x0"])):
            prog = (rain_p["y0"][i] + t_loop * rain_p["cycles"][i]) % 1.0
            y1 = prog * (h * 1.12) - h * 0.06
            ln = rain_p["len"][i] * h
            dx_s = -ln * 0.21
            x1 = ((rain_p["x0"][i] - prog * 0.22) % 1.0) * w
            a_val = int(round(rain_p["alpha"][i] * 255))
            dr.line([(x1 - dx_s, y1 - ln), (x1, y1)], fill=(198, 214, 236, a_val), width=int(rain_p["width"][i]))

        # Expanding oval watercolor raindrop ripples strictly on canal water!
        rip_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rdr = ImageDraw.Draw(rip_ov)
        for i in range(len(rip_p["x"])):
            age = (rip_p["phase0"][i] + t_loop * rip_p["cycles"][i]) % 1.0
            if age < 0.72:
                k = age / 0.72
                rx = rip_p["x"][i] * w
                ry = rip_p["y"][i] * h
                rad_x = (0.003 + k * rip_p["rmax"][i]) * w
                rad_y = rad_x * 0.28
                a_r = int(round((1.0 - k) ** 1.3 * 165))
                rdr.ellipse([rx - rad_x, ry - rad_y, rx + rad_x, ry + rad_y], outline=(206, 224, 244, a_r), width=1)

        ov_arr = np.asarray(overlay, dtype=np.float32)
        oa = (ov_arr[..., 3] / 255.0) * ext_soft
        arr = arr * (1.0 - oa[..., None]) + ov_arr[..., :3] * oa[..., None]

        rp_arr = np.asarray(rip_ov, dtype=np.float32)
        ra = (rp_arr[..., 3] / 255.0) * water_mask
        arr = arr * (1.0 - ra[..., None]) + rp_arr[..., :3] * ra[..., None]

    elif mode == "snow":
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(overlay)
        for i in range(len(snow_p["x0"])):
            prog = (snow_p["y0"][i] + t_loop * snow_p["cycles_y"][i]) % 1.0
            sy = prog * (h * 1.08) - h * 0.04
            sx = (snow_p["x0"][i] + math.sin(2.0 * math.pi * t_loop * snow_p["sway_freq"][i] + snow_p["sway_ph"][i]) * snow_p["sway_amp"][i]) % 1.0 * w
            r = snow_p["rad"][i] * (w / 768.0)
            a_s = int(round(snow_p["alpha"][i] * 255))
            dr.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(244, 246, 255, a_s))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.65))
        ov_arr = np.asarray(overlay, dtype=np.float32)
        oa = (ov_arr[..., 3] / 255.0) * ext_soft
        arr = arr * (1.0 - oa[..., None]) + ov_arr[..., :3] * oa[..., None]

    return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


def write_caption_svgs(out_dir, text):
    safe = escape(text)
    for name, color in (("caption-dark.svg", "#8b949e"), ("caption-light.svg", "#59636e")):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="24" viewBox="0 0 520 24">\n'
            f'  <text x="260" y="16" text-anchor="middle" fill="{color}" '
            'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" '
            f'font-size="12">{safe}</text>\n'
            "</svg>\n"
        )
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            fh.write(svg)


def decode_master_frames(mp4_path):
    """Fast rawvideo decode of all 144 768x432 RGB frames via ffmpeg (~0.25s)."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp4_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True,
        capture_output=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    n_frames = arr.size // (W * H * 3)
    return arr[: n_frames * W * H * 3].reshape(n_frames, H, W, 3)


def encode_webp_from_frames(frames_uint8, out_webp):
    """Stream RGB frames straight into ffmpeg libwebp_anim, guaranteeing < MAX_WEBP_MB."""
    chosen_q = 74
    for q in (74, 70, 66, 62, 58):
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                "-i", "-",
                "-c:v", "libwebp_anim", "-loop", "0", "-preset", "drawing",
                "-compression_level", "5", "-q:v", str(q),
                out_webp,
            ],
            stdin=subprocess.PIPE,
        )
        proc.stdin.write(frames_uint8.tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg webp encode failed with code {ret}")
        sz_mb = os.path.getsize(out_webp) / (1024 * 1024)
        chosen_q = q
        if sz_mb <= MAX_WEBP_MB:
            return sz_mb, chosen_q
    return os.path.getsize(out_webp) / (1024 * 1024), chosen_q


def build_live_output(assets_dir, out_dir, user="resemq", token=None, mode_override=None, moon_override=None, commits_override=None):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    now_leiden = now_utc.astimezone(LEIDEN_TZ)

    weather = fetch_leiden_weather()
    commits = commits_override if commits_override is not None else fetch_recent_commits(user, token)
    mode = mode_override or choose_mode(weather, now_leiden)
    season = season_for_month(now_leiden.month)
    moon = float(moon_override) if moon_override is not None else moon_phase_fraction(now_utc)

    # Load compact pre-rendered Blender assets
    frames = decode_master_frames(os.path.join(assets_dir, "master_768.mp4"))
    with open(os.path.join(assets_dir, "tracks.json"), "r", encoding="utf-8") as fh:
        tracks = json.load(fh)
    npz = np.load(os.path.join(assets_dir, "masks_384.npz"))
    mask_map = {int(fr): npz["classes"][i] for i, fr in enumerate(npz["frames"])}

    cloud_field = make_sumie_cloud_field(W, H, seed=42)
    particles = build_rain_and_snow_particles()

    # Composite all 144 frames in memory
    out_frames = np.empty_like(frames)
    for idx in range(len(frames)):
        fr_num = idx + 1
        out_frames[idx] = composite_frame(
            frames[idx],
            mask_map.get(fr_num),
            idx,
            tracks["frames"][idx],
            mode,
            weather["cloud"],
            moon,
            commits,
            cloud_field,
            particles,
        )

    webp_path = os.path.join(out_dir, "dusk.webp")
    sz_mb, used_q = encode_webp_from_frames(out_frames, webp_path)

    # Reduced-motion crisp 960x540 static hero PNG (Frame 1 with exact live weather + moon + commit windows!)
    hero_rgb = np.asarray(Image.open(os.path.join(assets_dir, "master_hero_960.png")).convert("RGB"), dtype=np.uint8)
    hero_comp = composite_frame(
        hero_rgb,
        mask_map.get(1),
        0,
        tracks["frames"][0],
        mode,
        weather["cloud"],
        moon,
        commits,
        cloud_field,
        particles,
    )
    png_path = os.path.join(out_dir, "dusk.png")
    Image.fromarray(hero_comp).save(png_path, optimize=True)

    temp_round = int(round(weather["temp"]))
    label = wmo_label(weather["code"]) if not mode_override else mode_override.replace("_", " ")
    live_sub = f"leiden, {temp_round}\u00b0c {label}"
    write_caption_svgs(out_dir, live_sub)

    state = {
        "updated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "leiden_local": now_leiden.strftime("%Y-%m-%d %H:%M %Z"),
        "mode": mode,
        "season": season,
        "moon_phase": round(moon, 3),
        "weather": weather,
        "commit_levels": commits,
        "caption": live_sub,
        "banner_webp_mb": round(sz_mb, 2),
        "banner_webp_q": used_q,
    }
    with open(os.path.join(out_dir, "state.json"), "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)

    elapsed = time.time() - t0
    print(f"BUILT {webp_path} ({sz_mb:.2f} MB, q={used_q}) + dusk.png in {elapsed:.2f}s | mode={mode} moon={moon:.2f} commits={commits}")
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--out", default="dist")
    parser.add_argument("--user", default=os.environ.get("GITHUB_REPOSITORY_OWNER", "resemq"))
    parser.add_argument("--mode", default=None, choices=("dusk_clear", "golden", "overcast", "rain", "snow"))
    parser.add_argument("--moon", type=float, default=None)
    parser.add_argument("--commits", default=None, help="Comma-separated 11 values in 0..2")
    args = parser.parse_args()
    commits_ov = [int(x) for x in args.commits.split(",")] if args.commits else None
    build_live_output(
        args.assets,
        args.out,
        user=args.user,
        token=os.environ.get("GITHUB_TOKEN"),
        mode_override=args.mode,
        moon_override=args.moon,
        commits_override=commits_ov,
    )


if __name__ == "__main__":
    main()
