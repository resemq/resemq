# Leiden at dusk

The [Leiden workflow](../.github/workflows/leiden.yml) runs every two hours and publishes `dusk.webp`, `dusk.png`, weather captions, and [state.json](https://raw.githubusercontent.com/resemq/resemq/output/state.json) to the `output` branch.

- Master film (`assets/master_768.mp4`) and reduced-motion still (`assets/master_hero_960.png`) are rendered in Blender 5.3 with matching hardware-Z layer masks (`assets/masks_384.npz`) and 3D-tracked window and moon coordinates (`assets/tracks.json`).
- [Open-Meteo](https://open-meteo.com/) drives live Leiden weather (clouds, rain and canal ripples, snow, and golden-hour tint), masked strictly outside the open attic window.
- [Astronomy Engine](https://github.com/cosinekitty/astronomy) calculates the current Moon phase.
- Eleven facade windows reflect the last eleven days of GitHub contributions (amber for 1-2 commits, warm gold for 3+).

Run from the repository root with Python 3.12 and `ffmpeg`:

```sh
python -m pip install pillow numpy astronomy-engine==2.1.19
python scripts/render_leiden_cinema.py --assets assets --out dist
```

Set `GITHUB_TOKEN` to fetch live contribution counts locally; offline runs fall back to sample data.
