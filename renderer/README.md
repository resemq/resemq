# One More Window

The stars stay still. The city grows around them.

[56 pairs of coordinates](layers/lights.json) mark lit windows in the finished painting. [The film](film.py) puts a star at each of those pixels before the first brushstroke. [The monitor](desk.py) plots the same points on the desk.

[The brush](strokes.cpp) follows the canal, turns overhead and splits into individual bristles. [The timing map](prepare.py) controls when each roof, wall and stretch of scaffolding catches up with the ink. [The encoder](encode.py) keeps the lettering still while the steam and pencil move.

## Render locally

From the repository root on Linux, run `make -C renderer` with a C++17 compiler, Python, NumPy and Pillow with WebP support. The render writes 180 frames at 24 fps, a WebP, a reduced-motion still and the large painting to `renderer/build/`. It leaves the published files in `art/` alone.

`make -C renderer check` renders and compares all three files byte for byte. Compiler, CPU and codec differences can change the bytes. The published build used Python 3.14, NumPy 2.5.5 and Pillow 13.0.0.
