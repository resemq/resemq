CXX ?= g++
PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: render check
render: build/paint.so build/stage.npy
	$(PYTHON) film.py
	$(PYTHON) encode.py

build:
	mkdir -p $@

build/paint.so: strokes.cpp | build
	$(CXX) -std=c++17 -O3 -march=native -ffast-math -fPIC -shared $< -o $@

build/stage.npy: prepare.py layers/painting.png layers/sky.png | build
	$(PYTHON) prepare.py

check: render
	cmp build/One-More-Window.webp ../art/One-More-Window.webp
	cmp build/One-More-Window.png ../art/One-More-Window.png
	cmp build/Leiden.jpg ../art/Leiden.jpg
