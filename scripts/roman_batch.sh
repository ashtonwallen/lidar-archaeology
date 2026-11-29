#!/bin/bash
# usage: roman_batch.sh FID...   runs each road, one after another (single process, polite to the lidar service)
cd "$(dirname "$0")"
for f in "$@"; do
  uv run -q --with numpy --with scipy --with requests --with tifffile --with pyproj --with pillow --with imagecodecs python roman_detect.py road $f 2>&1 | grep -v "^ win"
done
