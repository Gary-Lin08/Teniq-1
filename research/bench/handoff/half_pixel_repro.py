"""Reproduce the coordinate offset in the Teniq engine's ball decoding (read-only; nothing is modified).

Usage:  python bench/handoff/half_pixel_repro.py /path/to/Teniq-1/engine

The engine renders its training target with dataset.gaussian_target (label pixel index p ->
heat-map coordinate p * heatmap/label) and decodes with ball.decode_candidates, whose default
pixel_centers=True adds half a heat-map pixel before scaling back.  Round trip: p -> p + S/2,
where S = source size / heat-map size.  decode_heatmap (pixel_centers=False) returns p exactly.
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from tennis_engine.ball import decode_candidates, decode_heatmap  # noqa: E402
from tennis_engine.dataset import LABEL_SIZE, gaussian_target  # noqa: E402
from tennis_engine.tracknet import INPUT_SIZE  # noqa: E402

print("label size", LABEL_SIZE, "heat-map size", INPUT_SIZE)
for source in (LABEL_SIZE, (1920, 1080), (3840, 2160)):
    errors_default, errors_plain = [], []
    for px, py in ((100, 80), (641, 359), (1001.5, 500.25), (37, 700)):
        heat = np.squeeze(gaussian_target((px, py)).numpy())          # the label is in LABEL_SIZE pixel indices
        truth = (px * source[0] / LABEL_SIZE[0], py * source[1] / LABEL_SIZE[1])  # same point at this output size
        d = decode_candidates(heat, source, k=1, threshold=.5)[0].xy             # default pixel_centers=True
        h = decode_heatmap(heat, source, threshold=.5, max_area=10 ** 6).xy     # pixel_centers=False
        errors_default.append((d[0] - truth[0], d[1] - truth[1]))
        errors_plain.append((h[0] - truth[0], h[1] - truth[1]))
    print(f"output {source}: decode_candidates default error (x, y) px = {np.mean(errors_default, 0).round(3).tolist()}"
          f" | decode_heatmap error = {np.mean(errors_plain, 0).round(3).tolist()}")
