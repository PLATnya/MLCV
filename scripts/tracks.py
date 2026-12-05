"""Link boxes across consecutive frames into tracks (one vehicle or one false alarm over time).

Greedy nearest-centre linking: a box joins a track whose last box is within
center_dist x that box's longer side, nearest pairs first; a track may skip up
to max_gap frames. Labels carry no vehicle ids, so this is how evaluate.py
groups vehicles and false alarms over time and how refine_labels.py finds
label flicker.
"""
from __future__ import annotations

import numpy as np


def build_tracks(boxes: list[np.ndarray], center_dist: float, max_gap: int) -> list[list[tuple[int, int]]]:
    """Tracks as lists of (frame index, box index), from per-frame (N, 4) x1y1x2y2 boxes."""
    tracks, last = [], []
    for fi, b in enumerate(boxes):
        c = (b[:, :2] + b[:, 2:]) / 2
        free = np.ones(len(b), dtype=bool)
        alive = [k for k, (lf, _) in enumerate(last) if fi - lf <= max_gap + 1]
        if alive and len(b):
            prev = np.stack([last[k][1] for k in alive])
            pc = (prev[:, :2] + prev[:, 2:]) / 2
            scale = np.maximum(prev[:, 2] - prev[:, 0], prev[:, 3] - prev[:, 1])
            d = np.linalg.norm(pc[:, None] - c[None], axis=2) / scale[:, None]
            for a, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
                if d[a, j] > center_dist:
                    break
                k = alive[a]
                if free[j] and last[k][0] != fi:
                    tracks[k].append((fi, j))
                    last[k] = (fi, b[j])
                    free[j] = False
        for j in np.flatnonzero(free):
            tracks.append([(fi, j)])
            last.append((fi, b[j]))
    return tracks
