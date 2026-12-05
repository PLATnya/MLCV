#!/usr/bin/env python
"""Correct auto-labels on the dense frame sequences using time consistency.

Training, validation and eval frames are extracted densely (10 fps), so a
real vehicle shows up in neighbouring frames. The accepted boxes of each
sequence (one split and clip, among "splits") are linked into tracks
(tracks.py), then:
    fix     a box whose width or height differs from the mean of its track
            neighbours in the previous and next frame by more than size_jump
            (relative) gets their mean size, keeping its centre
    add     a track that skips 1 to max_gap frames is filled in each skipped
            frame: a rejected auto-label candidate overlapping the
            interpolated box (IoU >= candidate_iou) is promoted to a label;
            otherwise the interpolated box itself is added (models "interp")
    remove  a box linked to nothing (a track of one frame) that has no
            auto-label candidate, accepted or not, near it in the previous or
            next frame is unaccepted; boxes in a sequence's first or last
            frame are kept, since a vehicle may enter or leave there
A split extracted sparsely (e.g. training frames at 2 fps) is too far apart
for this and should be left out of "splits".

Input: the latest labels version, made from the latest frames version.
Output: the next labels version with every clip file (unaccepted boxes stay as
candidates, accepted = 0) and info.json with the added, removed and fixed
counts per clip.

Examples
    python scripts/refine_labels.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_versions import check_source, create_next, latest, write_info  # noqa: E402
from tracks import build_tracks  # noqa: E402


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / (area + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter + 1e-9)


def near(box: list, boxes: list, center_dist: float) -> bool:
    """Whether any of boxes has its centre within center_dist x box size of box's centre."""
    if not boxes:
        return False
    b = np.array([x[:4] for x in boxes], dtype=float)
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    d = np.linalg.norm((b[:, :2] + b[:, 2:4]) / 2 - c, axis=1)
    return bool((d <= center_dist * max(box[2] - box[0], box[3] - box[1])).any())


def refine_sequence(seq: list[list], cfg: dict, max_gap: int) -> dict:
    """Edit the box lists of one frame sequence in place; returns the counts."""
    counts = {"fixed": 0, "promoted": 0, "interpolated": 0, "removed": 0}
    acc = [[j for j, b in enumerate(bs) if b[6]] for bs in seq]
    boxes = [np.array([seq[f][j][:4] for j in idx], dtype=float).reshape(-1, 4) for f, idx in enumerate(acc)]
    tracks = [[(f, acc[f][k]) for f, k in t] for t in build_tracks(boxes, cfg["track"]["center_dist"], max_gap)]

    for t in tracks:
        for i in range(1, len(t) - 1):
            (fp, jp), (f, j), (fn, jn) = t[i - 1], t[i], t[i + 1]
            if fp != f - 1 or fn != f + 1:
                continue
            b, p, n = (np.array(seq[ff][jj][:4], dtype=float) for ff, jj in ((f, j), (fp, jp), (fn, jn)))
            wh, ref = b[2:] - b[:2], ((p[2:] - p[:2]) + (n[2:] - n[:2])) / 2
            if (np.abs(wh - ref) / ref > cfg["size_jump"]).any():
                c = (b[:2] + b[2:]) / 2
                seq[f][j][:4] = [round(float(v), 1) for v in (*(c - ref / 2), *(c + ref / 2))]
                counts["fixed"] += 1

    for t in tracks:
        for (fa, ja), (fb, jb) in zip(t, t[1:]):
            a, b = np.array(seq[fa][ja][:4], dtype=float), np.array(seq[fb][jb][:4], dtype=float)
            for f in range(fa + 1, fb):
                box = a + (b - a) * (f - fa) / (fb - fa)
                cand = [j for j, x in enumerate(seq[f]) if not x[6]]
                if cand:
                    ious = iou_one(box, np.array([seq[f][j][:4] for j in cand], dtype=float))
                    if ious.max() >= cfg["candidate_iou"]:
                        seq[f][cand[int(ious.argmax())]][6] = 1
                        counts["promoted"] += 1
                        continue
                score = round(min(seq[fa][ja][4], seq[fb][jb][4]), 4)
                seq[f].append([*[round(float(v), 1) for v in box], score, "interp", 1])
                counts["interpolated"] += 1

    for t in tracks:
        if len(t) != 1:
            continue
        f, j = t[0]
        if f in (0, len(seq) - 1):
            continue
        if not (near(seq[f][j], seq[f - 1], cfg["track"]["center_dist"])
                or near(seq[f][j], seq[f + 1], cfg["track"]["center_dist"])):
            seq[f][j][6] = 0
            counts["removed"] += 1
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/refine.json"))
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    frames_dir, labels_dir = latest(cfg["frames_root"]), latest(cfg["labels_root"])
    check_source(labels_dir, "frames", frames_dir)

    with open(frames_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["path"] and r["path"].split("/")[0] in cfg["splits"]]
    files = {f.stem: json.loads(f.read_text(encoding="utf-8"))
             for f in sorted(labels_dir.glob("*.json")) if f.name != "info.json"}

    stats = {}
    for split, clip in sorted({(r["path"].split("/")[0], r["clip"]) for r in rows}):
        seq_rows = sorted((r for r in rows if r["clip"] == clip and r["path"].startswith(split + "/")),
                          key=lambda r: float(r["pts_ms"]))
        frames = files[clip]["frames"]
        seq = [frames[r["path"]] for r in seq_rows]
        before = sum(b[6] for bs in seq for b in bs)
        dt = float(np.median(np.diff([float(r["pts_ms"]) for r in seq_rows]))) / 1000
        c = refine_sequence(seq, cfg, max(1, int(round(cfg["track"]["max_gap_s"] / dt))))
        after = sum(b[6] for bs in seq for b in bs)
        c = {"frames": len(seq), "labels_before": before, "added": c["promoted"] + c["interpolated"], **c,
             "labels_after": after}
        stats[f"{split}/{clip}"] = c
        print(f"[{split}/{clip}] {len(seq)} frames | labels {before} -> {after} | added {c['added']} "
              f"(promoted {c['promoted']}, interpolated {c['interpolated']}) | removed {c['removed']} "
              f"| fixed {c['fixed']}")

    out_dir = create_next(cfg["labels_root"])
    for clip, data in files.items():
        (out_dir / f"{clip}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    total = {k: sum(s[k] for s in stats.values()) for k in ("added", "promoted", "interpolated", "removed", "fixed")}
    write_info(out_dir, {"frames": frames_dir, "labels": labels_dir},
               {k: v for k, v in cfg.items() if not k.endswith("_root")}, stats=stats, total=total)
    print(f"Total: added {total['added']}, removed {total['removed']}, fixed {total['fixed']}")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
