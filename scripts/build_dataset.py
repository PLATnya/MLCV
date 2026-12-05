#!/usr/bin/env python
"""Build the tiled YOLO dataset for detector training.

Sources: the latest versions of data/frames, data/labels and data/distances
(labels must come from those frames, distances from those labels).

Frames
    train  frames of each training clip at train_fps (every Nth frame of the
           dense training split, whose labels refine_labels.py corrected over
           time), minus every frame within val_gap_s seconds before that
           clip's validation window
    val    the dense validation frames (last share of each training clip,
           extracted by extract_frames.py into the "val" split)

Per frame
    1. Resize so the long side is scale_long_side (the run-time input scale).
    2. Cut into overlapping square tiles.
    3. Keep a label when at least min_visible of the box lies inside the tile
       and the clipped box is at least min_box_px on each side.
    4. Training keeps every tile with a vehicle and a random share of empty
       tiles (empty_train_tile_frac of the result); validation keeps all tiles.

Labels are the accepted boxes (class 0, vehicle); their distance bands are
counted per split.
Output: the next version, dataset_root/v<N>/, with images/{train,val}/*.png,
labels/{train,val}/*.txt, data.yaml (generated; Ultralytics only reads datasets
from YAML) and info.json (settings, sources, counts).

Example
    python scripts/build_dataset.py --config configs/train.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import tile_grid  # noqa: E402
from data_versions import check_source, create_next, latest, read_info, write_info  # noqa: E402


def latest_sources(cfg: dict) -> dict[str, Path]:
    src = {"frames": latest(cfg["frames_root"]), "labels": latest(cfg["labels_root"]),
           "distances": latest(cfg["distances_root"])}
    check_source(src["labels"], "frames", src["frames"])
    check_source(src["distances"], "labels", src["labels"])
    if not read_info(src["distances"])["params"]["accepted_only"]:
        sys.exit(f"{src['distances'].as_posix()} covers all boxes; build_dataset needs accepted_only distances")
    return src


def split_frames(cfg: dict, frames_dir: Path) -> dict[str, list[dict]]:
    with open(frames_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["path"] and r["clip"] in cfg["train_clips"]]
    out = {"train": [], "val": []}
    for clip in cfg["train_clips"]:
        val = [r for r in rows if r["clip"] == clip and r["path"].startswith("val/")]
        if not val:
            sys.exit(f"No validation frames for {clip}; run extract_frames.py with val_fraction > 0")
        val_start_ms = min(float(r["pts_ms"]) for r in val)
        cutoff_ms = val_start_ms - cfg["val_gap_s"] * 1000
        train = sorted((r for r in rows if r["clip"] == clip and r["path"].startswith("train/")),
                       key=lambda r: float(r["pts_ms"]))
        dt_s = float(np.median(np.diff([float(r["pts_ms"]) for r in train]))) / 1000 if len(train) > 1 else 1.0
        step = max(1, round(1 / (cfg["train_fps"] * dt_s)))
        out["train"] += [r for r in train[::step] if float(r["pts_ms"]) < cutoff_ms]
        out["val"] += val
    return out


def load_boxes(cfg: dict, src: dict[str, Path]) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Accepted boxes per frame path, with the distance band of each."""
    boxes = {}
    for clip in cfg["train_clips"]:
        labels = json.loads((src["labels"] / f"{clip}.json").read_text(encoding="utf-8"))["frames"]
        dists = json.loads((src["distances"] / f"{clip}.json").read_text(encoding="utf-8"))["frames"]
        for path, bs in labels.items():
            b = np.array([x[:4] for x in bs if x[6]], dtype=np.float32).reshape(-1, 4)
            bands = [d[6] for d in dists[path]]
            if len(bands) != len(b):
                sys.exit(f"{path}: {len(b)} accepted boxes but {len(bands)} distances")
            boxes[path] = (b, bands)
    return boxes


def tile_labels(boxes: np.ndarray, tile: tuple, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """YOLO-format rows (cx, cy, w, h normalised to the tile) for boxes kept in a tile, and the kept mask."""
    x0, y0, x1, y1 = tile
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=bool)
    c = boxes.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(x0, x1)
    c[:, [1, 3]] = c[:, [1, 3]].clip(y0, y1)
    cw, ch = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = (cw * ch >= cfg["min_visible"] * area) & (cw >= cfg["min_box_px"]) & (ch >= cfg["min_box_px"])
    c, cw, ch = c[keep], cw[keep], ch[keep]
    tw, th = x1 - x0, y1 - y0
    rows = np.stack([(c[:, 0] - x0 + cw / 2) / tw, (c[:, 1] - y0 + ch / 2) / th, cw / tw, ch / th], 1)
    return rows, keep


def build(cfg: dict) -> Path:
    src = latest_sources(cfg)
    rng = random.Random(cfg["seed"])
    frames = split_frames(cfg, src["frames"])
    boxes = load_boxes(cfg, src)
    out = create_next(cfg["dataset_root"])
    t = cfg["tile"]
    stats = {}
    for split, rows in frames.items():
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        full, empty = [], []
        for r in rows:
            if r["path"] not in boxes:
                sys.exit(f"No labels for {r['path']}; run autolabel.py on it")
            img = cv2.imread(str(src["frames"] / r["path"]), cv2.IMREAD_COLOR)
            s = cfg["scale_long_side"] / max(img.shape[:2])
            if s != 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            b, bands = boxes[r["path"]]
            h, w = img.shape[:2]
            for i, tile in enumerate(tile_grid(w, h, t["size"], t["overlap"])):
                lab, keep = tile_labels(b * s, tile, cfg)
                item = (f"{Path(r['path']).stem}_t{i:02d}", img[tile[1]:tile[3], tile[0]:tile[2]], lab,
                        [bands[j] for j in np.flatnonzero(keep)])
                (full if len(lab) else empty).append(item)
        if split == "train":
            frac = cfg["empty_train_tile_frac"]
            n_empty = min(len(empty), round(frac / (1 - frac) * len(full)))
            empty = rng.sample(empty, n_empty)
        for name, crop, lab, _ in full + empty:
            cv2.imwrite(str(out / "images" / split / f"{name}.png"), crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            (out / "labels" / split / f"{name}.txt").write_text(
                "".join(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in lab), encoding="utf-8")
        by_band = Counter(band for *_, tile_bands in full for band in tile_bands)
        stats[split] = {"frames": len(rows), "tiles": len(full) + len(empty), "empty_tiles": len(empty),
                        "boxes": sum(by_band.values()), "boxes_by_band": dict(sorted(by_band.items()))}
        print(f"[{split}] frames {len(rows)}  tiles {stats[split]['tiles']} (empty {len(empty)})  "
              f"boxes {stats[split]['boxes']} " + str(stats[split]["boxes_by_band"]))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n",
        encoding="utf-8")
    write_info(out, src, {k: v for k, v in cfg.items() if not k.endswith("_root")}, stats=stats)
    return out / "data.yaml"


def latest_or_build(cfg: dict, rebuild: bool = False) -> Path:
    """data.yaml of the latest dataset if it matches the latest sources and these settings, else of a new build."""
    current = latest(cfg["dataset_root"], required=False)
    if current is not None and not rebuild:
        info = read_info(current)
        sources = {k: v.name for k, v in latest_sources(cfg).items()}
        params = {k: v for k, v in cfg.items() if not k.endswith("_root")}
        if info["sources"] == sources and info["params"] == params:
            print(f"Using dataset {current.as_posix()}")
            return current / "data.yaml"
    return build(cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/train.json"))
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    print(f"Built {build(cfg['dataset'])}")


if __name__ == "__main__":
    main()
