#!/usr/bin/env python
"""Auto-label vehicles with two models and fuse their boxes.

Models
    RT-DETR-X  Ultralytics, COCO weights; car, motorcycle, bus, truck -> vehicle
    OWLv2      transformers, open vocabulary; text prompts such as "car", "truck"

Per frame
    1. Optionally upscale (per clip), so small distant cars get more pixels.
    2. Cut into overlapping square tiles, plus one pass on the whole frame for
       large near vehicles.
    3. Run both models on every tile. Drop boxes that touch an inner tile edge
       (the overlapping neighbour tile sees that vehicle whole), then map boxes
       back to native frame pixels.
    4. Merge each model's boxes across tiles: a box is suppressed when it
       overlaps a higher-scoring box (IoU) or lies mostly inside it (IoS).
    5. Fuse the two models with Weighted Boxes Fusion and record which models
       found each fused box.
    6. Decide: a box is accepted as a label when both models found it, or its
       fused score is at least accept.min_score. Other boxes are kept as
       review candidates (accepted = 0), not dropped.

Input: the latest frames version, frames_root/v<N>.
Output: the next labels version, labels_root/v<M>/, with info.json (settings,
source frames version, counts) and one JSON per clip, <clip>.json
    {"frames": {"<frame path>": [[x1, y1, x2, y2, score, models, accepted], ...]}}
Frame paths are relative to the frames version folder. Coordinates are native
frame pixels; models is "rtdetr+owlv2", "rtdetr" or "owlv2"; accepted is 1 or
0. A frame with no detections has an empty list.
Carry-over: the latest labels version written by autolabel.py with the same
settings (refined versions from refine_labels.py are skipped) is reused.
Made from the same frames version, the new version starts as its copy, so a
partial run (--clips, --frames, --limit) updates only the frames it labels.
Made from another frames version, frames whose PNG is byte-identical there
keep their labels and only new or changed frames are labeled.

Examples
    python scripts/autolabel.py --clips train_2 --limit 5
    python scripts/autolabel.py --frames train/train_4/train_4_f000375.png
    python scripts/autolabel.py --clips train_1 train_2 train_3 train_4
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ensemble_boxes import weighted_boxes_fusion
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_versions import all_versions, create_next, latest, read_info, write_info  # noqa: E402


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class RTDETRLabeler:
    name = "rtdetr"

    def __init__(self, c: dict, device: str, half: bool):
        from ultralytics import RTDETR

        weights = Path(c["weights"])
        weights.parent.mkdir(parents=True, exist_ok=True)
        self.model = RTDETR(str(weights))
        self.c, self.device, self.half = c, device, half

    def __call__(self, images: list[np.ndarray], imgsz: int) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for i in range(0, len(images), self.c["batch"]):
            res = self.model.predict(images[i:i + self.c["batch"]], imgsz=imgsz,
                                     conf=self.c["conf"], classes=self.c["classes"],
                                     device=self.device, quantize=16 if self.half else 32,
                                     verbose=False)
            out += [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in res]
        return out


class OWLv2Labeler:
    name = "owlv2"

    def __init__(self, c: dict, device: str, half: bool):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.proc = Owlv2Processor.from_pretrained(c["model"])
        self.dtype = torch.float16 if half else torch.float32
        self.model = Owlv2ForObjectDetection.from_pretrained(c["model"], dtype=self.dtype)
        self.model.to(device).eval()
        text = self.proc(text=[c["prompts"]], return_tensors="pt")
        self.ids = text["input_ids"].to(device)
        self.mask = text["attention_mask"].to(device)
        self.c, self.device = c, device

    @torch.inference_mode()
    def __call__(self, images: list[np.ndarray], imgsz: int) -> list[tuple[np.ndarray, np.ndarray]]:
        # imgsz is fixed by OWLv2 (960); boxes come back relative to the input
        # padded to a square at the bottom/right, so scale by its longer side.
        out = []
        for i in range(0, len(images), self.c["batch"]):
            chunk = images[i:i + self.c["batch"]]
            rgb = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in chunk]
            pix = self.proc(images=rgb, return_tensors="pt")["pixel_values"]
            n = len(chunk)
            res = self.model(input_ids=self.ids.repeat(n, 1), attention_mask=self.mask.repeat(n, 1),
                             pixel_values=pix.to(self.device, self.dtype))
            scores = res.logits.sigmoid().max(-1).values.float().cpu().numpy()
            boxes = res.pred_boxes.float().cpu().numpy()
            for im, sc, bx in zip(chunk, scores, boxes):
                keep = sc >= self.c["conf"]
                side = max(im.shape[:2])
                cx, cy, w, h = (bx[keep] * side).T
                out.append((np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), sc[keep]))
        return out


# --------------------------------------------------------------------------- #
# Tiling and per-model merging
# --------------------------------------------------------------------------- #
def tile_grid(w: int, h: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        n = math.ceil((length - size) / (size * (1 - overlap))) + 1
        return [round(v) for v in np.linspace(0, length - size, n)]
    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]


def inner_edge_mask(b: np.ndarray, tile: tuple, w: int, h: int, margin: float) -> np.ndarray:
    x0, y0, x1, y1 = tile
    tw, th = x1 - x0, y1 - y0
    cut = ((b[:, 0] <= margin) & (x0 > 0)) | ((b[:, 1] <= margin) & (y0 > 0)) \
        | ((b[:, 2] >= tw - margin) & (x1 < w)) | ((b[:, 3] >= th - margin) & (y1 < h))
    return ~cut


def suppress(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, ios_thr: float) -> np.ndarray:
    """Greedy suppression by IoU or intersection-over-smaller-box; returns kept indices."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-scores)
    b = boxes[order]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iw = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    iou = inter / (area[:, None] + area[None, :] - inter + 1e-9)
    ios = inter / (np.minimum(area[:, None], area[None, :]) + 1e-9)
    overlap = (iou > iou_thr) | (ios > ios_thr)
    dead = np.zeros(len(b), dtype=bool)
    keep = []
    for i in range(len(b)):
        if dead[i]:
            continue
        keep.append(i)
        dead |= overlap[i]
    return order[np.array(keep)]


def detect_frame(model, img: np.ndarray, upscale: float, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """One model on one frame: tiles (on the upscaled frame) + full-frame pass."""
    t, m = cfg["tile"], cfg["merge"]
    h, w = img.shape[:2]
    big = img if upscale == 1 else cv2.resize(img, (round(w * upscale), round(h * upscale)),
                                              interpolation=cv2.INTER_CUBIC)
    bh, bw = big.shape[:2]
    tiles = tile_grid(bw, bh, t["size"], t["overlap"])
    crops = [big[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles]
    boxes, scores = [], []
    for tile, (b, s) in zip(tiles, model(crops, t["size"])):
        keep = inner_edge_mask(b, tile, bw, bh, m["edge_margin"])
        boxes.append((b[keep] + np.array(tile[:2] * 2)) / upscale)
        scores.append(s[keep])
    if t["full_frame"]:
        b, s = model([img], t["size"])[0]
        boxes.append(b)
        scores.append(s)
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    bw_, bh_ = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ok = (np.minimum(bw_, bh_) >= m["min_size_px"]) & (bw_ * bh_ <= m["max_area_frac"] * w * h)
    boxes, scores = boxes[ok], scores[ok]
    keep = suppress(boxes, scores, m["iou"], m["ios"])
    return boxes[keep], scores[keep]


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def fuse(per_model: dict[str, tuple[np.ndarray, np.ndarray]], w: int, h: int, f: dict,
         min_score: float) -> list[list]:
    names = list(per_model)
    norm = np.array([w, h, w, h], dtype=np.float32)
    boxes = [np.clip(per_model[n][0] / norm, 0, 1).tolist() for n in names]
    scores = [per_model[n][1].tolist() for n in names]
    labels = [[0] * len(s) for s in scores]
    if not any(scores):
        return []
    fb, fs, _ = weighted_boxes_fusion(boxes, scores, labels, weights=[f["weights"][n] for n in names],
                                      iou_thr=f["iou"], skip_box_thr=0.0, conf_type=f["conf_type"])
    fb = fb * norm
    found = []
    for n in names:
        mb = per_model[n][0]
        if len(mb) == 0 or len(fb) == 0:
            found.append(np.zeros(len(fb), dtype=bool))
        else:
            found.append(box_iou(torch.from_numpy(fb).float(), torch.from_numpy(mb).float())
                         .max(1).values.numpy() >= f["iou"])
    out = []
    for i, (b, s) in enumerate(zip(fb, fs)):
        hits = [n for n, fnd in zip(names, found) if fnd[i]] or names
        accepted = int(len(hits) == len(names) or s >= min_score)
        out.append([*(round(float(v), 1) for v in b), round(float(s), 4), "+".join(hits), accepted])
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/autolabel.json"))
    p.add_argument("--clips", nargs="+", help="clips to label (default: all in the manifest)")
    p.add_argument("--frames", nargs="+", help="frame paths relative to the frames version folder")
    p.add_argument("--limit", type=int, help="label only N evenly spaced frames per clip")
    return p.parse_args()


def select_frames(frames_dir: Path, args: argparse.Namespace) -> dict[str, list[str]]:
    with open(frames_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["path"]]
    by_clip: dict[str, list[str]] = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(r["path"])
    if args.frames:
        wanted = set(args.frames)
        by_clip = {c: [p for p in ps if p in wanted] for c, ps in by_clip.items()}
        missing = wanted - {p for ps in by_clip.values() for p in ps}
        if missing:
            sys.exit(f"Frames not in the manifest: {sorted(missing)}")
    if args.clips:
        unknown = set(args.clips) - set(by_clip)
        if unknown:
            sys.exit(f"Clips not in the manifest: {sorted(unknown)}")
        by_clip = {c: by_clip[c] for c in args.clips}
    if args.limit:
        by_clip = {c: [ps[round(i)] for i in np.linspace(0, len(ps) - 1, min(args.limit, len(ps)))]
                   for c, ps in by_clip.items()}
    return {c: ps for c, ps in by_clip.items() if ps}


def previous_autolabels(labels_root: str, params: dict) -> Path | None:
    """The latest finished labels version written by autolabel.py with these settings."""
    for v in reversed(all_versions(labels_root)):
        if (v / "info.json").exists():
            info = read_info(v)
            if "labels" not in info["sources"]:  # refined versions name the labels they came from
                return v if info["params"] == params else None
    return None


def same_file(a: Path, b: Path) -> bool:
    return a.is_file() and b.is_file() and (os.path.samefile(a, b) or filecmp.cmp(a, b, shallow=False))


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    frames_dir = latest(cfg["frames_root"])
    jobs = select_frames(frames_dir, args)
    if not jobs:
        sys.exit("No frames selected")
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA is not available")

    params = {k: v for k, v in cfg.items() if not k.endswith("_root")}
    prev = previous_autolabels(cfg["labels_root"], params)
    results, carried = {}, 0
    if prev is not None:
        prev_results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in prev.glob("*.json")
                        if p.name != "info.json"}
        prev_frames = Path(cfg["frames_root"]) / read_info(prev)["sources"]["frames"]
        if prev_frames.name == frames_dir.name:
            results = prev_results
        else:
            for clip, paths in jobs.items():
                old = prev_results.get(clip, {"frames": {}})["frames"]
                same = {p: old[p] for p in paths if p in old and same_file(prev_frames / p, frames_dir / p)}
                results[clip] = {"frames": same}
                carried += len(same)
            jobs = {c: [p for p in ps if p not in results[c]["frames"]] for c, ps in jobs.items()}
    out_dir = create_next(cfg["labels_root"])
    print(f"Frames {frames_dir.as_posix()} -> {out_dir.as_posix()}, starting from "
          f"{'labels ' + prev.name if prev else 'no labels'}"
          f"{f' ({carried} identical frames carried over)' if carried else ''}; "
          f"{sum(map(len, jobs.values()))} frames to label. Loading models ...")
    models = [RTDETRLabeler(cfg["rtdetr"], cfg["device"], cfg["half"]),
              OWLv2Labeler(cfg["owlv2"], cfg["device"], cfg["half"])]

    for clip, paths in jobs.items():
        upscale = float(cfg["upscale"].get(clip, 1.0))
        result = results.setdefault(clip, {"frames": {}})
        for path in paths:
            t0 = time.time()
            img = cv2.imread(str(frames_dir / path), cv2.IMREAD_COLOR)
            if img is None:
                sys.exit(f"Could not read {frames_dir / path}")
            per_model = {m.name: detect_frame(m, img, upscale, cfg) for m in models}
            fused = fuse(per_model, img.shape[1], img.shape[0], cfg["fusion"],
                         cfg["accept"]["min_score"])
            result["frames"][path] = fused
            both = sum(1 for b in fused if "+" in b[5])
            accepted = sum(b[6] for b in fused)
            print(f"[{clip}] {Path(path).name}: " +
                  "  ".join(f"{n} {len(per_model[n][0])}" for n in per_model) +
                  f"  -> fused {len(fused)} (both {both}), accepted {accepted}"
                  f"  {time.time() - t0:.1f} s")
        result["frames"] = dict(sorted(result["frames"].items()))
        (out_dir / f"{clip}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    stats = {}
    for clip, result in sorted(results.items()):
        if clip not in jobs:
            (out_dir / f"{clip}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        boxes = [b for bs in result["frames"].values() for b in bs]
        stats[clip] = {"frames": len(result["frames"]), "boxes": len(boxes), "accepted": sum(b[6] for b in boxes)}
    sources = {"frames": frames_dir, **({"carried_from": prev} if prev else {})}
    write_info(out_dir, sources, params, stats=stats, carried_frames=carried)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
