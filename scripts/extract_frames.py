#!/usr/bin/env python
"""Extract frames from the training and eval videos.

Training clips are sampled sparsely (default 2 fps) and near-duplicate frames
are dropped, because neighbouring frames add little and cost review time.
Eval clips are sampled densely (default 10 fps) and never deduplicated,
because time to first detection and false alarms per minute need an even,
known frame rate.

Frames are saved as lossless PNG at native resolution, so small distant
vehicles keep their edges (the video is already H.264-compressed; JPEG would
compress it a second time). Every candidate frame is written to a
manifest with its source frame index and timestamp; frames dropped as
duplicates have an empty path.

Parameter precedence: built-in defaults < --config JSON < command line.

Examples
    python scripts/extract_frames.py --config configs/extract.json
    python scripts/extract_frames.py --train-fps 1 --eval-fps 0
    python scripts/extract_frames.py --clips train_2 --overwrite
    python scripts/extract_frames.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

DEFAULTS: dict = {
    "videos_dir": "videos",
    "out_dir": "data/frames",
    "train_clips": ["train_1", "train_2", "train_3", "train_4"],
    "eval_clips": ["eval"],
    "clips": None,             # optional subset of the clips above to process
    "train_fps": 2.0,          # 0 = every frame
    "eval_fps": 10.0,          # 0 = every frame
    "png_compression": 3,      # 0 (fast, big) .. 9 (slow, small); lossless either way
    "dedup_thresh": 0.1,       # % of pixels changed vs last kept frame below which a
                               # training frame is a duplicate; 0 = off
    "dedup_pixel_delta": 25,   # grey-level change (0-255) that counts a pixel as changed
    "dedup_width": 480,        # width the dedup comparison runs at
    "workers": 4,              # parallel image writers
    "overwrite": False,
    "dry_run": False,
}

MANIFEST_FIELDS = [
    "clip", "frame_idx", "pts_ms", "dedup_changed_pct", "path", "width", "height",
]


def parse_args() -> dict:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, help="JSON file with any of the keys below")
    p.add_argument("--videos-dir", dest="videos_dir")
    p.add_argument("--out-dir", dest="out_dir")
    p.add_argument("--train-clips", dest="train_clips", nargs="+")
    p.add_argument("--eval-clips", dest="eval_clips", nargs="+")
    p.add_argument("--clips", nargs="+", help="process only these clips")
    p.add_argument("--train-fps", dest="train_fps", type=float)
    p.add_argument("--eval-fps", dest="eval_fps", type=float)
    p.add_argument("--png-compression", dest="png_compression", type=int)
    p.add_argument("--dedup-thresh", dest="dedup_thresh", type=float)
    p.add_argument("--dedup-pixel-delta", dest="dedup_pixel_delta", type=float)
    p.add_argument("--dedup-width", dest="dedup_width", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--overwrite", action="store_true", default=None)
    p.add_argument("--dry-run", dest="dry_run", action="store_true", default=None)
    args = vars(p.parse_args())

    cfg = dict(DEFAULTS)
    config_path = args.pop("config")
    if config_path:
        with open(config_path, encoding="utf-8") as fh:
            file_cfg = json.load(fh)
        unknown = set(file_cfg) - set(DEFAULTS)
        if unknown:
            sys.exit(f"Unknown keys in {config_path}: {sorted(unknown)}")
        cfg.update(file_cfg)
    cfg.update({k: v for k, v in args.items() if v is not None})

    overlap = set(cfg["train_clips"]) & set(cfg["eval_clips"])
    if overlap:
        sys.exit(f"Clips listed as both train and eval: {sorted(overlap)}")
    if cfg["clips"]:
        missing = set(cfg["clips"]) - set(cfg["train_clips"]) - set(cfg["eval_clips"])
        if missing:
            sys.exit(f"--clips not in train_clips or eval_clips: {sorted(missing)}")
    if cfg["png_compression"] not in range(10):
        sys.exit("--png-compression must be 0..9")
    return cfg


class Sampler:
    """Picks the source frame nearest to each target time k / target_fps."""

    def __init__(self, src_fps: float, target_fps: float):
        self.every = target_fps <= 0 or target_fps >= src_fps
        self.step = 1.0 if self.every else src_fps / target_fps
        self.k = 0

    def select(self, idx: int) -> bool:
        if self.every:
            return True
        while round(self.k * self.step) < idx:
            self.k += 1
        if round(self.k * self.step) == idx:
            self.k += 1
            return True
        return False


def dedup_thumb(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (width, max(1, round(h * width / w))),
                       interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(grey, (3, 3), 0).astype(np.float32)


def write_png(path: Path, frame: np.ndarray, params: list[int]) -> None:
    ok, buf = cv2.imencode(".png", frame, params)  # imencode + write_bytes handles any path
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.write_bytes(buf.tobytes())


def extract_clip(clip: str, split: str, cfg: dict, out_root: Path,
                 pool: ThreadPoolExecutor) -> dict | None:
    """Extract one clip; returns its info for extract_info.json, None if skipped."""
    video = Path(cfg["videos_dir"]) / f"{clip}.mp4"
    if not video.exists():
        sys.exit(f"Missing video: {video}")
    target_fps = cfg["train_fps"] if split == "train" else cfg["eval_fps"]
    dedup_on = split == "train" and cfg["dedup_thresh"] > 0
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, int(cfg["png_compression"])]

    clip_dir = out_root / split / clip
    if not cfg["dry_run"]:
        if clip_dir.exists():
            if not cfg["overwrite"]:
                print(f"[skip] {clip}: {clip_dir} exists (use --overwrite to redo)")
                return None
            shutil.rmtree(clip_dir)
        clip_dir.mkdir(parents=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    sampler = Sampler(src_fps, target_fps)

    rows: list[dict] = []
    pending: list[Future] = []
    last_thumb: np.ndarray | None = None
    idx = -1
    while cap.grab():
        idx += 1
        if not sampler.select(idx):
            continue
        pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ok, frame = cap.retrieve()
        if not ok:
            print(f"[warn] {clip}: could not decode frame {idx}")
            continue

        # Duplicate check against the last KEPT frame (not the previous candidate),
        # so slow drift cannot chain-drop a whole stretch of video.
        # Whole-frame mean difference is mostly compression noise on static shots;
        # the share of strongly changed pixels tracks moving vehicles instead.
        changed = None
        keep = True
        if dedup_on:
            thumb = dedup_thumb(frame, cfg["dedup_width"])
            if last_thumb is not None:
                diff = np.abs(thumb - last_thumb)
                changed = float((diff > cfg["dedup_pixel_delta"]).mean() * 100)
                keep = changed >= cfg["dedup_thresh"]
            if keep:
                last_thumb = thumb

        rel = Path(split) / clip / f"{clip}_f{idx:06d}.png"
        h, w = frame.shape[:2]
        rows.append({  # dropped duplicates stay listed with an empty path
            "clip": clip, "frame_idx": idx, "pts_ms": f"{pts_ms:.1f}",
            "dedup_changed_pct": "" if changed is None else f"{changed:.3f}",
            "path": rel.as_posix() if keep else "", "width": w, "height": h,
        })
        if keep and not cfg["dry_run"]:
            pending.append(pool.submit(write_png, out_root / rel, frame, png_params))
            if len(pending) >= 2 * cfg["workers"]:  # cap memory: 4K frames are ~25 MB
                pending.pop(0).result()
    cap.release()
    for fut in pending:
        fut.result()

    if not cfg["dry_run"]:
        with open(clip_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            wr.writeheader()
            wr.writerows(rows)

    kept = sum(1 for r in rows if r["path"])
    print(f"[done] {split:5s} {clip:8s} {src_fps:.3f} fps -> {target_fps or 'all'} fps | "
          f"candidates {len(rows):4d}  kept {kept:4d}  dedup-dropped {len(rows) - kept:3d}")
    return {"src_fps": round(src_fps, 4),
            "sampled_fps": round(src_fps if sampler.every else target_fps, 4)}


def rebuild_manifest(out_root: Path) -> int:
    """Merge every per-clip manifest into out_dir/manifest.csv."""
    rows = []
    for path in sorted(out_root.glob("*/*/manifest.csv")):
        with open(path, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return sum(1 for r in rows if r["path"])


def save_run_info(out_root: Path, cfg: dict, clips: dict) -> None:
    """Settings of the last run plus fps per clip, kept across partial reruns."""
    info_path = out_root / "extract_info.json"
    info = {"clips": {}}
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
    info["clips"].update(clips)
    info["params"] = {k: v for k, v in cfg.items() if k not in ("overwrite", "dry_run")}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    cfg = parse_args()
    out_root = Path(cfg["out_dir"])
    jobs = [(c, "train") for c in cfg["train_clips"]] + [(c, "eval") for c in cfg["eval_clips"]]
    if cfg["clips"]:
        jobs = [j for j in jobs if j[0] in cfg["clips"]]

    print(f"Output: {out_root.resolve()}  "
          f"train {cfg['train_fps']} fps (dedup {cfg['dedup_thresh']})  "
          f"eval {cfg['eval_fps']} fps  {'DRY RUN' if cfg['dry_run'] else ''}")
    clips = {}
    with ThreadPoolExecutor(max_workers=max(1, cfg["workers"])) as pool:
        for clip, split in jobs:
            info = extract_clip(clip, split, cfg, out_root, pool)
            if info is not None:
                clips[clip] = info

    if cfg["dry_run"]:
        print("Dry run: nothing written.")
        return
    total = rebuild_manifest(out_root)
    save_run_info(out_root, cfg, clips)
    print(f"Manifest: {out_root / 'manifest.csv'} ({total} kept frames across all clips)")


if __name__ == "__main__":
    main()
