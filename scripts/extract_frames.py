#!/usr/bin/env python
"""Extract frames from the training and eval videos.

Training clips are sampled at train_fps (default 2 fps) and near-duplicate
frames can be dropped (dedup_thresh). configs/extract.json samples them
densely (10 fps, no dedup) so refine_labels.py can correct their labels over
time; build_dataset.py then keeps every Nth frame for training.
Eval clips are sampled densely (default 10 fps) and never deduplicated,
because time to first detection and false alarms per minute need an even,
known frame rate.

Start offset: start_offset skips the first N source frames of every clip
(frames are still numbered from the start of the video); sampling starts at
frame N. The validation window starts at the later of N and its own start.

Clip end: clip_end_s cuts a clip at that time in seconds, e.g.
{"train_3": 13.0} drops the part where the camera tilts up to the horizon.
Nothing after it is extracted, and the validation window is the last
val_fraction of the shortened clip.

Validation: the last val_fraction of every training clip (by frame count) is
extracted densely at val_fps into the "val" split, the same way as eval
clips. The "train" split stops where that window starts; training-data
builders still leave a gap before it.

Frames are saved as lossless PNG at native resolution, so small distant
vehicles keep their edges (the video is already H.264-compressed; JPEG would
compress it a second time). Every candidate frame is written to a
manifest with its source frame index and timestamp; frames dropped as
duplicates have an empty path.

Output: every run writes the next version folder, frames_root/v<N>/
    <split>/<clip>/<clip>_f<frame>.png, <split>/<clip>/manifest.csv,
    manifest.csv (all clips) and info.json (settings, fps per clip).
With --clips, the other clips are carried over from the latest version as
hard links, so every version is complete.

Parameter precedence: built-in defaults < --config JSON < command line.

Examples
    python scripts/extract_frames.py --config configs/extract.json
    python scripts/extract_frames.py --train-fps 1 --eval-fps 0
    python scripts/extract_frames.py --clips train_2
    python scripts/extract_frames.py --clips train_1 --start-offset 150
    python scripts/extract_frames.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_versions import create_next, latest, read_info, write_info  # noqa: E402

DEFAULTS: dict = {
    "videos_dir": "videos",
    "frames_root": "data/frames",
    "train_clips": ["train_1", "train_2", "train_3", "train_4"],
    "eval_clips": ["eval"],
    "clips": None,             # optional subset of the clips above to process
    "start_offset": 0,         # skip the first N source frames of every clip
    "clip_end_s": {},          # per clip: stop at this time in seconds
    "train_fps": 2.0,          # 0 = every frame
    "eval_fps": 10.0,          # 0 = every frame
    "val_fraction": 0.15,      # last share of each training clip extracted as validation; 0 = off
    "val_fps": 10.0,           # 0 = every frame
    "png_compression": 3,     # 0 (fast, big) .. 9 (slow, small); lossless either way
    "dedup_thresh": 0.1,       # % of pixels changed vs last kept frame below which a
                               # training frame is a duplicate; 0 = off
    "dedup_pixel_delta": 25,   # grey-level change (0-255) that counts a pixel as changed
    "dedup_width": 480,        # width the dedup comparison runs at
    "workers": 4,              # parallel image writers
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
    p.add_argument("--frames-root", dest="frames_root")
    p.add_argument("--train-clips", dest="train_clips", nargs="+")
    p.add_argument("--eval-clips", dest="eval_clips", nargs="+")
    p.add_argument("--clips", nargs="+", help="process only these clips")
    p.add_argument("--start-offset", dest="start_offset", type=int,
                   help="skip the first N source frames of every clip")
    p.add_argument("--train-fps", dest="train_fps", type=float)
    p.add_argument("--eval-fps", dest="eval_fps", type=float)
    p.add_argument("--val-fraction", dest="val_fraction", type=float)
    p.add_argument("--val-fps", dest="val_fps", type=float)
    p.add_argument("--png-compression", dest="png_compression", type=int)
    p.add_argument("--dedup-thresh", dest="dedup_thresh", type=float)
    p.add_argument("--dedup-pixel-delta", dest="dedup_pixel_delta", type=float)
    p.add_argument("--dedup-width", dest="dedup_width", type=int)
    p.add_argument("--workers", type=int)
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
    bad = {c: t for c, t in cfg["clip_end_s"].items()
           if c not in cfg["train_clips"] + cfg["eval_clips"] or t <= 0}
    if bad:
        sys.exit(f"clip_end_s: unknown clips or non-positive times: {bad}")
    if cfg["start_offset"] < 0:
        sys.exit("--start-offset must be >= 0")
    if cfg["png_compression"] not in range(10):
        sys.exit("--png-compression must be 0..9")
    return cfg


class Sampler:
    """Picks the source frame nearest to each target time, from frame start_idx on."""

    def __init__(self, src_fps: float, target_fps: float, start_idx: int = 0):
        self.every = target_fps <= 0 or target_fps >= src_fps
        self.step = 1.0 if self.every else src_fps / target_fps
        self.start = start_idx
        self.k = 0

    def select(self, idx: int) -> bool:
        if idx < self.start:
            return False
        if self.every:
            return True
        while self.start + round(self.k * self.step) < idx:
            self.k += 1
        if self.start + round(self.k * self.step) == idx:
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
                 pool: ThreadPoolExecutor) -> dict:
    """Extract one clip; returns its fps info for info.json."""
    video = Path(cfg["videos_dir"]) / f"{clip}.mp4"
    if not video.exists():
        sys.exit(f"Missing video: {video}")
    target_fps = {"train": cfg["train_fps"], "eval": cfg["eval_fps"], "val": cfg["val_fps"]}[split]
    dedup_on = split == "train" and cfg["dedup_thresh"] > 0
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, int(cfg["png_compression"])]

    clip_dir = out_root / split / clip
    if not cfg["dry_run"]:
        clip_dir.mkdir(parents=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_idx = n_frames
    if clip in cfg["clip_end_s"]:
        end_idx = min(n_frames, int(round(cfg["clip_end_s"][clip] * src_fps)))
    start_idx = cfg["start_offset"]
    val_start = int(round(end_idx * (1 - cfg["val_fraction"])))
    if split == "val":
        start_idx = max(start_idx, val_start)
    elif split == "train" and cfg["val_fraction"] > 0:
        end_idx = val_start
    if start_idx >= end_idx:
        print(f"[warn] {split} {clip}: start frame {start_idx} is past the last frame ({end_idx - 1})")
    sampler = Sampler(src_fps, target_fps, start_idx)

    rows: list[dict] = []
    pending: list[Future] = []
    last_thumb: np.ndarray | None = None
    idx = -1
    while cap.grab():
        idx += 1
        if idx >= end_idx:
            break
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
    return {"src_fps": round(src_fps, 4), "sampled_fps": round(src_fps if sampler.every else target_fps, 4),
            "start_frame": start_idx, "end_frame": end_idx}


def rebuild_manifest(out_root: Path) -> int:
    """Merge every per-clip manifest into the version's manifest.csv."""
    rows = []
    for path in sorted(out_root.glob("*/*/manifest.csv")):
        with open(path, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return sum(1 for r in rows if r["path"])


def carry_over(prev: Path, out_root: Path, done: set[tuple[str, str]]) -> dict:
    """Hard-link the clips this run did not extract from the previous version."""
    clips = {}
    prev_clips = read_info(prev)["clips"]
    for clip_dir in sorted(prev.glob("*/*/")):
        split, clip = clip_dir.parent.name, clip_dir.name
        if (clip, split) in done:
            continue
        dst = out_root / split / clip
        dst.mkdir(parents=True)
        for f in clip_dir.iterdir():
            os.link(f, dst / f.name)
        key = f"val/{clip}" if split == "val" else clip
        clips[key] = {**prev_clips[key], "carried_from": prev.name}
        print(f"[carry] {split:5s} {clip:8s} from {prev.name}")
    return clips


def main() -> None:
    cfg = parse_args()
    jobs = [(c, "train") for c in cfg["train_clips"]] + [(c, "eval") for c in cfg["eval_clips"]]
    if cfg["val_fraction"] > 0:
        jobs += [(c, "val") for c in cfg["train_clips"]]
    if cfg["clips"]:
        jobs = [j for j in jobs if j[0] in cfg["clips"]]
    prev = latest(cfg["frames_root"], required=False)
    out_root = Path(cfg["frames_root"]) / "dry-run" if cfg["dry_run"] else create_next(cfg["frames_root"])

    print(f"Output: {out_root.resolve()}  "
          f"train {cfg['train_fps']} fps (dedup {cfg['dedup_thresh']})  "
          f"eval {cfg['eval_fps']} fps  start frame {cfg['start_offset']}  val last {cfg['val_fraction']:.0%} at {cfg['val_fps']} fps  "
          f"{'DRY RUN' if cfg['dry_run'] else ''}")
    clips = {}
    with ThreadPoolExecutor(max_workers=max(1, cfg["workers"])) as pool:
        for clip, split in jobs:
            clips[f"val/{clip}" if split == "val" else clip] = extract_clip(clip, split, cfg, out_root, pool)

    if cfg["dry_run"]:
        print("Dry run: nothing written.")
        return
    if cfg["clips"] and prev is not None:
        clips.update(carry_over(prev, out_root, set(jobs)))
    total = rebuild_manifest(out_root)
    write_info(out_root, {}, {k: v for k, v in cfg.items() if k != "dry_run"},
               clips=dict(sorted(clips.items())), frames=total)
    print(f"Saved {out_root} ({total} kept frames across all clips)")


if __name__ == "__main__":
    main()
