#!/usr/bin/env python
"""Augment MP4 video clips: crop, flip, rotate, hue/saturation/brightness.

Every frame of the clip gets the same operations, always in this order:
crop -> flip -> rotate -> color.

    crop        rectangle given by two opposite (diagonal) corners, in pixels
                or as fractions of the frame size; corners can be in any order
    flip        h (left-right), v (up-down) or hv (both)
    rotate      degrees, counter-clockwise; multiples of 90 are lossless,
                other angles enlarge the canvas and fill corners with black
    hue         shift in degrees (-180..180)
    saturation  multiplier (1.0 = unchanged)
    brightness  multiplier (1.0 = unchanged)

Output clips keep the input's frame rate and frame count and are written as
near-lossless H.264 MP4 through ffmpeg (odd sizes get a 1 px black pad,
because H.264 needs even width and height).

Operations come from named presets in the config, from the command line
(saved under the name "custom"), or both. Each preset writes
out_dir/<preset>/<clip>.mp4, or a single preset writes to --output.

Eval clips are refused: augmentation is for training data only.

Examples
    python scripts/augment.py --list-presets
    python scripts/augment.py --input videos/train_4.mp4 --preset rot90 mirror
    python scripts/augment.py --input videos/train_3.mp4 --preset overcast
    python scripts/augment.py --input videos/train_2.mp4 \\
        --crop 0 1080 1920 2160 --flip h --hue 10 --saturation 1.2 --brightness 0.9
    python scripts/augment.py --input videos/train_1.mp4 \\
        --crop 0.25 0.25 0.75 0.75 --crop-rel --rotate 30
    python scripts/augment.py --input videos/train_1.mp4 --output videos/eval2.mp4 \\
        --crop 0.5 0.5 1 1 --crop-rel --flip h --hue -4 --saturation 1.1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

OP_KEYS = {"crop", "flip", "rotate", "hue", "saturation", "brightness"}
FLIP_CODES = {"h": 1, "v": 0, "hv": -1}


# --------------------------------------------------------------------------- #
# Operations
# --------------------------------------------------------------------------- #
def crop(img: np.ndarray, p1: list[float], p2: list[float], units: str) -> np.ndarray:
    h, w = img.shape[:2]
    (x1, y1), (x2, y2) = p1, p2
    if units == "rel":
        x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h
    xa, xb = sorted((x1, x2))
    ya, yb = sorted((y1, y2))
    xa, ya = max(0, round(xa)), max(0, round(ya))
    xb, yb = min(w, round(xb)), min(h, round(yb))
    if xb - xa < 2 or yb - ya < 2:
        raise ValueError(f"Crop {p1} {p2} ({units}) is empty for a {w}x{h} frame")
    return img[ya:yb, xa:xb]


def flip(img: np.ndarray, mode: str) -> np.ndarray:
    return cv2.flip(img, FLIP_CODES[mode])


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    a = angle % 360
    if a == 0:
        return img
    if a % 90 == 0:
        return np.ascontiguousarray(np.rot90(img, k=int(a // 90)))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def color(img: np.ndarray, hue: float, saturation: float, brightness: float) -> np.ndarray:
    if hue == 0 and saturation == 1 and brightness == 1:
        return img  # skip the HSV round trip, which is slightly lossy
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    base = np.arange(256, dtype=np.float32)
    lut_h = ((base + round(hue / 2)) % 180).astype(np.uint8)  # OpenCV hue is 0..179 (2 deg steps)
    lut_s = np.clip(base * saturation, 0, 255).astype(np.uint8)
    lut_v = np.clip(base * brightness, 0, 255).astype(np.uint8)
    h, s, v = cv2.split(hsv)
    hsv = cv2.merge((cv2.LUT(h, lut_h), cv2.LUT(s, lut_s), cv2.LUT(v, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_ops(img: np.ndarray, ops: dict) -> np.ndarray:
    if "crop" in ops:
        c = ops["crop"]
        img = crop(img, c["p1"], c["p2"], c.get("units", "px"))
    if "flip" in ops:
        img = flip(img, ops["flip"])
    if "rotate" in ops:
        img = rotate(img, float(ops["rotate"]))
    return color(img, float(ops.get("hue", 0)), float(ops.get("saturation", 1)),
                 float(ops.get("brightness", 1)))


def validate_ops(name: str, ops: dict) -> None:
    unknown = set(ops) - OP_KEYS
    if unknown:
        sys.exit(f"Preset '{name}': unknown operations {sorted(unknown)}; allowed {sorted(OP_KEYS)}")
    if "flip" in ops and ops["flip"] not in FLIP_CODES:
        sys.exit(f"Preset '{name}': flip must be one of {sorted(FLIP_CODES)}")
    if "crop" in ops:
        c = ops["crop"]
        if c.get("units", "px") not in ("px", "rel") or len(c.get("p1", [])) != 2 \
                or len(c.get("p2", [])) != 2:
            sys.exit(f"Preset '{name}': crop needs p1 [x, y], p2 [x, y] and units px|rel")
    for key in ("saturation", "brightness"):
        if key in ops and float(ops[key]) < 0:
            sys.exit(f"Preset '{name}': {key} must be >= 0")


# --------------------------------------------------------------------------- #
# Video
# --------------------------------------------------------------------------- #
def augment_video(path: Path, ops: dict, out_path: Path, crf: int) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"No frames in {path}")
    out = apply_ops(frame, ops)
    h, w = out.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 4:2:0 needs even sizes
         "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(out_path)],
        stdin=subprocess.PIPE,
    )
    while ok:
        ffmpeg.stdin.write(out.tobytes())
        ok, frame = cap.read()
        if ok:
            out = apply_ops(frame, ops)
    cap.release()
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        sys.exit(f"ffmpeg failed writing {out_path}")


def is_eval(path: Path) -> bool:
    return "eval" in path.parts or path.stem == "eval" or path.stem.startswith("eval_")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=Path("configs/augment.json"))
    p.add_argument("--input", type=Path, help="MP4 clip")
    p.add_argument("--out-dir", dest="out_dir", type=Path)
    p.add_argument("--preset", nargs="+", default=[], help="preset names from the config")
    p.add_argument("--list-presets", action="store_true")
    p.add_argument("--crop", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                   help="two opposite corners of the crop rectangle")
    p.add_argument("--crop-rel", action="store_true",
                   help="crop corners are fractions of width/height instead of pixels")
    p.add_argument("--flip", choices=sorted(FLIP_CODES))
    p.add_argument("--rotate", type=float, help="degrees, counter-clockwise")
    p.add_argument("--hue", type=float, help="shift in degrees")
    p.add_argument("--saturation", type=float, help="multiplier")
    p.add_argument("--brightness", type=float, help="multiplier")
    p.add_argument("--output", type=Path,
                   help="exact output .mp4 path; only with a single preset or custom")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    presets: dict = cfg["presets"]

    if args.list_presets:
        for name, ops in presets.items():
            print(f"{name:14s} {json.dumps(ops)}")
        return

    jobs: dict[str, dict] = {}
    for name in args.preset:
        if name not in presets:
            sys.exit(f"Unknown preset '{name}'. Available: {', '.join(presets)}")
        jobs[name] = presets[name]
    custom = {k: v for k, v in (("flip", args.flip), ("rotate", args.rotate), ("hue", args.hue),
                                ("saturation", args.saturation),
                                ("brightness", args.brightness)) if v is not None}
    if args.crop:
        custom["crop"] = {"p1": args.crop[:2], "p2": args.crop[2:],
                          "units": "rel" if args.crop_rel else "px"}
    if custom:
        jobs["custom"] = custom
    if not jobs:
        sys.exit("Nothing to do: give --preset and/or operation flags (see --help)")
    for name, ops in jobs.items():
        validate_ops(name, ops)

    src = args.input
    if src is None or not src.is_file():
        sys.exit(f"Input clip not found: {src}")
    if src.suffix.lower() != ".mp4":
        sys.exit(f"Only .mp4 clips are supported: {src}")
    if is_eval(src):
        sys.exit(f"Refusing to augment eval data: {src}")
    out_root = args.out_dir or Path(cfg["out_dir"])
    if args.output and (len(jobs) != 1 or args.output.suffix.lower() != ".mp4"):
        sys.exit("--output needs exactly one preset or custom set, and a .mp4 path")

    for name, ops in jobs.items():
        out_path = args.output or out_root / name / f"{src.stem}.mp4"
        if out_path.exists() and not args.overwrite:
            sys.exit(f"{out_path} exists (use --overwrite)")
        try:
            augment_video(src, ops, out_path, int(cfg["video_crf"]))
        except ValueError as e:
            sys.exit(f"Preset '{name}': {e}")
        print(f"[done] {name:14s} -> {out_path}")


if __name__ == "__main__":
    main()
