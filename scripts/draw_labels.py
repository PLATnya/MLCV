#!/usr/bin/env python
"""Draw auto-label boxes with their fused confidence on the frames.

Reads the per-clip JSON files of the latest labels version (data/labels/v<N>,
or only --clips) and the frames version they were made from, and saves one
JPEG per frame: out_dir/<frame name>_autolabel.jpg.

Box colours show which models found the box:
    green   both RT-DETR and OWLv2
    yellow  RT-DETR only
    magenta OWLv2 only
    cyan    interpolated by refine_labels.py
Each box is labelled with its fused score. --accepted-only draws just the boxes
autolabel.py accepted as labels (the final decision); otherwise review
candidates are drawn too. Frames narrower than --min-width are enlarged first,
so small boxes and their scores stay readable.

Examples
    python scripts/draw_labels.py --clips train_2 --out-dir docs
    python scripts/draw_labels.py --out-dir docs --frames train/train_2/train_2_f000720.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_versions import latest, read_info  # noqa: E402

COLORS = {"rtdetr+owlv2": (0, 200, 0), "rtdetr": (0, 210, 255), "owlv2": (255, 0, 255),
          "interp": (255, 255, 0)}
NAMES = {"rtdetr+owlv2": "both", "rtdetr": "RT-DETR only", "owlv2": "OWLv2 only", "interp": "interpolated"}


def draw(img, boxes: list, title: str, min_width: int):
    scale = max(1.0, min_width / img.shape[1])
    if scale > 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    side = max(h, w)  # portrait frames (eval) need sizes from the long side
    thick = max(1, round(side / 1600))
    fscale = max(0.4, side / 4200)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x1, y1, x2, y2, score, models, _ in sorted(boxes, key=lambda b: b[4]):
        p1 = (round(x1 * scale), round(y1 * scale))
        p2 = (round(x2 * scale), round(y2 * scale))
        col = COLORS[models]
        cv2.rectangle(img, p1, p2, col, thick)
        text = f"{score:.2f}"
        (tw, th), base = cv2.getTextSize(text, font, fscale, 1)
        ty = p1[1] - 2 if p1[1] - th - base - 2 >= 0 else p2[1] + th + 2
        cv2.rectangle(img, (p1[0], ty - th - 2), (p1[0] + tw + 2, ty + base - 1), col, -1)
        cv2.putText(img, text, (p1[0] + 1, ty - 1), font, fscale, (0, 0, 0), 1, cv2.LINE_AA)

    bar = round(44 * fscale / 0.6)
    cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
    x = 10
    fs = fscale * 1.3
    cv2.putText(img, title, (x, round(bar * 0.7)), font, fs, (255, 255, 255), 2, cv2.LINE_AA)
    x += cv2.getTextSize(title, font, fs, 2)[0][0] + 30
    for key, col in COLORS.items():
        text = f"{NAMES[key]}: {sum(b[5] == key for b in boxes)}"
        cv2.rectangle(img, (x, round(bar * 0.25)), (x + round(bar * 0.5), round(bar * 0.75)), col, -1)
        x += round(bar * 0.5) + 8
        cv2.putText(img, text, (x, round(bar * 0.7)), font, fs, (255, 255, 255), 2, cv2.LINE_AA)
        x += cv2.getTextSize(text, font, fs, 2)[0][0] + 30
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", nargs="+", help="only these clips (default: all in the labels version)")
    p.add_argument("--out-dir", dest="out_dir", type=Path, required=True)
    p.add_argument("--frames", nargs="+", help="only these frame paths (default: all in the JSONs)")
    p.add_argument("--labels-root", dest="labels_root", type=Path, default=Path("data/labels"))
    p.add_argument("--frames-root", dest="frames_root", type=Path, default=Path("data/frames"))
    p.add_argument("--min-width", dest="min_width", type=int, default=1920)
    p.add_argument("--accepted-only", dest="accepted_only", action="store_true",
                   help="draw only boxes accepted as labels")
    args = p.parse_args()

    labels_dir = latest(args.labels_root)
    frames_dir = args.frames_root / read_info(labels_dir)["sources"]["frames"]
    files = [labels_dir / f"{c}.json" for c in args.clips] if args.clips else \
        [f for f in sorted(labels_dir.glob("*.json")) if f.name != "info.json"]
    frames: dict[str, list] = {}
    for path in files:
        if not path.exists():
            sys.exit(f"No labels file {path}")
        frames.update(json.loads(path.read_text(encoding="utf-8"))["frames"])
    if args.frames:
        missing = set(args.frames) - set(frames)
        if missing:
            sys.exit(f"Frames not in the label files: {sorted(missing)}")
        frames = {k: frames[k] for k in args.frames}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "accepted" if args.accepted_only else "autolabel"
    for path, boxes in frames.items():
        img = cv2.imread(str(frames_dir / path), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Could not read {frames_dir / path}")
        if args.accepted_only:
            boxes = [b for b in boxes if b[6]]
        out = args.out_dir / f"{Path(path).stem}_{suffix}.jpg"
        title = f"{Path(path).stem}  {suffix}"
        cv2.imwrite(str(out), draw(img, boxes, title, args.min_width),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"[done] {out}  ({len(boxes)} boxes)")


if __name__ == "__main__":
    main()
