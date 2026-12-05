#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_versions import check_source, create_next, latest, write_info  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/distance.json"))
    p.add_argument("--hfov-deg", dest="hfov_deg", type=float, help="override the default FOV")
    return p.parse_args()


def band_names(edges: list[float]) -> list[str]:
    lows = [0, *edges]
    return [f"{lo:g}-{hi:g}" for lo, hi in zip(lows, edges)] + [f">{edges[-1]:g}"]


def to_band(dist: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, dtype=float), dist, side="right")


def size_and_ref(boxes: np.ndarray, cfg: dict, ref_length: float) -> tuple[np.ndarray, float]:
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    if cfg["size_measure"] == "max_side":
        return np.maximum(w, h), ref_length
    if cfg["size_measure"] == "sqrt_area":
        return np.sqrt(w * h), math.sqrt(ref_length * cfg["ref_width_m"])
    sys.exit(f"Unknown size_measure: {cfg['size_measure']}")


def focal_px(full_width_px: float, hfov_deg: float) -> float:
    return (full_width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.hfov_deg is not None:
        cfg["hfov_deg"] = args.hfov_deg
    frames_dir = latest(cfg["frames_root"])
    labels_dir = latest(cfg["labels_root"])
    check_source(labels_dir, "frames", frames_dir)
    edges = cfg["bands_m"]
    names = band_names(edges)

    with open(frames_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        frame_size = {r["path"]: (int(r["width"]), int(r["height"])) for r in csv.DictReader(fh) if r["path"]}

    clips = sorted(p.stem for p in labels_dir.glob("*.json") if p.name != "info.json")
    out_dir = create_next(cfg["distances_root"])
    summary = {}

    print(f"HFOV {cfg['hfov_deg']} deg, reference {cfg['ref_length_m']} m ({cfg['size_measure']}), "
          f"bands {names}")
    for clip in clips:
        frames = json.loads((labels_dir / f"{clip}.json").read_text(encoding="utf-8"))["frames"]
        over = cfg["clips"].get(clip, {})
        hfov = over.get("hfov_deg", cfg["hfov_deg"])
        some_frame = next(iter(frames))
        full_w = over.get("full_width_px", max(frame_size[some_frame]))
        f = focal_px(full_w, hfov)

        out_frames, all_d, all_flip = {}, [], []
        for fpath, boxes in frames.items():
            kept = [b for b in boxes if b[6] or not cfg["accepted_only"]]
            if not kept:
                out_frames[fpath] = []
                continue
            xyxy = np.array([b[:4] for b in kept], dtype=float)
            size, ref = size_and_ref(xyxy, cfg, cfg["ref_length_m"])
            dist = f * ref / size
            band = to_band(dist, edges)

            flip = np.zeros(len(kept), dtype=bool)
            s = cfg["sensitivity"]
            for dh in (-s["hfov_deg"], s["hfov_deg"]):
                flip |= to_band(focal_px(full_w, hfov + dh) * ref / size, edges) != band
            for dl in (-s["ref_length_m"], s["ref_length_m"]):
                _, ref2 = size_and_ref(xyxy, cfg, cfg["ref_length_m"] + dl)
                flip |= to_band(f * ref2 / size, edges) != band

            out_frames[fpath] = [[*map(float, b), round(float(sz), 1), round(float(d), 1), names[k]]
                                 for b, sz, d, k in zip(xyxy.round(1), size, dist, band)]
            all_d.append(dist)
            all_flip.append(flip)

        d = np.concatenate(all_d) if all_d else np.zeros(0)
        flips = np.concatenate(all_flip) if all_flip else np.zeros(0, dtype=bool)
        counts = {n: int((to_band(d, edges) == i).sum()) for i, n in enumerate(names)}
        summary[clip] = {
            "hfov_deg": hfov, "full_width_px": full_w, "focal_px": round(f, 1),
            "boxes": int(len(d)), "bands": counts,
            "distance_m_p5_p50_p95": [round(float(v), 1) for v in np.percentile(d, [5, 50, 95])] if len(d) else [],
            "band_uncertain": int(flips.sum()),
        }
        (out_dir / f"{clip}.json").write_text(json.dumps(
            {"camera": {"hfov_deg": hfov, "full_width_px": full_w, "focal_px": round(f, 1)},
             "frames": out_frames}, indent=1), encoding="utf-8")
        p = summary[clip]["distance_m_p5_p50_p95"]
        print(f"[{clip}] f {f:7.1f} px | boxes {len(d):5d} | " +
              "  ".join(f"{n}: {c}" for n, c in counts.items()) +
              (f" | distance p5/p50/p95 {p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f} m" if p else "") +
              f" | band-uncertain {int(flips.sum())}")
    write_info(out_dir, {"frames": frames_dir, "labels": labels_dir},
               {k: v for k, v in cfg.items() if not k.endswith("_root")}, stats=summary)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
