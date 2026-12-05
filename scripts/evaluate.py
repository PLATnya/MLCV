#!/usr/bin/env python
"""Evaluate the detector per distance band on dense frames.

Inference matches training: each frame is resized so its long side is
scale_long_side, cut into overlapping tiles, and the tile detections are merged
(boxes cut by an inner tile edge are dropped, then overlaps are suppressed).

Data: the latest frames and labels versions (labels must come from those
frames). Distance comes from box size, with the camera settings (HFOV,
reference car length, per-clip overrides) of the latest distances version,
which must come from those labels. Two bands: below band_split_m is
"0-200 m"; everything farther, including beyond 400 m, is "200-400 m".
A ground-truth box takes its own band; an unmatched prediction (false alarm)
takes the band of its own size.

Operating point: a prediction is kept when its score reaches the confidence
of its own band (by its size); the kept predictions are then matched to the
ground truth (IoU >= match_iou). "conf" in the config is one number for both
bands or "tuned": the per-band values in <run_dir>/thresholds.json.

Threshold tuning (--tune, validation split only, so eval clips never choose
a setting): every confidence from 0.05 to 0.95 in steps of 0.01 is tried on
both bands; each band takes the one with the highest F1 (the balance of its
detection rate and precision). The sweep and the choice are saved to
<run_dir>/thresholds.json, and the evaluation then runs at those values.

Metrics per band, at the operating point:
    detection rate     TP / (TP + FN)
    precision          TP / (TP + FP)
    false alarms/min   false-alarm events per minute of video: false boxes are
                       linked across frames, and a false object that persists
                       counts once (band of its first box), so the value does
                       not depend on the frame rate
    FP per frame       false boxes per frame (FPPI)
    time to first det. per ground-truth track (vehicles linked across frames),
                       seconds from its first appearance to its first TP; the
                       track's band is its band at first appearance
    mAP@0.5            AP over every confidence, from Ultralytics' compute_ap
                       (COCO 101-point, as in Ultralytics validation);
                       predictions matched to a ground truth of the other
                       band are left out
IoU comes from Ultralytics' box_iou; matching is greedy by confidence.

Output: <run_dir>/eval_<split>/metrics.json and curves.json (precision-recall
points and times to first detection per band), then plot_metrics.py's plots and
results.md in the same folder. When the run folder has mlflow_run.json
(written by train.py), the metrics, plots and table are added to that MLflow run.

Examples
    python scripts/evaluate.py --run-dir runs/default --tune
    python scripts/evaluate.py --run-dir runs/default
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou, compute_ap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import inner_edge_mask, suppress, tile_grid  # noqa: E402
from estimate_distance import focal_px, size_and_ref  # noqa: E402
from data_versions import check_source, latest, read_info  # noqa: E402
from plot_metrics import report  # noqa: E402
from tracks import build_tracks  # noqa: E402

BANDS = ("0-200 m", "200-400 m")
MAX_CURVE_POINTS = 1000
SWEEP = np.round(np.arange(0.05, 0.951, 0.01), 2)  # confidences tried by --tune


def load_frames(cfg: dict, frames_dir: Path, labels_dir: Path) -> dict[str, list[dict]]:
    with open(frames_dir / "manifest.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["clip"] in cfg["clips"] and r["path"].startswith(cfg["split"] + "/")]
    clips = {}
    for clip in cfg["clips"]:
        labels = json.loads((labels_dir / f"{clip}.json").read_text(encoding="utf-8"))["frames"]
        frames = sorted((r for r in rows if r["clip"] == clip), key=lambda r: float(r["pts_ms"]))
        for r in frames:
            if r["path"] not in labels:
                sys.exit(f"No labels for {r['path']}; run autolabel.py on it")
            r["gt"] = np.array([b[:4] for b in labels[r["path"]] if b[6]], dtype=np.float32).reshape(-1, 4)
            r["t"] = float(r["pts_ms"]) / 1000
        if frames:
            clips[clip] = frames
    return clips


def predict_frame(model, img: np.ndarray, c: dict) -> tuple[np.ndarray, np.ndarray]:
    s = c["scale_long_side"] / max(img.shape[:2])
    if s != 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    tiles = tile_grid(w, h, c["tile"]["size"], c["tile"]["overlap"])
    results = model.predict([img[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles], imgsz=c["imgsz"],
                            conf=c["min_conf"], max_det=c["max_det"], device=c["device"], quantize=c["quantize"],
                            verbose=False)
    boxes, scores = [], []
    for tile, r in zip(tiles, results):
        b = r.boxes.xyxy.cpu().numpy()
        keep = inner_edge_mask(b, tile, w, h, c["edge_margin"])
        boxes.append(b[keep] + np.array(tile[:2] * 2, dtype=np.float32))
        scores.append(r.boxes.conf.cpu().numpy()[keep])
    boxes, scores = np.concatenate(boxes), np.concatenate(scores)
    keep = suppress(boxes, scores, c["merge_iou"], c["merge_ios"])
    return boxes[keep] / s, scores[keep]


def match(pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, thr: float) -> np.ndarray:
    """Greedy by score: the ground-truth index each prediction matches, -1 if none."""
    m = np.full(len(pred), -1)
    if len(pred) == 0 or len(gt) == 0:
        return m
    iou = box_iou(torch.from_numpy(pred), torch.from_numpy(gt)).numpy()
    taken = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-scores):
        cand = np.flatnonzero(~taken & (iou[i] >= thr))
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            m[i], taken[j] = j, True
    return m


def band_of(boxes: np.ndarray, f_px: float, dcfg: dict, split_m: float) -> np.ndarray:
    """Band index per box: 0 below split_m, 1 at or beyond it."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    size, ref = size_and_ref(boxes, dcfg, dcfg["ref_length_m"])
    return (f_px * ref / np.maximum(size, 1e-6) >= split_m).astype(int)


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> tuple[float, np.ndarray, np.ndarray]:
    """AP from Ultralytics' compute_ap (COCO 101-point), plus the recall and precision curves."""
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    o = np.argsort(-scores, kind="stable")
    ctp = np.cumsum(is_tp[o])
    cfp = np.cumsum(~is_tp[o])
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1)
    return float(compute_ap(rec, prec)[0]), rec, prec


def ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def in_band(m: np.ndarray, gb: np.ndarray, pb: np.ndarray, b: int) -> np.ndarray:
    """Predictions counted in band b: a matched one by its ground truth's band, an unmatched one by its own."""
    return np.where(m >= 0, gb[np.maximum(m, 0)] == b if len(gb) else False, pb == b)


def compute(clips: dict[str, list[dict]], cfg: dict, conf: dict[str, float]) -> tuple[dict, dict]:
    """Per-band metrics with predictions kept at the confidence of their own band (conf, by band name)."""
    thr, minutes, n_frames = np.array([conf[n] for n in BANDS]), 0.0, 0
    tp, fn, fp, fa_events = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    ap_scores, ap_tp, n_gt = [[], []], [[], []], np.zeros(2)
    ttfd = [[], []]
    for frames in clips.values():
        dt = float(np.median(np.diff([fr["t"] for fr in frames]))) if len(frames) > 1 else 0.1
        minutes += len(frames) * dt / 60
        n_frames += len(frames)
        for fr in frames:
            m, gb, pb, sc = fr["match"], fr["gt_band"], fr["pred_band"], fr["scores"]
            keep = sc >= thr[pb]
            op = np.full(len(sc), -2)  # operating point: -2 dropped, -1 false, else matched ground truth
            op[keep] = match(fr["pred"][keep], sc[keep], fr["gt"], cfg["match_iou"])
            for b in (0, 1):
                n_gt[b] += np.sum(gb == b)
                ap_in = in_band(m, gb, pb, b)
                ap_scores[b].append(sc[ap_in])
                ap_tp[b].append(m[ap_in] >= 0)
                op_in = in_band(op, gb, pb, b)
                hit = (op >= 0) & op_in
                tp[b] += hit.sum()
                fp[b] += ((op == -1) & op_in).sum()
                fn[b] += np.sum(gb == b) - hit.sum()
            fr["tp_gt"] = set(op[op >= 0].tolist())
            fr["false"] = op == -1
        max_gap = int(round(cfg["track"]["max_gap_s"] / dt))
        false = [fr["false"] for fr in frames]
        false_boxes = [fr["pred"][f] for fr, f in zip(frames, false)]
        for track in build_tracks(false_boxes, cfg["track"]["center_dist"], max_gap):
            f0, j0 = track[0]
            fa_events[frames[f0]["pred_band"][false[f0]][j0]] += 1
        for track in build_tracks([fr["gt"] for fr in frames], cfg["track"]["center_dist"], max_gap):
            f0, j0 = track[0]
            hits = [fi for fi, j in track if j in frames[fi]["tp_gt"]]
            ttfd[frames[f0]["gt_band"][j0]].append(frames[hits[0]]["t"] - frames[f0]["t"] if hits else None)

    metrics, curves = {"minutes": minutes, "frames": n_frames, "conf": conf, "match_iou": cfg["match_iou"], "bands": {}}, {}
    for b, name in enumerate(BANDS):
        ap, rec, prec = average_precision(np.concatenate(ap_scores[b]), np.concatenate(ap_tp[b]), int(n_gt[b]))
        found = [t for t in ttfd[b] if t is not None]
        metrics["bands"][name] = {
            "conf": float(thr[b]), "gt": int(n_gt[b]), "tp": int(tp[b]), "fn": int(fn[b]), "fp": int(fp[b]),
            "detection_rate": ratio(tp[b], tp[b] + fn[b]), "precision": ratio(tp[b], tp[b] + fp[b]),
            "fa_events": int(fa_events[b]), "false_alarms_per_min": ratio(fa_events[b], minutes),
            "fp_per_frame": ratio(fp[b], n_frames),
            "tracks": len(ttfd[b]), "tracks_detected": len(found),
            "ttfd_median_s": float(np.median(found)) if found else float("nan"),
            "ttfd_mean_s": float(np.mean(found)) if found else float("nan"),
            "map50": ap,
        }
        curves[name] = {"recall": thin(rec), "precision": thin(prec), "ttfd": found, "tracks": len(ttfd[b])}
    return metrics, curves


def f1(dr: float, prec: float) -> float:
    return 0.0 if np.isnan(dr) or np.isnan(prec) or dr + prec == 0 else 2 * dr * prec / (dr + prec)


def tune(clips: dict[str, list[dict]], cfg: dict) -> dict:
    """Per band, the swept confidence with the highest F1; returns the content of thresholds.json."""
    keys = ("detection_rate", "precision", "false_alarms_per_min", "ttfd_mean_s")
    sweep = []
    for t in SWEEP:
        m, _ = compute(clips, cfg, {n: float(t) for n in BANDS})
        sweep.append({"conf": float(t), **{n: {**{k: m["bands"][n][k] for k in keys},
                                                "f1": f1(m["bands"][n]["detection_rate"], m["bands"][n]["precision"])}
                                            for n in BANDS}})
    conf = {n: max(sweep, key=lambda r: r[n]["f1"])["conf"] for n in BANDS}
    print("conf  | " + " | ".join(f"{n}: det.rate  prec   F1   FA/min" for n in BANDS))
    for r in sweep:
        if round(r["conf"] * 100) % 5 == 0 or r["conf"] in conf.values():
            print(f"{r['conf']:.2f}  | " + " | ".join(
                f"{' ' * (len(n) - 2)}{'>>' if conf[n] == r['conf'] else '  '}  {r[n]['detection_rate']:.3f}  "
                f"{r[n]['precision']:.3f}  {r[n]['f1']:.3f}  {r[n]['false_alarms_per_min']:6.1f}" for n in BANDS))
    return {"criterion": "highest F1 per band", "split": cfg["split"], "conf": conf, "sweep": sweep}


def operating_conf(cfg: dict, run_dir: Path) -> dict[str, float]:
    if cfg["conf"] != "tuned":
        return {n: float(cfg["conf"]) for n in BANDS}
    path = run_dir / "thresholds.json"
    if not path.exists():
        sys.exit(f"{path} is missing: run evaluate.py --tune (validation split) first")
    return json.loads(path.read_text(encoding="utf-8"))["conf"]


def thin(curve: np.ndarray) -> list[float]:
    """At most MAX_CURVE_POINTS evenly spaced points of a curve, last point kept."""
    idx = np.unique(np.linspace(0, len(curve) - 1, min(len(curve), MAX_CURVE_POINTS)).round().astype(int))
    return [round(float(v), 5) for v in curve[idx]]


def log_to_mlflow(run_dir: Path, out: Path, metrics: dict, split: str) -> None:
    """Add the per-band metrics and plots to the training's MLflow run, if it has one."""
    info_path = run_dir / "mlflow_run.json"
    if not info_path.exists():
        return
    import mlflow

    info = json.loads(info_path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(info["tracking_uri"])
    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metrics({f"eval_{split}.{band.replace(' ', '')}.{k}": v
                            for band, m in metrics["bands"].items() for k, v in m.items() if not np.isnan(v)})
        mlflow.log_artifacts(str(out), artifact_path=out.name)
    print(f"Logged to MLflow run {info['run_id']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/evaluate.json"))
    p.add_argument("--run-dir", type=Path, help="overrides run_dir in the config")
    p.add_argument("--tune", action="store_true",
                   help="choose the per-band confidences on the validation split, save them, then evaluate")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    run_dir = args.run_dir or Path(cfg["run_dir"])
    if args.tune and cfg["split"] != "val":
        sys.exit("--tune runs only on the validation split: eval clips must not choose settings")
    frames_dir, labels_dir, dist_dir = (latest(cfg[k]) for k in ("frames_root", "labels_root", "distances_root"))
    check_source(labels_dir, "frames", frames_dir)
    check_source(dist_dir, "labels", labels_dir)
    dcfg = read_info(dist_dir)["params"]

    from ultralytics import YOLO

    model = YOLO(str(run_dir / cfg["weights"]), task="detect")
    clips = load_frames(cfg, frames_dir, labels_dir)
    for clip, frames in clips.items():
        for fr in frames:
            img = cv2.imread(str(frames_dir / fr["path"]), cv2.IMREAD_COLOR)
            fr["pred"], fr["scores"] = predict_frame(model, img, cfg["infer"])
            width = dcfg["clips"].get(clip, {}).get("full_width_px", max(img.shape[:2]))  # HFOV spans the long side
            f_px = focal_px(width, dcfg["hfov_deg"])
            fr["gt_band"] = band_of(fr["gt"], f_px, dcfg, cfg["band_split_m"])
            fr["pred_band"] = band_of(fr["pred"], f_px, dcfg, cfg["band_split_m"])
            fr["match"] = match(fr["pred"], fr["scores"], fr["gt"], cfg["match_iou"])
        print(f"[{clip}] {len(frames)} frames")

    data = {"frames": frames_dir.name, "labels": labels_dir.name, "distances": dist_dir.name}
    if args.tune:
        tuned = tune(clips, cfg)
        (run_dir / "thresholds.json").write_text(json.dumps(
            {**tuned, "weights": cfg["weights"], "data": data}, indent=1), encoding="utf-8")
        print(f"Tuned confidences {tuned['conf']} saved to {run_dir / 'thresholds.json'}")
    conf = operating_conf(cfg, run_dir)
    metrics, curves = compute(clips, cfg, conf)
    out = run_dir / f"eval_{cfg['split']}"
    out.mkdir(parents=True, exist_ok=True)
    metrics["config"] = cfg
    metrics["data"] = data
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    (out / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    print(report(out, f"{run_dir.name}, {cfg['split']} split ({', '.join(clips)})"))
    print(f"Saved {out}")
    log_to_mlflow(run_dir, out, metrics, cfg["split"])


if __name__ == "__main__":
    main()
