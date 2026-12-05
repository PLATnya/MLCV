#!/usr/bin/env python
"""Visualize the per-band evaluation of a run and write its results table.

Reads <run_dir>/eval_<split>/metrics.json and curves.json (written by
evaluate.py) and writes into the same folder:
    metrics_by_band.png  detection rate, precision, false alarms per minute,
                         mean time to first detection and mAP@0.5, per band
    pr_curves.png        precision-recall curve per band, operating point marked
    ttfd_cdf.png         share of vehicles detected vs seconds since they appear
    results.md           the results table, also printed

Examples
    python scripts/plot_metrics.py --run-dir runs/yolo26_tiny
    python scripts/plot_metrics.py --run-dir runs/yolo26_tiny --split val
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ("#257de0", "#f47230")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fmt(v: float, spec: str) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else spec.format(v)


def plot_bars(metrics: dict, out: Path, title: str) -> None:
    bands = metrics["bands"]
    names = list(bands)
    panels = [("Detection rate", "detection_rate", "{:.2f}", 1.05),
              ("Precision", "precision", "{:.2f}", 1.05),
              ("False alarms / min", "false_alarms_per_min", "{:.1f}", 0),
              ("Mean time to first detection, s", "ttfd_mean_s", "{:.2f}", 1.0),
              ("mAP@0.5", "map50", "{:.2f}", 1.05)]
    fig, axes = plt.subplots(1, len(panels), figsize=(17, 3.9), facecolor="white")
    for ax, (label, key, spec, floor) in zip(axes, panels):
        style(ax)
        vals = [bands[n][key] for n in names]
        ok = [v for v in vals if not math.isnan(v)]
        ax.bar(range(len(names)), [0 if math.isnan(v) else v for v in vals], width=0.55, color=COLORS)
        top = max([floor] + [v * 1.2 for v in ok]) or 1.0
        for x, v in enumerate(vals):
            ax.text(x, (0 if math.isnan(v) else v) + top * 0.02, fmt(v, spec),
                    ha="center", va="bottom", color=INK, fontsize=10)
        if key == "ttfd_mean_s":
            ticks = [f"{n}\n{bands[n]['tracks_detected']}/{bands[n]['tracks']} tracks found" for n in names]
        else:
            ticks = [f"{n}\n{bands[n]['gt']} GT boxes" for n in names]
        ax.set_xticks(range(len(names)), ticks)
        ax.set_ylim(0, top)
        ax.set_title(label, color=INK, fontsize=11, loc="left")
    fig.suptitle(f"{title}  |  {conf_text(metrics)}, IoU {metrics['match_iou']}, "
                 f"{metrics['minutes']:.2f} min of video", color=INK2, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "metrics_by_band.png", dpi=130)
    plt.close(fig)


def plot_pr(metrics: dict, curves: dict, out: Path) -> None:
    bands = metrics["bands"]
    fig, ax = plt.subplots(figsize=(6, 5), facecolor="white")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for n, color in zip(bands, COLORS):
        c = curves[n]
        if c["recall"]:
            ax.plot(c["recall"], c["precision"], color=color, linewidth=2,
                    label=f"{n}  AP@0.5 {fmt(bands[n]['map50'], '{:.2f}')}")
            ax.plot(bands[n]["detection_rate"], bands[n]["precision"], "o", color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set_xlabel("Recall (detection rate)", color=INK2)
    ax.set_ylabel("Precision", color=INK2)
    ax.set_title(f"Precision-recall by band (dot: {conf_text(metrics)})", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=130)
    plt.close(fig)


def plot_ttfd(metrics: dict, curves: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5), facecolor="white")
    style(ax)
    t_max = max([t for n in metrics["bands"] for t in curves[n]["ttfd"]] + [1.0])
    for n, color in zip(metrics["bands"], COLORS):
        c = curves[n]
        if c["tracks"]:
            t = np.sort(c["ttfd"])
            x = np.concatenate([[0], t, [t_max * 1.05]])
            y = np.concatenate([[0], np.arange(1, len(t) + 1), [len(t)]]) / c["tracks"]
            ax.step(x, y, where="post", color=color, linewidth=2, label=f"{n}  ({c['tracks']} tracks)")
    ax.set(xlim=(0, t_max * 1.05), ylim=(0, 1.02))
    ax.set_xlabel("Seconds since the vehicle first appears", color=INK2)
    ax.set_ylabel("Share of vehicles detected", color=INK2)
    ax.set_title("Time to first detection", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "ttfd_cdf.png", dpi=130)
    plt.close(fig)


def conf_text(metrics: dict) -> str:
    """The operating confidence: one value, or one per band."""
    c = metrics["conf"]
    if not isinstance(c, dict):
        return f"conf {c}"
    vals = list(c.values())
    return f"conf {vals[0]:g}" if len(set(vals)) == 1 else "conf " + " / ".join(f"{v:g}" for v in vals) + " by band"


def results_table(metrics: dict, title: str) -> str:
    rows = [("Confidence threshold", "conf", "{:.2f}"), ("GT boxes", "gt", "{:d}"), ("Detection rate", "detection_rate", "{:.3f}"),
            ("Precision", "precision", "{:.3f}"),
            ("False alarms / min (new false objects)", "false_alarms_per_min", "{:.1f}"),
            ("False positives per frame", "fp_per_frame", "{:.2f}"),
            ("Time to first detection, median s", "ttfd_median_s", "{:.2f}"),
            ("Time to first detection, mean s", "ttfd_mean_s", "{:.2f}"),
            ("Vehicles detected / tracked", None, None), ("mAP@0.5", "map50", "{:.3f}")]
    bands = metrics["bands"]
    lines = [f"# {title}", "",
             f"Operating point {conf_text(metrics)}, IoU {metrics['match_iou']}, "
             f"{metrics['minutes']:.2f} min of video.", "",
             "| Metric | " + " | ".join(bands) + " |", "|---|" + "---|" * len(bands)]
    for label, key, spec in rows:
        if key is None:
            cells = [f"{b['tracks_detected']} / {b['tracks']}" for b in bands.values()]
        else:
            cells = [fmt(b.get(key), spec) for b in bands.values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(eval_dir: Path, title: str) -> str:
    """Write the plots and results.md for one evaluation folder; returns the table."""
    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    curves = json.loads((eval_dir / "curves.json").read_text(encoding="utf-8"))
    plot_bars(metrics, eval_dir, title)
    plot_pr(metrics, curves, eval_dir)
    plot_ttfd(metrics, curves, eval_dir)
    table = results_table(metrics, title)
    (eval_dir / "results.md").write_text(table, encoding="utf-8")
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", default="val")
    args = p.parse_args()
    eval_dir = args.run_dir / f"eval_{args.split}"
    print(report(eval_dir, f"{args.run_dir.name}, {args.split} split"))
    print(f"Saved plots and results.md in {eval_dir}")


if __name__ == "__main__":
    main()
