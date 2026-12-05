#!/usr/bin/env python
"""Train the small vehicle detector with Ultralytics, tracked in MLflow.

Reads configs/train.json: the "dataset" section is passed to build_dataset.py.
The latest data/dataset version is used when it was built from the latest
frames, labels and distances with the same settings; otherwise (or with
--rebuild) a new dataset version is built first. "model"
points to the architecture YAML, and "train" holds the Ultralytics training
arguments.

"init_weights": null trains from scratch; a path to a .pt checkpoint (e.g. an
earlier run's best.pt) starts from its weights instead, with a fresh optimizer
and schedule (fine-tuning, not resuming). The checkpoint must fit the "model"
YAML exactly: every tensor must exist with the same shape, or training stops.

"rot90": probability of turning a training image by 90 degrees left or right
(rot90_augment.py); Ultralytics has no such option, 0 turns it off. The checkpoint Ultralytics keeps as best.pt is chosen on the
validation split, which comes only from training clips.

MLflow ("mlflow" section): one run per training in the given experiment.
Ultralytics' callback logs its arguments, per-epoch losses and metrics, plots
and weights into the run; this script adds the config, the dataset build stats
and the parameter counts. The run id is written to mlflow_run.json in the run
folder so that evaluate.py logs its per-band metrics into the same run.
Browse with:
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Output: <project>/<name>/ with Ultralytics' weights/, results.csv and plots,
plus train_config.json, model_info.json (parameter counts) and mlflow_run.json.

Examples
    python scripts/train.py
    python scripts/train.py --config configs/train.json --rebuild
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import mlflow
from ultralytics import YOLO
from ultralytics.nn.tasks import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rot90_augment  # noqa: E402
from build_dataset import latest_or_build  # noqa: E402
from data_versions import read_info  # noqa: E402


def param_counts(model) -> dict:
    """Parameters of a detection model: all, fused for inference, and shipped (without the training-only head)."""
    m = deepcopy(model).eval()
    det = m.model[-1]
    raw = sum(p.numel() for p in m.parameters())
    train_only = sum(p.numel() for n, p in det.named_parameters() if not n.startswith("one2one"))
    m.fuse(verbose=False)
    fused = sum(p.numel() for p in m.parameters())
    return {"params": raw, "params_fused": fused, "params_shipped": fused - train_only}


def check_init_weights(model_yaml: str, weights: Path) -> None:
    """Exit unless every tensor of the YAML-built model exists in the checkpoint with the same shape."""
    if not weights.is_file():
        sys.exit(f"init_weights not found: {weights}")
    src = load_checkpoint(weights)[0].float().state_dict()
    dst = YOLO(model_yaml, task="detect").model.state_dict()
    bad = [k for k, v in dst.items() if k not in src or src[k].shape != v.shape]
    if bad:
        sys.exit(f"{weights} does not fit {model_yaml}: {len(bad)} of {len(dst)} tensors missing or "
                 f"of another shape (first: {bad[0]})")
    print(f"init_weights {weights}: all {len(dst)} tensors fit {model_yaml}")


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def start_mlflow_run(c: dict, run_name: str):
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(c["tracking_uri"])
    if mlflow.get_experiment_by_name(c["experiment"]) is None:
        mlflow.create_experiment(c["experiment"], artifact_location=Path(c["artifact_root"]).resolve().as_uri())
    mlflow.set_experiment(c["experiment"])
    return mlflow.start_run(run_name=run_name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/train.json"))
    p.add_argument("--rebuild", action="store_true", help="build a new dataset version even if the latest fits")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    run_dir = Path(cfg["project"]) / cfg["name"]
    if run_dir.exists():
        sys.exit(f"{run_dir} exists; change 'name' in the config or remove the folder")
    init = Path(cfg["init_weights"]) if cfg["init_weights"] else None
    if init:
        check_init_weights(cfg["model"], init)
    data_yaml = latest_or_build(cfg["dataset"], args.rebuild)

    run = start_mlflow_run(cfg["mlflow"], cfg["name"])
    try:
        mlflow.log_params({f"cfg.{k}": v for k, v in flatten(
            {"model": cfg["model"], "init_weights": cfg["init_weights"], "rot90": cfg["rot90"],
             "dataset": cfg["dataset"]}).items()})
        data_info = read_info(data_yaml.parent)
        mlflow.log_params({"data.dataset": data_info["version"],
                           **{f"data.{k}": v for k, v in data_info["sources"].items()}})
        mlflow.log_metrics({f"dataset.{k}".replace(">", "gt"): v for k, v in flatten(data_info["stats"]).items()})
        mlflow.log_artifact(str(args.config))
        mlflow.log_artifact(cfg["model"])

        rot90_augment.install(cfg["rot90"])
        model = YOLO(cfg["model"], task="detect")
        model.train(data=str(data_yaml), project=str(Path(cfg["project"]).resolve()), name=cfg["name"],
                    **({"pretrained": str(init.resolve())} if init else {}), **cfg["train"])

        (run_dir / "train_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        best = run_dir / "weights" / "best.pt"
        counts = param_counts(YOLO(str(best)).model)
        (run_dir / "model_info.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
        mlflow.log_metrics({f"model.{k}": v for k, v in counts.items()})
        (run_dir / "mlflow_run.json").write_text(json.dumps({
            "tracking_uri": cfg["mlflow"]["tracking_uri"], "run_id": run.info.run_id}, indent=1), encoding="utf-8")
    except BaseException:
        mlflow.end_run(status="FAILED")
        raise
    mlflow.end_run()
    print(f"Best weights: {best}  " + "  ".join(f"{k} {v:,}" for k, v in counts.items()))
    print(f"MLflow run {run.info.run_id} in experiment '{cfg['mlflow']['experiment']}'")


if __name__ == "__main__":
    main()
