#!/usr/bin/env python
"""Register each detector architecture from configs/models/ in the MLflow model registry.

One registered model per YAML, named vehicle-<yaml name> (vehicle-yolo26_p34,
vehicle-yolo26_tiny). It holds no versions yet; its tags record what is known
before training:
    yaml_path, yaml_sha256   the architecture file and its fingerprint
    params                   all parameters, as trained
    params_fused             after merging BatchNorm into convolutions for inference
    params_shipped           fused, without the training-only one-to-many head
    gflops_640               compute for one 640x640 tile
    strides                  detection levels (8 = P3, 16 = P4, 32 = P5)
    layers                   number of layers in the YAML
The description holds the YAML itself. Re-running updates every registered
model and reports which YAMLs changed since they were registered.

The tracking store comes from the "mlflow" section of the training config.

Examples
    python scripts/register_models.py
    python scripts/register_models.py --models configs/models/yolo26_p34.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import param_counts  # noqa: E402


def describe(yaml_path: Path) -> tuple[dict, str]:
    model = YOLO(str(yaml_path), task="detect").model
    text = yaml_path.read_text(encoding="utf-8")
    tags = {
        "yaml_path": yaml_path.as_posix(),
        "yaml_sha256": hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
        **param_counts(model),
        "gflops_640": round(get_flops(model, 640), 2),
        "strides": ",".join(str(int(s)) for s in model.stride.tolist()),
        "layers": len(model.model),
    }
    description = f"Vehicle detector architecture from {yaml_path.as_posix()}.\n\n```yaml\n{text}```"
    return {k: str(v) for k, v in tags.items()}, description


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/train.json"), help="training config (mlflow section)")
    p.add_argument("--models", type=Path, nargs="+", default=sorted(Path("configs/models").glob("*.yaml")))
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))["mlflow"]

    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = mlflow.MlflowClient()
    for yaml_path in args.models:
        name = f"vehicle-{yaml_path.stem}"
        tags, description = describe(yaml_path)
        try:
            old = client.get_registered_model(name)
        except MlflowException:
            client.create_registered_model(name, tags=tags, description=description)
            status = "registered"
        else:
            changed = old.tags.get("yaml_sha256") != tags["yaml_sha256"]
            client.update_registered_model(name, description=description)
            for k, v in tags.items():
                client.set_registered_model_tag(name, k, v)
            status = "updated, YAML CHANGED since registration" if changed else "updated, YAML unchanged"
        print(f"{name}: {status} | params {int(tags['params']):,} (fused {int(tags['params_fused']):,}, "
              f"shipped {int(tags['params_shipped']):,}) | {tags['gflops_640']} GFLOPs | strides {tags['strides']}")


if __name__ == "__main__":
    main()
