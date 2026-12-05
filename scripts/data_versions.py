"""Numbered data versions shared by the pipeline scripts.

Every step writes the next version of its own data folder and reads the latest
version of the folders it depends on:

    extract_frames.py     data/frames/v<N>
    autolabel.py          data/labels/v<N>      from the latest frames
    estimate_distance.py  data/distances/v<N>   from the latest labels
    build_dataset.py      data/dataset/v<N>     from the latest frames, labels, distances

Each version folder holds info.json, written last:
    {"version": "v2", "created": "...", "sources": {"frames": "v1", ...},
     "params": {...}, ...step-specific fields}
A folder without info.json is an unfinished run: it is skipped when looking for
the latest version but still counts for numbering.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path


def all_versions(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    found = [p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"v\d+", p.name)]
    return sorted(found, key=lambda p: int(p.name[1:]))


def latest(root: str | Path, required: bool = True) -> Path | None:
    done = [p for p in all_versions(root) if (p / "info.json").exists()]
    if done:
        return done[-1]
    if required:
        sys.exit(f"No finished version in {root}")
    return None


def create_next(root: str | Path) -> Path:
    found = all_versions(root)
    path = Path(root) / f"v{int(found[-1].name[1:]) + 1 if found else 1}"
    path.mkdir(parents=True)
    return path


def read_info(version_dir: Path) -> dict:
    return json.loads((version_dir / "info.json").read_text(encoding="utf-8"))


def write_info(version_dir: Path, sources: dict[str, Path], params: dict, **extra) -> None:
    info = {"version": version_dir.name, "created": datetime.now().isoformat(timespec="seconds"),
            "sources": {k: v.name for k, v in sources.items()}, "params": params, **extra}
    (version_dir / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def check_source(version_dir: Path, kind: str, expected: Path) -> None:
    """Exit unless version_dir was made from the given version of <kind>."""
    used = read_info(version_dir)["sources"].get(kind)
    if used != expected.name:
        sys.exit(f"{version_dir.as_posix()} was made from {kind} {used}, but the latest {kind} is "
                 f"{expected.name}: rerun the step that writes {version_dir.parent.as_posix()}")
