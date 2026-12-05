"""90-degree rotation augmentation for Ultralytics detection training.

Ultralytics has flips (fliplr, flipud) but no 90-degree rotation; its "degrees"
rotates by any angle, which makes axis-aligned boxes loose. In a top-down view
a vehicle turned by 90 degrees is still a vehicle, so RandomRot90 turns the
training image by 90 degrees left or right with probability p, after the
flips, and moves the boxes exactly. With fliplr = flipud = 0.5 and p = 0.5,
all 8 orientations of an image are equally likely.

install(p) patches YOLODataset.build_transforms so the step is part of every
training pipeline Ultralytics builds, including the rebuild when mosaic is
closed for the last epochs; validation pipelines are left unchanged.
"""
from __future__ import annotations

import random

import numpy as np


class RandomRot90:
    def __init__(self, p: float):
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.p:
            return labels
        img = labels["img"]
        h, w = img.shape[:2]
        k = random.choice((1, 3))
        inst = labels.pop("instances")
        fmt, normalized = inst._bboxes.format, inst.normalized
        inst.convert_bbox(format="xyxy")
        inst.denormalize(w, h)
        b = inst.bboxes
        if k == 1:  # counter-clockwise: (x, y) -> (y, w - x)
            new = np.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)
        else:  # clockwise: (x, y) -> (h - y, x)
            new = np.stack([h - b[:, 3], b[:, 0], h - b[:, 1], b[:, 2]], 1)
        inst._bboxes.bboxes = np.ascontiguousarray(new, dtype=b.dtype)
        if normalized:
            inst.normalize(h, w)  # the rotated image is h wide and w tall
        inst.convert_bbox(format=fmt)
        labels["img"] = np.ascontiguousarray(np.rot90(img, k))
        labels["instances"] = inst
        return labels


def install(p: float) -> None:
    """Add RandomRot90(p) before the final Format step of every training pipeline."""
    if p <= 0:
        return
    from ultralytics.data.dataset import YOLODataset

    original = YOLODataset.build_transforms
    if getattr(original, "rot90_p", None) is not None:
        original = original.original

    def build_transforms(self, hyp=None):
        transforms = original(self, hyp)
        if self.augment:
            transforms.insert(len(transforms.transforms) - 1, RandomRot90(p))
        return transforms

    build_transforms.rot90_p, build_transforms.original = p, original
    YOLODataset.build_transforms = build_transforms
