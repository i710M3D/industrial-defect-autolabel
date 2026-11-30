"""Shared fixtures: small fake images and a fake MVTec folder. No dataset or weights needed."""

import numpy as np
import pytest
from PIL import Image


def blob_heatmap(h=64, w=64, centers=((20, 20),), sigma=4.0) -> np.ndarray:
    """Synthetic heatmap: Gaussian blobs (peak 1.0) on a zero background."""
    yy, xx = np.mgrid[:h, :w]
    heat = np.zeros((h, w), np.float32)
    for cy, cx in centers:
        heat = np.maximum(heat, np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)))
    return heat


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def fake_mvtec(tmp_path, rng):
    """Minimal MVTec-like folder: 1 category, 2 defect types, masks for defects."""
    root = tmp_path / "mvtec"
    cat = root / "toy"
    layout = {"train/good": 6, "test/good": 10, "test/scratch": 10, "test/dent": 10}
    for sub, n in layout.items():
        d = cat / sub
        d.mkdir(parents=True)
        for i in range(n):
            img = (rng.random((32, 32, 3)) * 50 + 100).astype(np.uint8)
            Image.fromarray(img).save(d / f"{i:03d}.png")
            defect = sub.split("/")[1]
            if sub.startswith("test") and defect != "good":
                m = np.zeros((32, 32), np.uint8)
                m[10:20, 10:20] = 255
                (cat / "ground_truth" / defect).mkdir(parents=True, exist_ok=True)
                Image.fromarray(m).save(cat / "ground_truth" / defect / f"{i:03d}_mask.png")
    return root
