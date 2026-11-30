"""Detector, pipeline and API tests with tiny fake images (CPU, random backbone weights, stub SAM2)."""

import base64
import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

from defect_autolabel.detector import PatchCoreDetector
from defect_autolabel.pipeline import AutoLabeler, Thresholds


class StubRefiner:
    """Stands in for SAM2: returns the prompt boxes filled in."""

    def refine(self, image, prompts):
        m = np.zeros(image.shape[:2], bool)
        for p in prompts:
            x0, y0, x1, y1 = p.box.astype(int)
            m[y0 : y1 + 1, x0 : x1 + 1] = True
        return m


@pytest.fixture(scope="module")
def detector():
    """PatchCore fitted on 6 random 64x64 'good' images. pre_trained=False -> no download."""
    rng = np.random.default_rng(0)
    goods = [(rng.random((64, 64, 3)) * 40 + 100).astype(np.uint8) for _ in range(6)]
    det = PatchCoreDetector(torch.device("cpu"), image_size=64, pre_trained=False)
    info = det.fit(goods, coreset_ratio=0.5, batch_size=3)
    assert info["memory_bank_size"] > 0
    return det


def defective_image():
    rng = np.random.default_rng(1)
    img = (rng.random((64, 64, 3)) * 40 + 100).astype(np.uint8)
    img[20:36, 20:36] = [255, 0, 0]  # bright red square = defect
    return img


def test_detector_scores_and_heatmap(detector):
    rng = np.random.default_rng(2)
    good = (rng.random((64, 64, 3)) * 40 + 100).astype(np.uint8)
    s_good, h_good = detector.predict(good)
    s_bad, h_bad = detector.predict(defective_image())
    assert h_bad.shape == (64, 64) and h_bad.dtype == np.float32
    assert s_bad > s_good  # the defect is more anomalous
    # the heatmap is hotter on the defect than elsewhere
    assert h_bad[20:36, 20:36].mean() > h_bad[:10, :10].mean()


def test_detector_save_load(detector, tmp_path):
    detector.save(tmp_path / "m.pt")
    det2 = PatchCoreDetector.load(tmp_path / "m.pt", torch.device("cpu"), pre_trained=False)
    assert torch.equal(det2.model.memory_bank, detector.model.memory_bank)


def make_labeler(detector):
    _, heat = detector.predict(defective_image())
    th = Thresholds(image=-1e9, pixel=float(np.percentile(heat, 90)), prompt=float(np.percentile(heat, 90)))
    return AutoLabeler(detector, StubRefiner(), th, category="toy")


def test_pipeline(detector):
    lab = make_labeler(detector)
    pred = lab(defective_image())
    assert pred.is_defective and pred.prompts
    assert pred.sam_mask.any() and pred.threshold_mask.any()
    # with a huge image threshold the image is "good" and masks are empty
    lab.th.image = 1e9
    pred = lab(defective_image())
    assert not pred.is_defective and not pred.sam_mask.any()


def test_api_predict(detector):
    os.environ["SKIP_MODEL_LOAD"] = "1"
    from fastapi.testclient import TestClient

    from app.api import app, get_labeler

    app.dependency_overrides[get_labeler] = lambda: make_labeler(detector)
    buf = io.BytesIO()
    Image.fromarray(defective_image()).save(buf, format="PNG")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert body["is_defective"] and body["coco"]["annotations"]
        mask = np.array(Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"]))))
        assert mask.shape == (64, 64) and mask.max() == 255
        bad = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
        assert bad.status_code == 400
    app.dependency_overrides.clear()
