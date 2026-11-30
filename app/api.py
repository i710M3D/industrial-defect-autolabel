"""FastAPI endpoint: upload an image -> anomaly score, heatmap, mask, COCO annotation.

Run:   uvicorn app.api:app --port 8000
       (env CATEGORY=bottle, DEVICE=cuda|cpu, MASK_SOURCE=sam2|threshold)
Call:  curl -F "file=@image.png" http://localhost:8000/predict
"""

import io
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from defect_autolabel.coco import CocoWriter
from defect_autolabel.device import get_device
from defect_autolabel.viz import heatmap_overlay, to_png_base64

CATEGORY = os.getenv("CATEGORY", "bottle")
STATE: dict = {}  # holds the loaded AutoLabeler


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once at startup (skipped in tests, where get_labeler is overridden).
    if os.getenv("SKIP_MODEL_LOAD") != "1":
        from defect_autolabel.pipeline import AutoLabeler

        STATE["labeler"] = AutoLabeler.from_category(CATEGORY, get_device(os.getenv("DEVICE")))
    yield
    STATE.clear()


app = FastAPI(title="industrial-defect-autolabel", version="0.1.0", lifespan=lifespan)


def get_labeler():
    if "labeler" not in STATE:
        raise HTTPException(503, "model not loaded")
    return STATE["labeler"]


@app.get("/health")
def health():
    return {"status": "ok", "category": CATEGORY, "model_loaded": "labeler" in STATE}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mask_source: str = Query(os.getenv("MASK_SOURCE", "sam2"), pattern="^(sam2|threshold)$"),
    labeler=Depends(get_labeler),
):
    try:
        image = np.array(Image.open(io.BytesIO(await file.read())).convert("RGB"))
    except Exception:
        raise HTTPException(400, "could not read the uploaded file as an image")

    pred = labeler(image)
    mask = pred.sam_mask if mask_source == "sam2" else pred.threshold_mask

    coco = CocoWriter(description=f"{labeler.category}: PatchCore + {mask_source}")
    coco.add(file.filename or "upload.png", mask, pred.score, pred.is_defective)

    th = labeler.th
    return {
        "category": labeler.category,
        "anomaly_score": round(pred.score, 4),
        "image_threshold": round(th.image, 4),
        "is_defective": pred.is_defective,
        "mask_source": mask_source,
        "mask_area_fraction": round(float(mask.mean()), 6),
        "heatmap_png_base64": to_png_base64(heatmap_overlay(image, pred.heatmap, th.vmin, th.vmax)),
        "mask_png_base64": to_png_base64(mask),
        "coco": coco.data,
    }
