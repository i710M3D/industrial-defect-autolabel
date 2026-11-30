"""Convert binary defect masks into a COCO-format annotation file.

One annotation per connected region of the mask:
    segmentation : polygon(s) [[x1, y1, x2, y2, ...]]  (outer contour; holes are not kept)
    bbox         : [x, y, width, height]
    area         : number of mask pixels in the region
    score        : image anomaly score (PatchCore)
The method is unsupervised, so there is a single category: "defect".
"""

import datetime
import json
from pathlib import Path

import cv2
import numpy as np


def mask_to_annotations(mask: np.ndarray, min_area: int = 10) -> list[dict]:
    """Bool mask (H, W) -> list of {segmentation, bbox, area} (one per connected region)."""
    anns = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        region = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = [c.flatten().astype(float).tolist() for c in contours if len(c) >= 3]
        if not polys:
            continue
        anns.append({"segmentation": polys, "bbox": [x, y, w, h], "area": area, "iscrowd": 0})
    return anns


class CocoWriter:
    """Accumulate images + annotations, then save one COCO json."""

    def __init__(self, category_name: str = "defect", supercategory: str = "anomaly", description: str = ""):
        self.data = {
            "info": {
                "description": description or "Automatic defect annotations (PatchCore + SAM2)",
                "version": "1.0",
                "date_created": datetime.datetime.now().isoformat(timespec="seconds"),
            },
            "licenses": [],
            "categories": [{"id": 1, "name": category_name, "supercategory": supercategory}],
            "images": [],
            "annotations": [],
        }

    def add(self, file_name: str, mask: np.ndarray, score: float, is_defective: bool) -> list[dict]:
        """Add one image and its mask. Returns the annotations created for it."""
        image_id = len(self.data["images"]) + 1
        h, w = mask.shape
        self.data["images"].append({
            "id": image_id, "file_name": file_name, "height": h, "width": w,
            "anomaly_score": round(float(score), 4), "is_defective": bool(is_defective),
        })
        anns = []
        for a in mask_to_annotations(mask):
            a.update(id=len(self.data["annotations"]) + 1, image_id=image_id, category_id=1,
                     score=round(float(score), 4))
            self.data["annotations"].append(a)
            anns.append(a)
        return anns

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.data))
