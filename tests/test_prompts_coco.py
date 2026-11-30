import json

import numpy as np
from pycocotools.coco import COCO

from conftest import blob_heatmap
from defect_autolabel.coco import CocoWriter, mask_to_annotations
from defect_autolabel.prompts import heatmap_to_prompts, remove_small_regions, threshold_mask


def test_prompts_one_per_blob_hottest_first():
    heat = blob_heatmap(centers=((15, 15), (45, 45)))
    heat[45 - 6 : 45 + 7, 45 - 6 : 45 + 7] *= 0.8  # second blob slightly cooler
    prompts = heatmap_to_prompts(heat, threshold=0.5)
    assert len(prompts) == 2
    assert prompts[0].peak >= prompts[1].peak
    x, y = prompts[0].point
    assert (x, y) == (15, 15)  # peak location in (x, y) order
    x0, y0, x1, y1 = prompts[0].box
    assert x0 <= 15 <= x1 and y0 <= 15 <= y1


def test_no_prompts_when_cold():
    assert heatmap_to_prompts(blob_heatmap(), threshold=2.0) == []


def test_remove_small_regions():
    m = np.zeros((100, 100), bool)
    m[10:30, 10:30] = True  # 400 px, kept
    m[80, 80] = True  # 1 px speckle, removed
    out = remove_small_regions(m, min_area_frac=0.001)  # 10 px minimum
    assert out[20, 20] and not out[80, 80]
    assert threshold_mask(blob_heatmap(), 0.5).any()


def test_mask_to_annotations_regions():
    m = np.zeros((64, 64), bool)
    m[5:15, 5:25] = True
    m[40:50, 40:50] = True
    anns = mask_to_annotations(m)
    assert len(anns) == 2
    assert sorted(a["bbox"] for a in anns) == [[5, 5, 20, 10], [40, 40, 10, 10]]
    assert sorted(a["area"] for a in anns) == [100, 200]


def test_coco_roundtrip_with_pycocotools(tmp_path):
    m = np.zeros((64, 64), bool)
    m[10:30, 20:40] = True
    w = CocoWriter()
    w.add("defect.png", m, score=3.5, is_defective=True)
    w.add("good.png", np.zeros((64, 64), bool), score=0.4, is_defective=False)
    path = tmp_path / "coco.json"
    w.save(path)

    coco = COCO(str(path))
    assert len(coco.getImgIds()) == 2 and len(coco.getAnnIds()) == 1
    ann = coco.loadAnns(coco.getAnnIds(imgIds=1))[0]
    decoded = coco.annToMask(ann).astype(bool)
    iou = (decoded & m).sum() / (decoded | m).sum()
    assert iou > 0.9  # polygon round-trip keeps the shape
    assert json.loads(path.read_text())["images"][0]["anomaly_score"] == 3.5
