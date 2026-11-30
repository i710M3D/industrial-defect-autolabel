"""Sanity-check a COCO file with pycocotools and draw its annotations on a few images.

Usage: python scripts/check_coco.py results/bottle/annotations_coco.json --images data/mvtec/bottle/test
"""

import argparse
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from defect_autolabel.data import load_image
from defect_autolabel.viz import mask_overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coco_json")
    ap.add_argument("--images", required=True, help="folder the file_name entries are relative to")
    ap.add_argument("--n", type=int, default=4, help="how many annotated images to draw")
    args = ap.parse_args()

    coco = COCO(args.coco_json)  # fails loudly if the format is broken
    img_ids = coco.getImgIds()
    ann_ids = coco.getAnnIds()
    print(f"images: {len(img_ids)}, annotations: {len(ann_ids)}, categories: {coco.loadCats(coco.getCatIds())}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_anns = [i for i in img_ids if coco.getAnnIds(imgIds=i)][: args.n]
    fig, axes = plt.subplots(1, len(with_anns), figsize=(4 * len(with_anns), 4.3))
    for ax, i in zip(np.atleast_1d(axes), with_anns):
        info = coco.loadImgs(i)[0]
        img = load_image(Path(args.images) / info["file_name"])
        mask = np.zeros(img.shape[:2], bool)
        for a in coco.loadAnns(coco.getAnnIds(imgIds=i)):
            mask |= coco.annToMask(a).astype(bool)  # decode polygons back to a mask
        ax.imshow(mask_overlay(img, mask, (255, 0, 0)))
        ax.set_title(f"{info['file_name']}\nscore {info['anomaly_score']:.1f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    out = Path(args.coco_json).with_name("coco_check.png")
    fig.savefig(out, dpi=70)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
