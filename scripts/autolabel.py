"""Automatically annotate defects in a folder of images and write a COCO json.

Usage:
    python scripts/autolabel.py --category bottle                       # MVTec test images of the category
    python scripts/autolabel.py --category bottle --input my_images/ --output out/coco.json
    python scripts/autolabel.py --category bottle --mask-source threshold   # baseline masks instead of SAM2

Requires scripts/fit.py and scripts/evaluate.py to have been run (weights + thresholds).
"""

import argparse
import time
from pathlib import Path

from defect_autolabel.coco import CocoWriter
from defect_autolabel.config import DATA_ROOT, RESULTS_DIR
from defect_autolabel.data import load_image
from defect_autolabel.device import describe, get_device
from defect_autolabel.pipeline import AutoLabeler

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle", help="which fitted model to use")
    ap.add_argument("--input", default=None, help="image file or folder (default: MVTec <category>/test)")
    ap.add_argument("--output", default=None, help="COCO json path (default: results/<category>/annotations_coco.json)")
    ap.add_argument("--mask-source", choices=["sam2", "threshold"], default="sam2")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    root = Path(args.input) if args.input else DATA_ROOT / args.category / "test"
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"no images found in {root}")
    out = Path(args.output) if args.output else RESULTS_DIR / args.category / "annotations_coco.json"

    device = get_device(args.device)
    print(f"device: {describe(device)} | {len(files)} images | masks from {args.mask_source}")
    labeler = AutoLabeler.from_category(args.category, device)
    writer = CocoWriter(description=f"{args.category}: PatchCore + {args.mask_source} masks")

    t0 = time.time()
    base = root if root.is_dir() else root.parent
    for f in files:
        pred = labeler(load_image(f))
        mask = pred.sam_mask if args.mask_source == "sam2" else pred.threshold_mask
        writer.add(f.relative_to(base).as_posix(), mask, pred.score, pred.is_defective)
    writer.save(out)

    n_def = sum(im["is_defective"] for im in writer.data["images"])
    print(f"{len(files)} images ({n_def} flagged defective), {len(writer.data['annotations'])} annotations "
          f"in {time.time() - t0:.1f}s")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
