"""Fit PatchCore on the GOOD training images of one MVTec category.

Usage: python scripts/fit.py --category bottle [--device cpu]
Writes: weights/<category>_patchcore.pt
"""

import argparse
import json

import torch

from defect_autolabel.config import CORESET_RATIO, DATA_ROOT, SEED, WEIGHTS_DIR
from defect_autolabel.data import list_samples, load_image
from defect_autolabel.detector import PatchCoreDetector
from defect_autolabel.device import describe, get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--coreset-ratio", type=float, default=CORESET_RATIO)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    # coreset selection starts from a random patch: fix the seed so results are reproducible
    torch.manual_seed(SEED)
    device = get_device(args.device)
    print(f"device: {describe(device)}")

    train = list_samples(args.data_root, args.category, "train")
    assert all(s.label == 0 for s in train), "train split must contain only good images"
    images = (load_image(f"{args.data_root}/{s.path}") for s in train)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    detector = PatchCoreDetector(device)
    info = detector.fit(images, coreset_ratio=args.coreset_ratio, batch_size=args.batch_size)
    info.update(category=args.category, coreset_ratio=args.coreset_ratio, device=describe(device))
    if device.type == "cuda":
        info["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    out = WEIGHTS_DIR / f"{args.category}_patchcore.pt"
    detector.save(out, extra=info)
    print(json.dumps(info, indent=2))
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
