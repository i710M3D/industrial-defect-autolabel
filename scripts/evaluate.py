"""Evaluate detection + masks on the held-out test split. All thresholds are picked on the val split.

Usage: python scripts/evaluate.py --category bottle [--no-sam] [--device cpu]

Writes:
    results/<category>/metrics.json      all metrics
    results/<category>/per_image.csv     one row per test image
    results/<category>/figures/*.png     image | heatmap | threshold mask | SAM2 mask | GT
    weights/<category>_thresholds.json   thresholds used by autolabel / API / demo
"""

import argparse
import csv
import json
import time

import cv2
import numpy as np
import torch

from defect_autolabel import metrics as M
from defect_autolabel.config import DATA_ROOT, IMAGE_SIZE, RESULTS_DIR
from defect_autolabel.data import count_by_type, get_split, load_image, load_mask
from defect_autolabel.detector import PatchCoreDetector
from defect_autolabel.device import describe, get_device
from defect_autolabel.pipeline import Thresholds, weight_paths
from defect_autolabel.prompts import heatmap_to_prompts, threshold_mask
from defect_autolabel.viz import save_panel

# SAM2 prompt threshold = factor * pixel threshold; the factor is chosen on val.
PROMPT_FACTORS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]


def run_detector(detector, samples, data_root):
    """Predict every sample. Returns list of dicts with image, score, heatmap, gt mask."""
    out = []
    for s in samples:
        img = load_image(f"{data_root}/{s.path}")
        gt = load_mask(f"{data_root}/{s.mask_path}" if s.mask_path else None, img.shape[:2])
        score, heat = detector.predict(img)
        out.append({"sample": s, "image": img, "score": score, "heatmap": heat, "gt": gt})
    return out


def detection_metrics(preds) -> dict:
    """Image AUROC, pixel AUROC and PRO. Pixel metrics at the model resolution (256x256)."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    heat = np.stack([cv2.resize(p["heatmap"], size, interpolation=cv2.INTER_AREA) for p in preds])
    gts = np.stack([cv2.resize(p["gt"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for p in preds])
    return {
        "image_auroc": M.image_auroc([p["sample"].label for p in preds], [p["score"] for p in preds]),
        "pixel_auroc": M.pixel_auroc(gts, heat),
        "pro": M.pro_score(gts, heat),
    }


def choose_prompt_factor(refiner, val_defective, t_pix):
    """Grid-search the prompt threshold factor on defective val images (max mean SAM2 Dice)."""
    dices = {f: [] for f in PROMPT_FACTORS}
    for p in val_defective:
        refiner.set_image(p["image"])  # one embedding per image, reused for all factors
        for f in PROMPT_FACTORS:
            prompts = heatmap_to_prompts(p["heatmap"], f * t_pix)
            mask = refiner.masks_for(prompts) if prompts else np.zeros_like(p["gt"])
            dices[f].append(M.dice(mask, p["gt"]))
    mean = {f: float(np.mean(d)) for f, d in dices.items()}
    best = max(mean, key=mean.get)
    return best, mean


def mean_of(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-sam", action="store_true", help="skip SAM2 (threshold masks only)")
    ap.add_argument("--n-figures", type=int, default=3, help="best/worst SAM2 examples to save")
    args = ap.parse_args()

    device = get_device(args.device)
    print(f"device: {describe(device)}")
    model_path, th_path = weight_paths(args.category)
    detector = PatchCoreDetector.load(model_path, device)
    split = get_split(args.data_root, args.category)
    print(f"val: {count_by_type(split['val'])}\ntest: {count_by_type(split['test'])}")

    # ---------------------------------------------------------- 1) PatchCore
    t0 = time.time()
    val = run_detector(detector, split["val"], args.data_root)
    test = run_detector(detector, split["test"], args.data_root)
    pc_ms = 1000 * (time.time() - t0) / (len(val) + len(test))
    print(f"PatchCore: {pc_ms:.0f} ms/image")

    # ------------------------------------------- 2) thresholds (val ONLY)
    val_def = [p for p in val if p["sample"].label == 1]
    t_img, val_f1 = M.best_f1_threshold([p["sample"].label for p in val], [p["score"] for p in val])
    t_pix, val_dice_thr = M.best_dice_threshold([p["heatmap"] for p in val_def], [p["gt"] for p in val_def],
                                                mask_fn=threshold_mask)
    all_val_heat = np.concatenate([p["heatmap"].ravel()[::50] for p in val])
    vmin, vmax = float(np.percentile(all_val_heat, 1)), float(np.percentile(all_val_heat, 99.9))

    refiner, factor, factor_search = None, 1.0, {}
    if not args.no_sam:
        from defect_autolabel.refiner import SAM2Refiner

        refiner = SAM2Refiner(device)
        factor, factor_search = choose_prompt_factor(refiner, val_def, t_pix)
    th = Thresholds(image=t_img, pixel=t_pix, prompt=factor * t_pix, vmin=vmin, vmax=vmax)
    th.save(th_path)
    print(f"thresholds (from val): image={t_img:.3f} (val F1 {val_f1:.3f}), pixel={t_pix:.3f} "
          f"(val Dice {val_dice_thr:.3f}), prompt factor={factor}")

    # ------------------------------------------------- 3) masks on test
    rows, sam_ms = [], []
    for p in test:
        s, img, heat, gt = p["sample"], p["image"], p["heatmap"], p["gt"]
        pred_def = p["score"] >= t_img
        thr_mask = threshold_mask(heat, t_pix)
        prompts = heatmap_to_prompts(heat, th.prompt)
        sam_mask = None
        if refiner is not None:
            t1 = time.time()
            sam_mask = refiner.refine(img, prompts)
            if device.type == "cuda":
                torch.cuda.synchronize()
            sam_ms.append(1000 * (time.time() - t1))
        p.update(thr_mask=thr_mask, sam_mask=sam_mask, prompts=prompts)
        rows.append({
            "path": s.path, "defect_type": s.defect_type, "label": s.label, "score": p["score"],
            "pred_defective": int(pred_def), "n_prompts": len(prompts),
            "gt_area_frac": float(gt.mean()),
            # mask quality on defective images (no image gating)
            "iou_thr": M.iou(thr_mask, gt) if s.label else None,
            "dice_thr": M.dice(thr_mask, gt) if s.label else None,
            "iou_sam": M.iou(sam_mask, gt) if (s.label and sam_mask is not None) else None,
            "dice_sam": M.dice(sam_mask, gt) if (s.label and sam_mask is not None) else None,
            # pipeline: image gate first, then mask (missed defect -> empty mask)
            "pipe_dice_thr": M.dice(thr_mask & pred_def, gt) if s.label else None,
            "pipe_dice_sam": M.dice(sam_mask & pred_def, gt) if (s.label and sam_mask is not None) else None,
        })

    def_rows = [r for r in rows if r["label"] == 1]
    good = [p for p in test if p["sample"].label == 0]
    mask_quality = {
        "n_defective": len(def_rows),
        "threshold": {"iou": mean_of(def_rows, "iou_thr"), "dice": mean_of(def_rows, "dice_thr")},
        "sam2": {"iou": mean_of(def_rows, "iou_sam"), "dice": mean_of(def_rows, "dice_sam")},
        "per_defect_type": {},
    }
    if refiner is not None:
        mask_quality["sam2_better_iou_count"] = sum(r["iou_sam"] > r["iou_thr"] for r in def_rows)
        mask_quality["sam2_worse_iou_count"] = sum(r["iou_sam"] < r["iou_thr"] for r in def_rows)
    for d in sorted({r["defect_type"] for r in def_rows}):
        sub = [r for r in def_rows if r["defect_type"] == d]
        mask_quality["per_defect_type"][d] = {
            "n": len(sub),
            "iou_thr": mean_of(sub, "iou_thr"), "dice_thr": mean_of(sub, "dice_thr"),
            "iou_sam": mean_of(sub, "iou_sam"), "dice_sam": mean_of(sub, "dice_sam"),
        }

    labels = [p["sample"].label for p in test]
    preds = [p["score"] >= t_img for p in test]
    pipeline = {
        "image_classification": M.binary_stats(labels, preds),
        "dice_thr": mean_of(def_rows, "pipe_dice_thr"),
        "dice_sam": mean_of(def_rows, "pipe_dice_sam"),
        # good test images that would get a (wrong) non-empty label
        "good_images_with_mask_thr": sum(bool((p["thr_mask"]).any()) and p["score"] >= t_img for p in good),
        "good_images_with_mask_sam": (sum(bool(p["sam_mask"].any()) and p["score"] >= t_img for p in good)
                                      if refiner is not None else None),
        "n_good": len(good),
    }

    results = {
        "category": args.category,
        "device": describe(device),
        "split": {"val": len(val), "test": len(test), "val_counts": count_by_type(split["val"]),
                  "test_counts": count_by_type(split["test"])},
        "thresholds_from_val": {**th.__dict__, "prompt_factor": factor, "val_image_f1": val_f1,
                                "val_dice_threshold_mask": val_dice_thr,
                                "val_dice_sam_by_factor": factor_search},
        "detection": detection_metrics(test),
        "mask_quality_defective_images": mask_quality,
        "pipeline": pipeline,
        "timing_ms_per_image": {"patchcore": round(pc_ms, 1),
                                "sam2": round(float(np.mean(sam_ms)), 1) if sam_ms else None},
    }

    # ------------------------------------------------------------ 4) save
    out_dir = RESULTS_DIR / args.category
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if refiner is not None:
        # figures: first example of each defect type + biggest SAM2 gains and losses + one good image
        test_def = [p for p in test if p["sample"].label == 1]
        gain = lambda p: M.iou(p["sam_mask"], p["gt"]) - M.iou(p["thr_mask"], p["gt"])
        picks = {}
        for d in sorted({p["sample"].defect_type for p in test_def}):
            picks[f"type_{d}"] = next(p for p in test_def if p["sample"].defect_type == d)
        ranked = sorted(test_def, key=gain)
        for i, p in enumerate(ranked[::-1][: args.n_figures]):
            picks[f"sam2_gain_{i}"] = p
        for i, p in enumerate(ranked[: args.n_figures]):
            picks[f"sam2_loss_{i}"] = p
        if good:
            picks["good_0"] = good[0]
        for name, p in picks.items():
            s = p["sample"]
            ious = (M.iou(p["thr_mask"], p["gt"]), M.iou(p["sam_mask"], p["gt"]))
            save_panel(out_dir / "figures" / f"{name}.png", p["image"], p["heatmap"], p["thr_mask"],
                       p["sam_mask"], p["gt"], vmin, vmax,
                       title=f"{args.category} / {s.defect_type} / {s.path.split('/')[-1]}  score={p['score']:.2f}",
                       prompts=p["prompts"], ious=ious if s.label else None)

    summary = {k: results[k] for k in ("detection", "timing_ms_per_image")}
    summary["mask_quality"] = {k: v for k, v in mask_quality.items() if k != "per_defect_type"}
    summary["per_defect_type"] = mask_quality["per_defect_type"]
    summary["pipeline"] = pipeline
    print(json.dumps(summary, indent=2))
    print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
