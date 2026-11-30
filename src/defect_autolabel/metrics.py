"""Evaluation metrics and threshold selection.

Detection : image AUROC, pixel AUROC, PRO (AUPRO up to 30% FPR, anomalib implementation)
Masks     : IoU and Dice per image
Thresholds: always chosen on the validation split (see evaluate.py)
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------- detection
def image_auroc(labels, scores) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def pixel_auroc(gt_masks: np.ndarray, heatmaps: np.ndarray) -> float:
    """gt_masks: (N, H, W) bool, heatmaps: (N, H, W) float."""
    return float(roc_auc_score(gt_masks.ravel().astype(np.uint8), heatmaps.ravel()))


def pro_score(gt_masks: np.ndarray, heatmaps: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Per-Region Overlap, normalized area under the PRO curve up to `fpr_limit` (anomalib)."""
    from anomalib.metrics.aupro import _AUPRO  # imported lazily (heavy import)

    metric = _AUPRO(fpr_limit=fpr_limit)
    metric.update(torch.from_numpy(heatmaps).float(), torch.from_numpy(gt_masks.astype(np.int64)))
    return float(metric.compute())


# -------------------------------------------------------------------- masks
def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union of two bool masks. Both empty -> 1.0."""
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice (F1) of two bool masks. Both empty -> 1.0."""
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2 * np.logical_and(pred, gt).sum() / total)


# --------------------------------------------------------------- thresholds
def best_f1_threshold(labels, scores) -> tuple[float, float]:
    """Image threshold that maximizes F1 (defective = positive). Returns (threshold, f1)."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    best_t, best_f1 = float(scores.max()), -1.0
    for t in np.unique(scores):  # every observed score is a candidate
        pred = scores >= t
        tp = np.sum(pred & labels)
        fp = np.sum(pred & ~labels)
        fn = np.sum(~pred & labels)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def best_dice_threshold(heatmaps: list[np.ndarray], gts: list[np.ndarray], n_steps: int = 100,
                        mask_fn=lambda h, t: h >= t) -> tuple[float, float]:
    """Pixel threshold that maximizes mean per-image Dice. Returns (threshold, mean dice).

    mask_fn(heatmap, t) -> bool mask; pass the same function used at inference time.
    """
    lo = min(float(h.min()) for h in heatmaps)
    hi = max(float(h.max()) for h in heatmaps)
    best_t, best_d = hi, -1.0
    for t in np.linspace(lo, hi, n_steps):
        d = float(np.mean([dice(mask_fn(h, t), g) for h, g in zip(heatmaps, gts)]))
        if d > best_d:
            best_t, best_d = float(t), d
    return best_t, best_d


def binary_stats(labels, preds) -> dict:
    """Accuracy / precision / recall / F1 for image-level decisions."""
    labels = np.asarray(labels).astype(bool)
    preds = np.asarray(preds).astype(bool)
    tp, fp = int(np.sum(preds & labels)), int(np.sum(preds & ~labels))
    fn, tn = int(np.sum(~preds & labels)), int(np.sum(~preds & ~labels))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "accuracy": (tp + tn) / max(len(labels), 1),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
