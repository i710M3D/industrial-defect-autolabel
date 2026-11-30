"""Turn a PatchCore heatmap into SAM2 prompts.

For every hot region (connected component of heatmap >= threshold):
    box   = bounding box of the region (slightly padded)
    point = location of the heatmap peak inside that region (positive click)
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Prompt:
    box: np.ndarray  # [x0, y0, x1, y1] in pixels
    point: np.ndarray  # [x, y] in pixels (heatmap peak)
    peak: float  # heatmap value at the peak
    area: int  # region area in pixels


MIN_REGION_FRAC = 0.0002  # regions smaller than this fraction of the image are treated as noise


def remove_small_regions(mask: np.ndarray, min_area_frac: float = MIN_REGION_FRAC) -> np.ndarray:
    """Drop connected regions smaller than min_area_frac * image area (speckles).

    Applied to BOTH threshold masks and SAM2 masks, in evaluation and in autolabel,
    so the comparison is fair and the exported labels are exactly what was evaluated.
    """
    min_area = min_area_frac * mask.size
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def threshold_mask(heatmap: np.ndarray, threshold: float) -> np.ndarray:
    """Baseline mask: plain heatmap thresholding (small speckles removed)."""
    return remove_small_regions(heatmap >= threshold)


def heatmap_to_prompts(
    heatmap: np.ndarray,
    threshold: float,
    min_area_frac: float = 0.0005,
    pad_frac: float = 0.05,
    max_regions: int = 5,
) -> list[Prompt]:
    """One prompt per hot region, hottest region first.

    min_area_frac: drop regions smaller than this fraction of the image (noise)
    pad_frac:      grow each box by this fraction of its size on every side
    max_regions:   keep at most this many regions
    """
    h, w = heatmap.shape
    binary = (heatmap >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    prompts = []
    for i in range(1, n):  # label 0 = background
        x, y, bw, bh, area = stats[i]
        if area < min_area_frac * h * w:
            continue
        region = labels == i
        masked = np.where(region, heatmap, -np.inf)
        py, px = np.unravel_index(np.argmax(masked), masked.shape)
        px_pad, py_pad = int(bw * pad_frac), int(bh * pad_frac)
        box = np.array([
            max(x - px_pad, 0), max(y - py_pad, 0),
            min(x + bw + px_pad, w - 1), min(y + bh + py_pad, h - 1),
        ], dtype=np.float32)
        prompts.append(Prompt(box, np.array([px, py], dtype=np.float32), float(heatmap[py, px]), int(area)))

    prompts.sort(key=lambda p: p.peak, reverse=True)
    return prompts[:max_regions]
