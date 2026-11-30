"""Figures: image | heatmap | threshold mask | SAM2 mask | ground truth."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np


def heatmap_overlay(image: np.ndarray, heatmap: np.ndarray, vmin: float, vmax: float, alpha=0.5) -> np.ndarray:
    """Color heatmap (jet) blended on the image. vmin/vmax fixed per category so figures are comparable."""
    norm = np.clip((heatmap - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (alpha * color + (1 - alpha) * image).astype(np.uint8)


def mask_overlay(image: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.45) -> np.ndarray:
    """Fill the mask with color and draw its contour."""
    out = image.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def to_png_base64(image: np.ndarray) -> str:
    """RGB uint8 array (or bool mask) -> base64 PNG string (for the JSON API)."""
    import base64

    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    elif image.ndim == 3:
        image = image[..., ::-1]  # RGB -> BGR for OpenCV
    ok, buf = cv2.imencode(".png", image)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def save_panel(path, image, heatmap, thr_mask, sam_mask, gt, vmin, vmax, title="", prompts=None, ious=None):
    """Save the 5-panel comparison figure."""
    heat = heatmap_overlay(image, heatmap, vmin, vmax)
    if prompts:  # draw SAM2 prompts on the heatmap panel
        for p in prompts:
            x0, y0, x1, y1 = p.box.astype(int)
            cv2.rectangle(heat, (x0, y0), (x1, y1), (255, 255, 255), 3)
            cv2.circle(heat, tuple(p.point.astype(int)), 10, (0, 255, 0), -1)

    thr_title, sam_title = "threshold mask", "SAM2 mask"
    if ious:
        thr_title += f"\nIoU {ious[0]:.2f}"
        sam_title += f"\nIoU {ious[1]:.2f}"
    panels = [
        (image, "image"),
        (heat, "heatmap + prompts"),
        (mask_overlay(image, thr_mask, (255, 160, 0)), thr_title),
        (mask_overlay(image, sam_mask, (255, 0, 0)), sam_title),
        (mask_overlay(image, gt, (0, 200, 0)), "ground truth"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    for ax, (img, t) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))  # leave room for the suptitle
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
