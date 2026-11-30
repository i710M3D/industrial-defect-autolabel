"""Gradio demo: upload an image -> heatmap and SAM2 mask side by side.

Run: python app/demo.py   (then open http://localhost:7860)
Only categories with fitted weights + thresholds (fit.py + evaluate.py) appear in the dropdown.
"""

import os

import gradio as gr
import numpy as np

from defect_autolabel.config import DATA_ROOT, WEIGHTS_DIR
from defect_autolabel.device import describe, get_device
from defect_autolabel.pipeline import AutoLabeler, weight_paths
from defect_autolabel.refiner import SAM2Refiner
from defect_autolabel.viz import heatmap_overlay, mask_overlay

DEVICE = get_device(os.getenv("DEVICE"))
CATEGORIES = sorted(
    p.name.replace("_patchcore.pt", "") for p in WEIGHTS_DIR.glob("*_patchcore.pt")
    if weight_paths(p.name.replace("_patchcore.pt", ""))[1].exists()
)
_refiner = None  # one SAM2 model shared by all categories
_labelers: dict[str, AutoLabeler] = {}


def get_labeler(category: str) -> AutoLabeler:
    global _refiner
    if category not in _labelers:
        _refiner = _refiner or SAM2Refiner(DEVICE)
        _labelers[category] = AutoLabeler.from_category(category, DEVICE, refiner=_refiner)
    return _labelers[category]


def run(image: np.ndarray, category: str):
    if image is None:
        raise gr.Error("Upload an image first.")
    lab = get_labeler(category)
    pred = lab(image, force_mask=True)  # always show masks, even for images judged "good"
    verdict = "DEFECTIVE" if pred.is_defective else "GOOD"
    info = (f"**{verdict}** - anomaly score {pred.score:.2f} (threshold {lab.th.image:.2f}, chosen on val)  \n"
            f"SAM2 prompts: {len(pred.prompts)} region(s)")
    return (
        heatmap_overlay(image, pred.heatmap, lab.th.vmin, lab.th.vmax),
        mask_overlay(image, pred.threshold_mask, (255, 160, 0)),
        mask_overlay(image, pred.sam_mask, (255, 0, 0)),
        info,
    )


def examples():
    """A few MVTec test images as clickable examples (only if the dataset is present)."""
    out = []
    for c in CATEGORIES:
        test = DATA_ROOT / c / "test"
        if test.is_dir():
            for d in sorted(p for p in test.iterdir() if p.is_dir())[:3]:
                first = next(iter(sorted(d.glob("*.png"))), None)
                if first:
                    out.append([str(first), c])
    return out


with gr.Blocks(title="industrial-defect-autolabel") as demo:
    gr.Markdown("# Industrial defect autolabel\nPatchCore heatmap -> SAM2 mask. No training, "
                f"pretrained models only. Device: `{describe(DEVICE)}`")
    with gr.Row():
        inp = gr.Image(type="numpy", label="input image")
        with gr.Column():
            cat = gr.Dropdown(CATEGORIES, value=CATEGORIES[0] if CATEGORIES else None, label="category model")
            btn = gr.Button("Detect", variant="primary")
            info = gr.Markdown()
    with gr.Row():
        out_heat = gr.Image(label="PatchCore heatmap")
        out_thr = gr.Image(label="threshold mask (baseline)")
        out_sam = gr.Image(label="SAM2 mask")
    btn.click(run, [inp, cat], [out_heat, out_thr, out_sam, info])
    if examples():
        gr.Examples(examples(), [inp, cat])

if __name__ == "__main__":
    if not CATEGORIES:
        raise SystemExit("No fitted category found in weights/. Run scripts/fit.py and scripts/evaluate.py first.")
    demo.launch(server_name=os.getenv("HOST", "127.0.0.1"), server_port=int(os.getenv("PORT", 7860)))
