"""Full inference pipeline used by autolabel.py, the API and the Gradio demo.

image -> PatchCore (score, heatmap)
      -> score >= image threshold ?  no  -> "good", empty mask
                                     yes -> prompts from heatmap -> SAM2 mask
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import WEIGHTS_DIR
from .detector import PatchCoreDetector
from .prompts import Prompt, heatmap_to_prompts, threshold_mask
from .refiner import SAM2Refiner


@dataclass
class Thresholds:
    """All chosen on the validation split by evaluate.py."""
    image: float  # image anomaly score threshold
    pixel: float  # heatmap threshold for the baseline mask
    prompt: float  # heatmap threshold used to build SAM2 prompts
    vmin: float = 0.0  # heatmap color range for display only
    vmax: float = 1.0

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Thresholds":
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class Prediction:
    score: float
    is_defective: bool
    heatmap: np.ndarray  # float32 (H, W)
    threshold_mask: np.ndarray  # bool (H, W), baseline
    sam_mask: np.ndarray  # bool (H, W), SAM2 refined
    prompts: list[Prompt] = field(default_factory=list)


def weight_paths(category: str, weights_dir: Path = WEIGHTS_DIR) -> tuple[Path, Path]:
    return weights_dir / f"{category}_patchcore.pt", weights_dir / f"{category}_thresholds.json"


class AutoLabeler:
    def __init__(self, detector, refiner, thresholds: Thresholds, category: str = "defect"):
        self.detector = detector
        self.refiner = refiner
        self.th = thresholds
        self.category = category

    @classmethod
    def from_category(cls, category: str, device: torch.device, weights_dir: Path = WEIGHTS_DIR,
                      refiner: SAM2Refiner | None = None):
        """Load the fitted PatchCore + thresholds of a category (run fit.py and evaluate.py first).

        Pass an existing `refiner` to share one SAM2 model between several categories.
        """
        model_path, th_path = weight_paths(category, weights_dir)
        for p in (model_path, th_path):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing: run scripts/fit.py and scripts/evaluate.py for '{category}'")
        refiner = refiner or SAM2Refiner(device)
        return cls(PatchCoreDetector.load(model_path, device), refiner, Thresholds.load(th_path), category)

    def __call__(self, image: np.ndarray, force_mask: bool = False) -> Prediction:
        """force_mask=True computes masks even if the image is classified as good."""
        score, heatmap = self.detector.predict(image)
        is_def = score >= self.th.image
        empty = np.zeros(image.shape[:2], dtype=bool)
        if not (is_def or force_mask):
            return Prediction(score, False, heatmap, empty, empty)
        prompts = heatmap_to_prompts(heatmap, self.th.prompt)
        return Prediction(
            score, bool(is_def), heatmap,
            threshold_mask(heatmap, self.th.pixel),
            self.refiner.refine(image, prompts),
            prompts,
        )
