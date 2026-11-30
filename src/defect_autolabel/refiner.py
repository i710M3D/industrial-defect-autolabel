"""SAM2 mask refinement, prompted from the PatchCore heatmap (pretrained SAM2.1, no fine-tuning)."""

import numpy as np
import torch

from .config import SAM2_MODEL_ID
from .prompts import Prompt, remove_small_regions


class SAM2Refiner:
    def __init__(self, device: torch.device, model_id: str = SAM2_MODEL_ID):
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # lazy: heavy import

        self.device = device
        # Downloads the checkpoint from the Hugging Face Hub on first use.
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=str(device))
        self._shape = None

    @torch.inference_mode()
    def set_image(self, image: np.ndarray) -> None:
        """Compute the SAM2 image embedding once; reused by every masks_for() call."""
        self.predictor.set_image(image)
        self._shape = image.shape[:2]

    @torch.inference_mode()
    def masks_for(self, prompts: list[Prompt]) -> np.ndarray:
        """Union of SAM2 masks, one SAM2 call per prompt (box + positive peak point). bool (H, W)."""
        union = np.zeros(self._shape, dtype=bool)
        for p in prompts:
            masks, _, _ = self.predictor.predict(
                point_coords=p.point[None, :],
                point_labels=np.array([1]),
                box=p.box,
                multimask_output=False,  # box + point is unambiguous -> single mask
            )
            union |= masks[0] > 0
        return remove_small_regions(union)  # drop SAM2 speckles

    def refine(self, image: np.ndarray, prompts: list[Prompt]) -> np.ndarray:
        """Convenience: set_image + masks_for. No prompts -> empty mask (SAM2 is not called)."""
        if not prompts:
            return np.zeros(image.shape[:2], dtype=bool)
        self.set_image(image)
        return self.masks_for(prompts)
