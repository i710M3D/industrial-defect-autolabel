"""PatchCore anomaly detector (anomalib's PatchcoreModel, used without the Lightning Engine).

Why not anomalib's Engine? The Engine makes its own validation split, normalizes
scores and picks thresholds itself. We want full control over those (thresholds
are chosen on our own validation split), so we drive the torch model directly:

    fit:      model.train() -> forward good images (embeddings are stored)
              -> subsample_embedding() builds the coreset memory bank
    predict:  model.eval()  -> forward returns pred_score + anomaly_map

Nothing is trained: the WideResNet50 backbone is frozen (ImageNet weights) and
kept in eval mode, so even BatchNorm statistics never change.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from anomalib.models.components import KCenterGreedy
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

from .config import CORESET_RATIO, IMAGE_SIZE

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class PatchCoreDetector:
    def __init__(
        self,
        device: torch.device,
        backbone: str = "wide_resnet50_2",
        layers: tuple[str, ...] = ("layer2", "layer3"),
        image_size: int = IMAGE_SIZE,
        num_neighbors: int = 9,
        pre_trained: bool = True,  # False only in tests (no weight download)
    ):
        self.device = device
        self.config = {
            "backbone": backbone,
            "layers": list(layers),
            "image_size": image_size,
            "num_neighbors": num_neighbors,
        }
        self.model = PatchcoreModel(
            layers=list(layers), backbone=backbone, pre_trained=pre_trained, num_neighbors=num_neighbors
        ).to(device)
        self.model.eval()

    # ------------------------------------------------------------------ helpers
    def preprocess(self, images: list[np.ndarray]) -> torch.Tensor:
        """RGB uint8 images -> normalized (B, 3, S, S) tensor (same as anomalib default pre-processor)."""
        size = self.config["image_size"]
        batch = []
        for img in images:
            t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            t = F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            batch.append(t)
        x = torch.cat(batch)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.to(self.device)

    # ---------------------------------------------------------------------- fit
    @torch.no_grad()
    def fit(self, images, coreset_ratio: float = CORESET_RATIO, batch_size: int = 16) -> dict:
        """Build the memory bank from good images. `images` = iterable of RGB uint8 arrays."""
        images = list(images)
        t0 = time.time()
        self.model.train()  # train mode = "store embeddings" in PatchcoreModel.forward
        self.model.feature_extractor.eval()  # keep the backbone frozen (BatchNorm stats unchanged)
        store = self.model.embedding_store  # PatchcoreModel appends each batch's embeddings here
        for i in range(0, len(images), batch_size):
            self.model(self.preprocess(images[i : i + batch_size]))
            store[-1] = store[-1].cpu()  # keep collected embeddings in CPU RAM, not GPU memory
        n_patches = sum(e.shape[0] for e in store)
        t_embed = time.time() - t0

        # k-center-greedy coreset (same as PatchcoreModel.subsample_embedding), but memory-friendly:
        # anomalib stacks the list on the GPU while the list still exists (2x memory), which overflows
        # a 6 GB GPU on larger categories (e.g. hazelnut: 400k x 1536 floats = 2.5 GB).
        bank = torch.vstack(store)
        store.clear()
        bank = bank.to(self.device)
        self.model.memory_bank = KCenterGreedy(embedding=bank, sampling_ratio=coreset_ratio).sample_coreset()
        del bank
        self.model.eval()
        return {
            "n_images": len(images),
            "n_patches": int(n_patches),
            "memory_bank_size": int(self.model.memory_bank.shape[0]),
            "embedding_dim": int(self.model.memory_bank.shape[1]),
            "embed_seconds": round(t_embed, 1),
            "coreset_seconds": round(time.time() - t0 - t_embed, 1),
        }

    # ------------------------------------------------------------------ predict
    @torch.no_grad()
    def predict(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (image anomaly score, heatmap float32 at the ORIGINAL image size)."""
        out = self.model(self.preprocess([image]))
        score = float(out.pred_score.flatten()[0])
        amap = out.anomaly_map[0, 0].float().cpu().numpy()  # (S, S), already Gaussian-smoothed
        h, w = image.shape[:2]
        heatmap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)
        return score, heatmap.astype(np.float32)

    # ------------------------------------------------------------ save / load
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self.config, "memory_bank": self.model.memory_bank.cpu(), "extra": extra or {}},
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device, pre_trained: bool = True) -> "PatchCoreDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        det = cls(device, cfg["backbone"], tuple(cfg["layers"]), cfg["image_size"], cfg["num_neighbors"],
                  pre_trained=pre_trained)
        det.model.memory_bank = ckpt["memory_bank"].to(device)
        det.extra = ckpt.get("extra", {})
        return det
