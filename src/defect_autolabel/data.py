"""MVTec AD loading and the validation/test split.

MVTec AD layout (per category):
    <root>/<category>/train/good/*.png
    <root>/<category>/test/<defect_type>/*.png        (defect_type "good" = normal)
    <root>/<category>/ground_truth/<defect_type>/<name>_mask.png

MVTec has no validation set with defects, so we split the official test set
into a validation part (used only to choose thresholds) and a held-out test part
(used only to report numbers). The split is stratified by defect type and saved
to json so every script uses exactly the same images.
"""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import SEED, SPLITS_DIR, VAL_RATIO


@dataclass
class Sample:
    path: str  # image path relative to dataset root
    label: int  # 0 = good, 1 = defective
    defect_type: str  # "good", "broken_large", ...
    mask_path: str | None  # ground-truth mask path relative to root (None for good)


def list_samples(root: str | Path, category: str, split: str) -> list[Sample]:
    """List all images of a category for split "train" or "test"."""
    root = Path(root)
    split_dir = root / category / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Not found: {split_dir} (check --data-root and --category)")

    samples = []
    for type_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for img in sorted(type_dir.glob("*.png")):
            defect = type_dir.name
            mask = None
            if defect != "good":
                mask_file = root / category / "ground_truth" / defect / f"{img.stem}_mask.png"
                mask = mask_file.relative_to(root).as_posix()
            samples.append(Sample(img.relative_to(root).as_posix(), int(defect != "good"), defect, mask))
    return samples


def make_split(samples: list[Sample], val_ratio: float = VAL_RATIO, seed: int = SEED) -> dict:
    """Stratified split of test samples into {"val": [...], "test": [...]}."""
    rng = random.Random(seed)
    by_type: dict[str, list[Sample]] = {}
    for s in samples:
        by_type.setdefault(s.defect_type, []).append(s)

    val, test = [], []
    for defect in sorted(by_type):
        group = by_type[defect][:]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_ratio))  # at least one of each type in val
        val += group[:n_val]
        test += group[n_val:]
    return {"val": val, "test": test}


def get_split(root: str | Path, category: str, splits_dir: Path = SPLITS_DIR) -> dict:
    """Load the saved split for a category, or create and save it the first time."""
    split_file = Path(splits_dir) / f"{category}.json"
    if split_file.exists():
        raw = json.loads(split_file.read_text())
        return {k: [Sample(**s) for s in raw[k]] for k in ("val", "test")}

    split = make_split(list_samples(root, category, "test"))
    split_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"category": category, "val_ratio": VAL_RATIO, "seed": SEED}
    payload.update({k: [asdict(s) for s in v] for k, v in split.items()})
    split_file.write_text(json.dumps(payload, indent=1))
    return split


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8 array (H, W, 3)."""
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path: str | Path | None, shape: tuple[int, int]) -> np.ndarray:
    """Load a ground-truth mask as bool (H, W). Good images (path None) -> all False."""
    if path is None:
        return np.zeros(shape, dtype=bool)
    return np.array(Image.open(path).convert("L")) > 127


def count_by_type(samples: list[Sample]) -> dict[str, int]:
    """Count samples per defect type (for logging)."""
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.defect_type] = counts.get(s.defect_type, 0) + 1
    return counts
