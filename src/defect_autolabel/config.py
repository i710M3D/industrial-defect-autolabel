"""Default paths and settings shared by scripts, API and demo."""

from pathlib import Path

# Project root = two levels above this file (src/defect_autolabel/config.py -> root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "mvtec"  # MVTec AD (downloaded manually)
SPLITS_DIR = PROJECT_ROOT / "splits"  # saved val/test splits (json)
WEIGHTS_DIR = PROJECT_ROOT / "weights"  # fitted PatchCore memory banks
RESULTS_DIR = PROJECT_ROOT / "results"  # metrics + figures

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

VAL_RATIO = 0.3  # fraction of the MVTec test set used as validation (threshold picking)
SEED = 0

IMAGE_SIZE = 256  # PatchCore input size (anomalib default)
CORESET_RATIO = 0.1  # anomalib default
SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"
