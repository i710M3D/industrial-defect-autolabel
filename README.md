# industrial-defect-autolabel

**Find defects on industrial parts and turn them into ready-to-use mask labels (COCO format), with no training: a PatchCore heatmap tells SAM2 where to look.**

Both models are used as-is with their public pretrained weights. PatchCore only needs a folder of *good* images. SAM2 is never fine-tuned.

## Pipeline

```mermaid
flowchart LR
    A[Good images<br/>train set] -->|WideResNet50 features<br/>coreset memory bank| B[PatchCore]
    C[New image] --> B
    B --> D[Anomaly score]
    B --> E[Heatmap]
    D -->|score >= threshold?| F{Defective?}
    F -- no --> G[Good: no label]
    F -- yes --> H[Hot regions in heatmap]
    E --> H
    H -->|box + peak point<br/>per region| I[SAM2.1 small]
    I --> J[Defect mask]
    J --> K[COCO json<br/>polygons + bbox + score]
```

1. **PatchCore** ([anomalib](https://github.com/open-edge-platform/anomalib) 2.7.1, WideResNet50 ImageNet backbone): stores patch features of good images in a memory bank (10% coreset). A new image gets an **anomaly score** and a **heatmap** (distance of each patch to the nearest good patch).
2. **Prompts**: the heatmap is thresholded. For each hot region we build one **box** around it and one **positive point** at its hottest pixel.
3. **SAM2** ([facebookresearch/sam2](https://github.com/facebookresearch/sam2), `sam2.1-hiera-small`): one call per region, union of masks. Small speckles are removed.
4. **COCO export**: one annotation per connected region (polygon, bbox, area, anomaly score). Single class `defect`, since the method is unsupervised.

## Results (MVTec AD, `bottle`)

All numbers below come from one real run (`results/bottle/metrics.json`). Hardware: RTX 2060 6 GB.

**Honest evaluation.** MVTec AD has no validation set with defects, so the official test set is split once (stratified by defect type, seed 0) into **30% validation** (25 images) and **70% held-out test** (58 images). **Every threshold is chosen on validation only**; every number here is on the held-out test part. Because of this split, the numbers are not directly comparable with papers that report on the full test set.

### Detection

| Category | Test images | Image AUROC | Pixel AUROC | PRO (AUPRO@30% FPR) | Image F1 (val threshold) |
|---|---|---|---|---|---|
| bottle | 58 (44 defective, 14 good) | 1.000 | 0.986 | 0.949 | 0.989 |

With the threshold picked on validation: 43/44 defective images found, 0/14 good images flagged. The missed image (`contamination/003.png`, score 37.97) is just below the threshold (41.66).

### Masks: heatmap threshold vs SAM2

Mean over the 44 defective test images, masks at full image resolution (900x900).

| Mask method | Mean IoU | Mean Dice |
|---|---|---|
| (a) Heatmap thresholding | 0.567 | 0.713 |
| (b) SAM2 refinement | **0.701** | **0.807** |

SAM2 gives a better IoU on **32 of 44** images. Per defect type:

| Defect type | n | IoU threshold | IoU SAM2 | Change |
|---|---|---|---|---|
| broken_small | 15 | 0.527 | 0.786 | **+0.260** |
| contamination | 15 | 0.589 | 0.757 | **+0.168** |
| broken_large | 14 | 0.586 | 0.548 | **-0.038** |

Full pipeline (image decision first, then mask; a missed defect counts as an empty mask): mean Dice 0.695 (threshold) vs 0.785 (SAM2). No good test image received a mask with either method.

### Where SAM2 helps

The heatmap is coarse (one value per 8x8 patch, then smoothed), so thresholding gives a blurry blob. SAM2 snaps to the real edges. This works best for **thin or small defects**:

![SAM2 gain](results/bottle/figures/sam2_gain_0.png)
![broken_small example](results/bottle/figures/type_broken_small.png)

### Where SAM2 does not help

For **large defects with a curved shape**, the box around the hot region is loose and covers a lot of intact surface. SAM2 then segments a whole object part (here the full inner ring) instead of the defect:

![SAM2 loss](results/bottle/figures/sam2_loss_0.png)

All figures (one per defect type, top 3 SAM2 gains and losses, one good image) are in [`results/bottle/figures/`](results/bottle/figures/). Each shows: image | heatmap + prompts | threshold mask | SAM2 mask | ground truth.

### Speed (last run, RTX 2060)

PatchCore: about 0.1 s per image. SAM2: about 0.3 s per image (includes the image embedding). Fitting the bottle memory bank: about 2.5 min (209 good images, mostly coreset selection), peak GPU memory 2.0 GB.

## How to run

### 1. Install

Python 3.10+. Install PyTorch first for your machine, then the rest:

```bash
# GPU (CUDA 12.6)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
# or CPU only
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu

# SAM2's CUDA extension is optional; skip it (needed on Windows)
export SAM2_BUILD_CUDA=0          # PowerShell: $env:SAM2_BUILD_CUDA="0"
pip install -r requirements.txt
pip install -e .
```

The GPU is used automatically if available; add `--device cpu` to any script to force CPU. Pretrained weights (WideResNet50, SAM2.1 small) download automatically on first use.

### 2. Get the data

MVTec AD must be downloaded manually from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) (license: CC BY-NC-SA 4.0). Put categories here:

```
data/mvtec/bottle/train/good/...
data/mvtec/bottle/test/<defect_type>/...
data/mvtec/bottle/ground_truth/<defect_type>/...
```

Use `--data-root` to point somewhere else.

### 3. Fit, evaluate, label

Every script takes `--category` (any MVTec category).

```bash
python scripts/fit.py      --category bottle   # memory bank -> weights/bottle_patchcore.pt
python scripts/evaluate.py --category bottle   # thresholds on val, metrics + figures on test
python scripts/autolabel.py --category bottle  # COCO json for all images of data/mvtec/bottle/test
python scripts/compare.py                      # table over all evaluated categories -> results/summary.md
```

`evaluate.py` saves the chosen thresholds to `weights/<category>_thresholds.json`; autolabel, the API and the demo use them.

Label your own images:

```bash
python scripts/autolabel.py --category bottle --input my_images/ --output my_labels.json
python scripts/autolabel.py --category bottle --mask-source threshold   # baseline masks instead of SAM2
python scripts/check_coco.py my_labels.json --images my_images/          # load with pycocotools + draw
```

### 4. API (FastAPI)

```bash
CATEGORY=bottle uvicorn app.api:app --port 8000
curl -F "file=@data/mvtec/bottle/test/contamination/014.png" http://localhost:8000/predict
```

Returns: `anomaly_score`, `is_defective`, heatmap and mask as base64 PNG, and a `coco` object with the annotations. Add `?mask_source=threshold` for the baseline mask.

### 5. Demo (Gradio)

```bash
python app/demo.py     # http://localhost:7860
```

Upload an image, then see the heatmap, threshold mask and SAM2 mask side by side.

### 6. Tests

```bash
pytest
```

17 tests on small fake images: data split, metrics, prompts, COCO round-trip, PatchCore fit/save/load, pipeline, API. No dataset, no GPU, no downloads needed (random backbone weights and a stub instead of SAM2).

## Project layout

```
src/defect_autolabel/
  config.py     paths and default settings
  device.py     GPU / CPU selection
  data.py       MVTec loading + val/test split
  detector.py   PatchCore wrapper (anomalib PatchcoreModel)
  prompts.py    heatmap -> boxes + peak points, speckle removal
  refiner.py    SAM2 wrapper
  pipeline.py   detector + thresholds + SAM2 in one call
  metrics.py    AUROC, PRO, IoU, Dice, threshold search
  coco.py       masks -> COCO json
  viz.py        overlays and comparison figures
scripts/        fit.py, evaluate.py, autolabel.py, compare.py, check_coco.py, make_split.py
app/            api.py (FastAPI), demo.py (Gradio)
tests/          pytest suite
results/        metrics, per-image CSV, figures
splits/         saved val/test split per category
```

## Implementation notes

- anomalib's `Engine` makes its own validation split and thresholds, so this project drives anomalib's `PatchcoreModel` directly to keep full control. The backbone stays frozen in eval mode: nothing is trained.
- Thresholds chosen on validation: image threshold = best F1; pixel threshold = best mean Dice; SAM2 prompt threshold = pixel threshold x factor, with the factor (1.0 for bottle) chosen by best SAM2 Dice on validation.
- Detection metrics (pixel AUROC, PRO) are computed at the model resolution (256x256), like anomalib. Mask IoU/Dice are computed at full resolution.
- Collected features are kept in CPU memory before coreset selection, so fitting fits in a 6 GB GPU.
- Coreset selection starts from a random patch; `fit.py` fixes the seed (0) to make refits reproducible. Before seeding, two refits gave slightly different numbers (SAM2 IoU 0.700 vs 0.704).

## Limitations

- **Only one category evaluated** (bottle, 58 held-out test images). Results on other categories, especially textures and small parts, are not measured here.
- **Small validation set** (25 images, 6 good), so thresholds can be noisy. One defect was missed on test because its score was just below the threshold.
- **SAM2 fails on large, curved defects**: a loose box makes SAM2 segment a whole object part (bottle `broken_large`: IoU 0.586 -> 0.548).
- **One class only**: labels say "defect", not the defect type.
- **One model per category**: PatchCore must be fitted on good images of each product.
- **Masks lose holes**: COCO polygons keep only the outer contour of each region.
- **Speed**: about 0.4 s per image on an RTX 2060; much slower on CPU.

## License
Made by ClosedAI