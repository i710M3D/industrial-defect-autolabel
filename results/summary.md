| Category | Test imgs | Image AUROC | Pixel AUROC | PRO | Image F1 | IoU thr | IoU SAM2 | Dice thr | Dice SAM2 | SAM2 better (IoU) |
|---|---|---|---|---|---|---|---|---|---|---|
| bottle | 58 | 1.000 | 0.986 | 0.949 | 0.989 | 0.567 | **0.701** | 0.713 | **0.807** | 32/44 |

Per defect type (mean IoU on defective test images, threshold -> SAM2):

| Category | Defect type | n | IoU thr | IoU SAM2 | Change |
|---|---|---|---|---|---|
| bottle | broken_large | 14 | 0.586 | 0.548 | -0.038 |
| bottle | broken_small | 15 | 0.527 | 0.786 | +0.260 |
| bottle | contamination | 15 | 0.589 | 0.757 | +0.168 |
