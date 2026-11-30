"""Collect results/<category>/metrics.json into one comparison table.

Usage: python scripts/compare.py
Writes: results/summary.md and results/summary.json
"""

import json

from defect_autolabel.config import RESULTS_DIR


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    rows = []
    for f in sorted(RESULTS_DIR.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        mq = m["mask_quality_defective_images"]
        rows.append({
            "category": m["category"],
            "n_test": m["split"]["test"],
            "image_auroc": m["detection"]["image_auroc"],
            "pixel_auroc": m["detection"]["pixel_auroc"],
            "pro": m["detection"]["pro"],
            "image_f1": m["pipeline"]["image_classification"]["f1"],
            "iou_thr": mq["threshold"]["iou"], "iou_sam": mq["sam2"]["iou"],
            "dice_thr": mq["threshold"]["dice"], "dice_sam": mq["sam2"]["dice"],
            "sam_better": mq.get("sam2_better_iou_count"), "n_def": mq["n_defective"],
            "per_defect_type": mq["per_defect_type"],
        })
    if not rows:
        raise SystemExit("no results/*/metrics.json found: run scripts/evaluate.py first")

    lines = [
        "| Category | Test imgs | Image AUROC | Pixel AUROC | PRO | Image F1 | IoU thr | IoU SAM2 | Dice thr | Dice SAM2 | SAM2 better (IoU) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['category']} | {r['n_test']} | {fmt(r['image_auroc'])} | {fmt(r['pixel_auroc'])} | {fmt(r['pro'])} "
            f"| {fmt(r['image_f1'])} | {fmt(r['iou_thr'])} | **{fmt(r['iou_sam'])}** | {fmt(r['dice_thr'])} "
            f"| **{fmt(r['dice_sam'])}** | {r['sam_better']}/{r['n_def']} |"
        )
    lines += ["", "Per defect type (mean IoU on defective test images, threshold -> SAM2):", "",
              "| Category | Defect type | n | IoU thr | IoU SAM2 | Change |", "|---|---|---|---|---|---|"]
    for r in rows:
        for d, v in r["per_defect_type"].items():
            delta = v["iou_sam"] - v["iou_thr"] if v["iou_sam"] is not None else None
            lines.append(f"| {r['category']} | {d} | {v['n']} | {fmt(v['iou_thr'])} | {fmt(v['iou_sam'])} "
                         f"| {'-' if delta is None else f'{delta:+.3f}'} |")

    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
