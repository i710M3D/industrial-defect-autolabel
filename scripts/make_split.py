"""Create (or load) the val/test split for a category and print counts.

Usage: python scripts/make_split.py --category bottle
"""

import argparse

from defect_autolabel.config import DATA_ROOT
from defect_autolabel.data import count_by_type, get_split, list_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="bottle")
    ap.add_argument("--data-root", default=str(DATA_ROOT))
    args = ap.parse_args()

    train = list_samples(args.data_root, args.category, "train")
    split = get_split(args.data_root, args.category)
    print(f"category: {args.category}")
    print(f"train (good only): {len(train)}")
    for name in ("val", "test"):
        print(f"{name:5s}: {len(split[name]):3d}  {count_by_type(split[name])}")


if __name__ == "__main__":
    main()
