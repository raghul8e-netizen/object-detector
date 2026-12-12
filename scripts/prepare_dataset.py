"""Prepare and split annotated Mobile Phone + negative images into train, val, and test.

By default, writes the split into `dataset/improved/` and `data_improved.yaml`
so the original `dataset/{train,val,test}` split and `data.yaml` remain preserved.
Groups exact and near-duplicate images together before splitting to prevent leakage.

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_ID,
    CLASS_NAME,
    DATASET_DIR,
    DEFAULT_DHASH_THRESHOLD,
    IMPROVED_DATA_YAML_PATH,
    IMPROVED_DATASET_DIR,
    IMPROVED_V2_DATA_YAML_PATH,
    IMPROVED_V2_DATASET_DIR,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
)
from src.dataset_utils import (  # noqa: E402
    DatasetValidationError,
    SplitStats,
    split_dataset,
    write_data_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate raw positive/negative YOLO labels and split without duplicate leakage."
    )
    parser.add_argument(
        "--raw-images",
        type=Path,
        default=RAW_IMAGES_DIR,
        help=f"Directory with raw collected images (default: {RAW_IMAGES_DIR}).",
    )
    parser.add_argument(
        "--raw-labels",
        type=Path,
        default=RAW_LABELS_DIR,
        help=f"Directory with raw YOLO .txt labels (default: {RAW_LABELS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=IMPROVED_V2_DATASET_DIR,
        help=f"Dataset root directory for improved train/val/test (default: {IMPROVED_V2_DATASET_DIR}).",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=IMPROVED_V2_DATA_YAML_PATH,
        help=f"Path to YAML config to write/update (default: {IMPROVED_V2_DATA_YAML_PATH}).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Fraction of image groups for training (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Fraction of image groups for validation (default: 0.20).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Fraction of image groups for testing (default: 0.10).",
    )
    parser.add_argument(
        "--dup-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"Perceptual dHash Hamming threshold for grouping near-duplicates (default: {DEFAULT_DHASH_THRESHOLD}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).",
    )
    return parser.parse_args()


def print_split_summary(stats_map: dict[str, SplitStats]) -> None:
    """Display per-split image, positive, negative, and bounding-box counts."""
    print("=== Prepared Dataset Summary (Stratified Duplicate-Grouped Split) ===")
    total_imgs = 0
    total_pos = 0
    total_neg = 0
    total_boxes = 0

    for split_name in ("train", "val", "test"):
        stats = stats_map.get(split_name)
        if stats is None:
            continue
        total_imgs += stats.image_count
        total_pos += stats.positive_count
        total_neg += stats.negative_count
        total_boxes += stats.box_count
        mobile_count = stats.class_counts.get(CLASS_ID, 0)
        print(
            f"[{split_name.upper():<5}] Total: {stats.image_count:<4} | "
            f"Positives: {stats.positive_count:<4} | "
            f"Negatives: {stats.negative_count:<4} | "
            f"[{CLASS_ID}] {CLASS_NAME} boxes: {mobile_count}"
        )

    print(
        f"[ALL  ] Total: {total_imgs:<4} | Positives: {total_pos:<4} | "
        f"Negatives: {total_neg:<4} | Boxes: {total_boxes}"
    )


def main() -> int:
    args = parse_args()

    protected_dataset_dirs = {
        DATASET_DIR.resolve(),
        IMPROVED_DATASET_DIR.resolve(),
    }
    if args.output_dir.resolve() in protected_dataset_dirs:
        print(
            "[Error] Refusing to overwrite the existing dataset or dataset/improved/. "
            f"Use the default --output-dir {IMPROVED_V2_DATASET_DIR}."
        )
        return 1
    if args.data_yaml.resolve() == IMPROVED_DATA_YAML_PATH.resolve():
        print(f"[Error] Refusing to overwrite the existing YAML config: {IMPROVED_DATA_YAML_PATH}")
        return 1

    try:
        stats_map = split_dataset(
            raw_images_dir=args.raw_images,
            raw_labels_dir=args.raw_labels,
            output_dataset_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            clean_output=True,
            dhash_threshold=args.dup_threshold,
        )
    except (DatasetValidationError, ValueError) as exc:
        print(f"[Error] {exc}")
        return 1

    write_data_yaml(
        data_yaml_path=args.data_yaml,
        dataset_dir=args.output_dir,
        use_absolute_path=False,
    )
    print_split_summary(stats_map)
    print(f"\nUpdated dataset config: {args.data_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
