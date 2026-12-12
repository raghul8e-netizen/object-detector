"""Evaluate a trained Mobile Phone YOLOv8 model on val or test data.

Supports both positive images and negative images (empty .txt labels).
Reports Precision, Recall, mAP@50, and mAP@50-95.

Usage:
    python scripts/evaluate_model.py --weights models/best_improved_<timestamp>.pt --data data_improved.yaml --split test
    python scripts/evaluate_model.py --weights models/best.pt --data data.yaml --split test
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BEST_MODEL_PATH,
    CLASSES,
    DEFAULT_IMG_SIZE,
    IMPROVED_DATA_YAML_PATH,
    RUNS_DIR,
)
from src.dataset_utils import (  # noqa: E402
    DatasetValidationError,
    resolve_dataset_dir_from_yaml,
    validate_prepared_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained Mobile Phone YOLOv8 model using Precision, Recall, and mAP."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=BEST_MODEL_PATH,
        help=f"Path to trained model weights (default: {BEST_MODEL_PATH}).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=IMPROVED_DATA_YAML_PATH,
        help=f"Path to dataset YAML config (default: {IMPROVED_DATA_YAML_PATH}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=("val", "test"),
        default="test",
        help="Dataset split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Evaluation image size (default: {DEFAULT_IMG_SIZE}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for evaluation (default: 0.25).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to evaluate on, e.g. '0' or 'cpu' (default: auto).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.weights.is_file():
        print(
            f"[Error] Trained model not found at {args.weights}. "
            "Train the model first with: python scripts/train_model.py"
        )
        return 1

    try:
        dataset_dir = resolve_dataset_dir_from_yaml(args.data)
        stats = validate_prepared_dataset(
            dataset_dir,
            require_test=(args.split == "test"),
        )
        if stats[args.split].image_count == 0:
            raise DatasetValidationError(
                f"No images found in {dataset_dir / args.split / 'images'}."
            )
    except DatasetValidationError as exc:
        print(f"[Error] Cannot run evaluation: {exc}")
        return 1

    split_stats = stats[args.split]
    print(
        f"Evaluating {args.weights} on {args.split.upper()} split "
        f"(total={split_stats.image_count}, pos={split_stats.positive_count}, "
        f"neg={split_stats.negative_count}, boxes={split_stats.box_count})"
    )

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    eval_name = f"eval_{args.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    val_kwargs = {
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "project": str((RUNS_DIR / "val").resolve()),
        "name": eval_name,
        "exist_ok": False,
    }
    if args.device:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)
    box_metrics = metrics.box

    print(f"\n=== Evaluation Metrics ({args.split.upper()} split) ===")
    print(f"Precision (mp)  : {float(box_metrics.mp):.4f}")
    print(f"Recall (mr)     : {float(box_metrics.mr):.4f}")
    print(f"mAP@50          : {float(box_metrics.map50):.4f}")
    print(f"mAP@50-95       : {float(box_metrics.map):.4f}")

    ap_class_index = getattr(box_metrics, "ap_class_index", [])
    if len(ap_class_index) > 0:
        print("\nClass Metrics:")
        for i, class_idx in enumerate(ap_class_index):
            class_name = CLASSES[int(class_idx)] if int(class_idx) < len(CLASSES) else str(class_idx)
            p_val, r_val, ap50_val, ap_val = box_metrics.class_result(i)
            print(
                f"  [{int(class_idx)}] {class_name:<10} | "
                f"P: {float(p_val):.4f}  R: {float(r_val):.4f}  "
                f"mAP@50: {float(ap50_val):.4f}  mAP@50-95: {float(ap_val):.4f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
