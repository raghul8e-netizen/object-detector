"""Train YOLOv8 on the improved Mobile Phone dataset (positive + negative images).

Preserves the original `models/best.pt` and `runs/detect/mobile_detector/` run
by saving new runs and best weights separately by default.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --epochs 60 --batch 16 --patience 20
    python scripts/train_model.py --data data_improved.yaml --output models/best_improved.pt
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BEST_MODEL_PATH,
    CLASS_ID,
    CLASS_NAME,
    DEFAULT_IMG_SIZE,
    IMPROVED_DATA_YAML_PATH,
    IMPROVED_MODEL_PREFIX,
    MODELS_DIR,
    RUNS_DIR,
)
from src.dataset_utils import (  # noqa: E402
    DatasetValidationError,
    resolve_dataset_dir_from_yaml,
    validate_prepared_dataset,
)


def resolve_non_overwriting_output_path(
    requested_output: Path | None,
    models_dir: Path = MODELS_DIR,
    prefix: str = IMPROVED_MODEL_PREFIX,
) -> Path:
    """Return a separate output model path that does not overwrite existing weights."""
    if requested_output is not None:
        if requested_output.resolve() == BEST_MODEL_PATH.resolve():
            raise DatasetValidationError(
                f"Refusing to overwrite original {BEST_MODEL_PATH}. "
                "Choose a separate --output path (e.g. models/best_improved.pt)."
            )
        if requested_output.exists():
            raise DatasetValidationError(
                f"Output weights already exist at {requested_output}. "
                "Specify a new --output filename or pass --overwrite-output."
            )
        return requested_output

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = models_dir / f"{prefix}_{timestamp}.pt"
    counter = 1
    while candidate.exists():
        candidate = models_dir / f"{prefix}_{timestamp}_{counter}.pt"
        counter += 1
    return candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on the improved Mobile Phone dataset without overwriting models/best.pt."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=IMPROVED_DATA_YAML_PATH,
        help=f"Path to dataset YAML config (default: {IMPROVED_DATA_YAML_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLOv8 checkpoint to fine-tune (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Destination path for the newly trained best weights "
            "(default: timestamped models/best_improved_<timestamp>.pt)."
        ),
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Allow overwriting --output if it already exists (never overwrites models/best.pt).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Maximum number of training epochs (default: 60).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Training image size (default: {DEFAULT_IMG_SIZE}).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to train on, e.g. '0' for GPU or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="",
        help="Run name inside runs/detect (default: mobile_detector_<timestamp>).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs (default: 20).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        dataset_dir = resolve_dataset_dir_from_yaml(args.data)
        stats = validate_prepared_dataset(dataset_dir, require_test=False)
        if args.output is not None and args.overwrite_output:
            if args.output.resolve() == BEST_MODEL_PATH.resolve():
                raise DatasetValidationError(
                    f"Refusing to overwrite original {BEST_MODEL_PATH}."
                )
            output_model_path = args.output
        else:
            output_model_path = resolve_non_overwriting_output_path(args.output)
    except DatasetValidationError as exc:
        print(f"[Error] Cannot start training: {exc}")
        return 1

    print(f"=== Dataset Validation Passed ({args.data.name} | Class {CLASS_ID}: {CLASS_NAME}) ===")
    for split_name, split_stats in stats.items():
        print(
            f"  {split_name:<5}: {split_stats.image_count} image(s) "
            f"(pos={split_stats.positive_count}, neg={split_stats.negative_count}, "
            f"boxes={split_stats.box_count})"
        )

    run_name = args.name or f"mobile_detector_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    from ultralytics import YOLO

    print(f"\nLoading pretrained YOLOv8 weights: {args.model}")
    print(f"Run directory      : {RUNS_DIR / 'detect' / run_name}")
    print(f"Output model target: {output_model_path}")
    model = YOLO(args.model)

    train_kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str((RUNS_DIR / "detect").resolve()),
        "name": run_name,
        "patience": args.patience,
        "exist_ok": False,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", RUNS_DIR / "detect" / run_name))
    trained_best = save_dir / "weights" / "best.pt"

    if not trained_best.is_file():
        print(
            f"[Error] Training finished, but expected weights were not found at {trained_best}."
        )
        return 1

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, output_model_path)
    print(f"\n[Success] Best trained model saved separately to: {output_model_path}")

    box_metrics = getattr(results, "box", None)
    if box_metrics is not None:
        print("\n=== Validation Metrics (Best Checkpoint) ===")
        print(f"Precision (mp)  : {float(box_metrics.mp):.4f}")
        print(f"Recall (mr)     : {float(box_metrics.mr):.4f}")
        print(f"mAP@50          : {float(box_metrics.map50):.4f}")
        print(f"mAP@50-95       : {float(box_metrics.map):.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
