"""Auto-annotate raw Mobile Phone images using a pretrained Ultralytics YOLO model.

Uses a pretrained COCO YOLO model (default: yolov8n.pt) to detect cell phones
(COCO class ID 67), filters out low-confidence or implausible detections, maps
valid detections to YOLO class ID 0 ('mobile'), and writes draft .txt labels to
dataset/raw/labels/.

IMPORTANT:
- Generated annotations are initial drafts ONLY and must be manually reviewed
  and corrected (excluding fingers/background) via scripts/annotate_images.py.
- Existing annotation files (positive or empty negative) are NEVER overwritten.
- Images with no qualifying detection are skipped without creating fake labels.

Usage:
    python scripts/auto_annotate.py
    python scripts/auto_annotate.py --conf 0.50 --review
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Callable

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.annotate_images import get_target_label_path  # noqa: E402
from src.config import (  # noqa: E402
    CLASS_ID,
    DEFAULT_IMG_SIZE,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
)
from src.dataset_utils import (  # noqa: E402
    YoloBox,
    list_image_files,
    resolve_raw_label_path,
    write_yolo_label_file,
)

COCO_CELL_PHONE_CLASS_ID = 67
DEFAULT_AUTO_ANNOTATE_CONF = 0.50
DEFAULT_MIN_BOX_AREA = 0.005
DEFAULT_MAX_BOX_AREA = 0.85


@dataclass
class AutoAnnotateSummary:
    """Summary of auto-annotation results across all scanned raw images."""

    total_images: int = 0
    annotated: list[tuple[Path, Path, int, float]] = field(default_factory=list)
    skipped_existing: list[tuple[Path, Path]] = field(default_factory=list)
    no_detection: list[Path] = field(default_factory=list)
    flagged_suspicious: list[tuple[Path, str]] = field(default_factory=list)
    unreadable: list[Path] = field(default_factory=list)

    @property
    def total_boxes(self) -> int:
        return sum(count for _img, _lbl, count, _min_conf in self.annotated)

    @property
    def needs_manual_review(self) -> list[Path]:
        """Images that either got newly generated draft labels or had no detections."""
        return [img for img, _lbl, _count, _c in self.annotated] + list(self.no_detection)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Auto-annotate raw Mobile Phone images using a pretrained YOLO model "
            "(COCO class 67 -> custom class 0 'mobile')."
        )
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=RAW_IMAGES_DIR,
        help=f"Directory containing raw images (default: {RAW_IMAGES_DIR}).",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=RAW_LABELS_DIR,
        help=f"Directory to write draft YOLO .txt labels (default: {RAW_LABELS_DIR}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained COCO YOLOv8 model weights (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_AUTO_ANNOTATE_CONF,
        help=f"Minimum confidence threshold in (0, 1] (default: {DEFAULT_AUTO_ANNOTATE_CONF}).",
    )
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=DEFAULT_MIN_BOX_AREA,
        help=f"Minimum normalized box area ratio to accept (default: {DEFAULT_MIN_BOX_AREA}).",
    )
    parser.add_argument(
        "--max-box-area",
        type=float,
        default=DEFAULT_MAX_BOX_AREA,
        help=f"Maximum normalized box area ratio before rejecting as background (default: {DEFAULT_MAX_BOX_AREA}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Inference image size (default: {DEFAULT_IMG_SIZE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device for inference, e.g. '0' or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly overwrite existing .txt label files (disabled by default).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Launch scripts/annotate_images.py afterward to review/accept/reject/correct boxes.",
    )
    return parser.parse_args()


def extract_cell_phone_boxes(
    result,
    img_width: int,
    img_height: int,
    coco_class_id: int = COCO_CELL_PHONE_CLASS_ID,
    min_box_area: float = 0.0,
    max_box_area: float = 1.0,
) -> tuple[list[YoloBox], list[float], list[str]]:
    """Filter Ultralytics detections to COCO cell phone (67) and map to class 0.

    Returns (accepted_boxes, confidences, rejected_reasons).
    """
    boxes_attr = getattr(result, "boxes", None)
    if boxes_attr is None:
        return [], [], []

    yolo_boxes: list[YoloBox] = []
    confidences: list[float] = []
    rejected_reasons: list[str] = []

    for det in boxes_attr:
        det_class_id = int(det.cls[0].item())
        if det_class_id != coco_class_id:
            continue

        conf_attr = getattr(det, "conf", None)
        det_conf = float(conf_attr[0].item()) if conf_attr is not None else 1.0
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy[0].tolist())
        try:
            box = YoloBox.from_xyxy_pixels(
                class_id=CLASS_ID,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                img_width=img_width,
                img_height=img_height,
            )
        except ValueError:
            continue

        area_ratio = box.width * box.height
        if area_ratio < min_box_area:
            rejected_reasons.append(
                f"rejected tiny box (area={area_ratio:.4f} < {min_box_area}, conf={det_conf:.2f})"
            )
            continue
        if area_ratio > max_box_area:
            rejected_reasons.append(
                f"rejected oversized background box (area={area_ratio:.4f} > {max_box_area}, conf={det_conf:.2f})"
            )
            continue

        yolo_boxes.append(box)
        confidences.append(det_conf)

    return yolo_boxes, confidences, rejected_reasons


def auto_annotate_images(
    images_dir: Path,
    labels_dir: Path,
    predictor: Callable[[Path, float], list],
    conf_threshold: float = DEFAULT_AUTO_ANNOTATE_CONF,
    overwrite: bool = False,
    coco_class_id: int = COCO_CELL_PHONE_CLASS_ID,
    min_box_area: float = DEFAULT_MIN_BOX_AREA,
    max_box_area: float = DEFAULT_MAX_BOX_AREA,
) -> AutoAnnotateSummary:
    """Run pretrained inference over raw images and write draft class-0 YOLO labels."""
    images = list_image_files(images_dir, recursive=True)
    summary = AutoAnnotateSummary(total_images=len(images))
    if not images:
        return summary

    labels_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        existing_lbl = resolve_raw_label_path(img_path, images_dir, labels_dir)
        target_lbl = get_target_label_path(img_path, images_dir, labels_dir)

        if existing_lbl is not None and not overwrite:
            summary.skipped_existing.append((img_path, existing_lbl))
            print(f"[Skipped - Exists] {img_path.name} (preserved {existing_lbl.name})")
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            summary.unreadable.append(img_path)
            print(f"[Skipped - Unreadable] {img_path.name}")
            continue

        img_height, img_width = image.shape[:2]
        results = predictor(img_path, conf_threshold)
        boxes: list[YoloBox] = []
        confidences: list[float] = []
        rejected: list[str] = []

        if results:
            boxes, confidences, rejected = extract_cell_phone_boxes(
                results[0],
                img_width=img_width,
                img_height=img_height,
                coco_class_id=coco_class_id,
                min_box_area=min_box_area,
                max_box_area=max_box_area,
            )

        for reason in rejected:
            summary.flagged_suspicious.append((img_path, reason))
            print(f"[Flagged] {img_path.name}: {reason}")

        if not boxes:
            summary.no_detection.append(img_path)
            print(f"[No Accepted Phone] {img_path.name} -> skipped (needs manual review)")
            continue

        if existing_lbl is not None and overwrite:
            print(f"[Overwrite] Replacing existing label {target_lbl.name}")

        min_conf = min(confidences) if confidences else conf_threshold
        write_yolo_label_file(target_lbl, boxes)
        summary.annotated.append((img_path, target_lbl, len(boxes), min_conf))
        conf_str = ", ".join(f"{c * 100:.1f}%" for c in confidences)
        print(
            f"[Draft Label] {img_path.name} -> {target_lbl.name} "
            f"({len(boxes)} box(es), conf={conf_str})"
        )

    return summary


def print_summary(summary: AutoAnnotateSummary) -> None:
    """Print a detailed report of draft auto-annotations and review-needed images."""
    print("\n=== Auto-Annotation Summary ===")
    print(f"Total images scanned          : {summary.total_images}")
    print(f"Draft auto-annotated images   : {len(summary.annotated)} ({summary.total_boxes} box(es))")
    print(f"Skipped (existing labels kept): {len(summary.skipped_existing)}")
    print(f"Skipped (no accepted phone)   : {len(summary.no_detection)}")
    if summary.flagged_suspicious:
        print(f"Filtered suspicious detections: {len(summary.flagged_suspicious)}")
    if summary.unreadable:
        print(f"Unreadable images             : {len(summary.unreadable)}")
    print(f"Images needing manual review  : {len(summary.needs_manual_review)}")

    if summary.no_detection:
        print("\nImages with NO accepted mobile phone detection (review manually):")
        for img_path in summary.no_detection:
            print(f"  - {img_path.name}")

    if summary.needs_manual_review:
        print(
            "\nIMPORTANT: Generated bounding boxes are unverified drafts. "
            "Review, correct (exclude fingers/background), or visually confirm negatives before splitting:"
        )
        print("  python scripts/annotate_images.py --labeled-only")
        print("  python scripts/annotate_images.py --unlabeled-only")


def main() -> int:
    args = parse_args()

    if not (0.01 <= args.conf <= 1.0):
        print(f"[Error] --conf must be between 0.01 and 1.0 (got {args.conf}).")
        return 1

    images = list_image_files(args.images_dir, recursive=True)
    if not images:
        print(
            f"[Error] No images found in {args.images_dir}. "
            "Collect Mobile Phone images first with: python scripts/collect_images.py"
        )
        return 1

    from ultralytics import YOLO

    print(
        f"Loading pretrained YOLO model '{args.model}' "
        f"(COCO class {COCO_CELL_PHONE_CLASS_ID}: cell phone, conf >= {args.conf:.2f})..."
    )
    model = YOLO(args.model)

    def predict_image(img_path: Path, conf: float) -> list:
        predict_kwargs = {
            "source": str(img_path),
            "conf": conf,
            "classes": [COCO_CELL_PHONE_CLASS_ID],
            "imgsz": args.imgsz,
            "verbose": False,
        }
        if args.device:
            predict_kwargs["device"] = args.device
        return model.predict(**predict_kwargs)

    summary = auto_annotate_images(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        predictor=predict_image,
        conf_threshold=args.conf,
        overwrite=args.overwrite,
        coco_class_id=COCO_CELL_PHONE_CLASS_ID,
        min_box_area=args.min_box_area,
        max_box_area=args.max_box_area,
    )
    print_summary(summary)

    if args.review:
        print("\nLaunching scripts/annotate_images.py for manual review...")
        proc = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "annotate_images.py"),
                "--images-dir",
                str(args.images_dir),
                "--labels-dir",
                str(args.labels_dir),
            ],
            check=False,
        )
        return proc.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
