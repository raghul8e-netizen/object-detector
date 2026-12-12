"""Interactive YOLO bounding-box annotator, reviewer, and dataset verifier.

Supports:
- Drawing tight Mobile Phone bounding boxes (class ID 0: 'mobile')
- Reviewing auto-annotated drafts: Accept [Y/K], Reject [R], Correct boxes,
  and explicit visual confirmation [E] before saving an empty negative .txt label
- Comprehensive raw dataset verification (--verify) covering positives, valid
  empty negatives, missing labels, invalid/out-of-bounds boxes, and duplicates.

Usage:
    python scripts/annotate_images.py
    python scripts/annotate_images.py --labeled-only
    python scripts/annotate_images.py --unlabeled-only
    python scripts/annotate_images.py --verify
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASSES,
    CLASS_COLORS_BGR,
    CLASS_ID,
    CLASS_NAME,
    DEFAULT_DHASH_THRESHOLD,
    NEGATIVE_COLOR_BGR,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
)
from src.dataset_utils import (  # noqa: E402
    DatasetValidationError,
    RawDatasetReport,
    YoloBox,
    inspect_raw_dataset,
    list_image_files,
    parse_yolo_label_file,
    resolve_raw_label_path,
    write_yolo_label_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annotate, review, and verify Mobile Phone YOLO labels (class 0: mobile)."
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
        help=f"Directory to save YOLO .txt labels (default: {RAW_LABELS_DIR}).",
    )
    parser.add_argument(
        "--unlabeled-only",
        action="store_true",
        help="Show only images that do not yet have a .txt label file.",
    )
    parser.add_argument(
        "--labeled-only",
        action="store_true",
        help="Show only images that already have a .txt label file (for draft review).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run full dataset verification report without launching the GUI.",
    )
    parser.add_argument(
        "--dup-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"Perceptual dHash Hamming distance threshold for duplicate detection (default: {DEFAULT_DHASH_THRESHOLD}).",
    )
    return parser.parse_args()


def get_target_label_path(image_path: Path, images_dir: Path, labels_dir: Path) -> Path:
    """Compute the destination YOLO .txt label path inside labels_dir."""
    try:
        rel_path = image_path.relative_to(images_dir)
        return (labels_dir / rel_path).with_suffix(".txt")
    except ValueError:
        return labels_dir / f"{image_path.stem}.txt"


def print_verification_report(report: RawDatasetReport) -> int:
    """Print detailed dataset verification metrics and return 0 if healthy."""
    print("=== Raw Dataset Verification Report ===")
    print(f"Total images                      : {report.total_images}")
    print(f"Positive images (with phone boxes): {len(report.positive_images)} ({report.total_boxes} box(es))")
    print(f"Negative images (valid empty .txt): {len(report.negative_images)}")
    print(f"Missing label files               : {len(report.missing_labels)}")
    print(f"Invalid annotations               : {len(report.invalid_annotations)}")
    print(f"Bounding boxes outside boundaries : {len(report.out_of_bounds_annotations)}")
    print(f"Duplicate / near-duplicate groups : {len(report.duplicate_groups)}")
    print(f"Images without phone annotations  : {len(report.images_without_phone)}")

    if report.out_of_bounds_annotations:
        print("\nOut-of-bounds bounding boxes:")
        for img_path, msg in report.out_of_bounds_annotations:
            print(f"  - {img_path.name}: {msg}")

    if report.invalid_annotations:
        print("\nInvalid annotations:")
        for img_path, msg in report.invalid_annotations:
            print(f"  - {img_path.name}: {msg}")

    if report.duplicate_groups:
        print("\nDuplicate / near-duplicate image groups (will be kept together during splitting):")
        for idx, grp in enumerate(report.duplicate_groups, start=1):
            names = ", ".join(p.name for p in grp[:5])
            suffix = f" (+{len(grp) - 5} more)" if len(grp) > 5 else ""
            print(f"  Group {idx} ({len(grp)} images): {names}{suffix}")

    if report.missing_labels:
        print(f"\n[Note] {len(report.missing_labels)} image(s) have no .txt label file yet.")

    has_errors = bool(report.invalid_annotations or report.out_of_bounds_annotations)
    return 0 if (len(report.positive_images) > 0 and not has_errors) else 1


def verify_raw_annotations(
    images_dir: Path,
    labels_dir: Path,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> int:
    """Inspect raw dataset and print verification report."""
    report = inspect_raw_dataset(images_dir, labels_dir, dhash_threshold=dhash_threshold)
    if report.total_images == 0:
        print(f"[Info] No raw images found in {images_dir}.")
        return 1
    return print_verification_report(report)


class AnnotatorState:
    """Mutable state for the OpenCV mouse/keyboard annotation and review loop."""

    def __init__(self) -> None:
        self.boxes: list[YoloBox] = []
        self.dirty: bool = False
        self.has_label_file: bool = False
        self.is_confirmed_negative: bool = False
        self.awaiting_negative_confirm: bool = False
        self.status_message: str = ""
        self.drawing: bool = False
        self.start_pt: tuple[int, int] = (0, 0)
        self.current_pt: tuple[int, int] = (0, 0)
        self.img_width: int = 1
        self.img_height: int = 1


def draw_annotation_canvas(image, state: AnnotatorState, index: int, total: int, image_name: str):
    """Render bounding boxes, review status, and tight-box instructions onto a frame copy."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    box_color = CLASS_COLORS_BGR[CLASS_ID]

    for idx, box in enumerate(state.boxes, start=1):
        x1, y1, x2, y2 = box.to_xyxy_pixels(width, height)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        label = f"#{idx} {CLASS_NAME}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top_y = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, top_y - th - 6), (x1 + tw + 6, top_y), box_color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, top_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if state.drawing:
        cv2.rectangle(canvas, state.start_pt, state.current_pt, box_color, 2)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (width, 114), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    save_flag = "*" if state.dirty else ""
    if state.boxes:
        label_state = f"POSITIVE ({len(state.boxes)} box)"
        header_color = box_color
    elif state.is_confirmed_negative:
        label_state = "CONFIRMED NEGATIVE (empty .txt)"
        header_color = NEGATIVE_COLOR_BGR
    elif state.awaiting_negative_confirm:
        label_state = "REJECTED - NEEDS VISUAL CONFIRMATION"
        header_color = (0, 140, 255)
    else:
        label_state = "UNLABELED"
        header_color = (180, 180, 180)

    line1 = (
        f"Image {index + 1}/{total}: {image_name}{save_flag}  |  "
        f"Status: {label_state}  |  Class [{CLASS_ID}]: {CLASS_NAME}"
    )
    line2 = (
        "Box ONLY phone (no fingers/bg) | Drag: Draw | [Y/S] Accept | "
        "[R] Reject | [E] Confirm Empty Neg | [Z] Undo | [A/D] Prev/Next | [Q] Quit"
    )
    line3 = state.status_message or (
        "Press [E] ONLY after visually confirming NO mobile phone is in this image."
        if state.awaiting_negative_confirm
        else "Review every box carefully before saving."
    )

    cv2.putText(canvas, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, header_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, line3, (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    args = parse_args()

    if args.verify:
        return verify_raw_annotations(
            args.images_dir,
            args.labels_dir,
            dhash_threshold=args.dup_threshold,
        )

    if args.unlabeled_only and args.labeled_only:
        print("[Error] Cannot combine --unlabeled-only and --labeled-only.")
        return 1

    images = list_image_files(args.images_dir, recursive=True)
    if not images:
        print(
            f"[Error] No images found in {args.images_dir}. "
            "Collect images with scripts/collect_images.py first."
        )
        return 1

    if args.unlabeled_only:
        images = [
            img
            for img in images
            if resolve_raw_label_path(img, args.images_dir, args.labels_dir) is None
        ]
        if not images:
            print("[Info] All raw images already have annotation files!")
            return 0
    elif args.labeled_only:
        images = [
            img
            for img in images
            if resolve_raw_label_path(img, args.images_dir, args.labels_dir) is not None
        ]
        if not images:
            print("[Info] No annotated images found to review.")
            return 0

    args.labels_dir.mkdir(parents=True, exist_ok=True)
    state = AnnotatorState()
    window_name = "YOLO Mobile Phone Annotator & Reviewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, _flags, _param) -> None:
        clamped_x = max(0, min(state.img_width - 1, x))
        clamped_y = max(0, min(state.img_height - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            state.drawing = True
            state.start_pt = (clamped_x, clamped_y)
            state.current_pt = (clamped_x, clamped_y)
        elif event == cv2.EVENT_MOUSEMOVE and state.drawing:
            state.current_pt = (clamped_x, clamped_y)
        elif event == cv2.EVENT_LBUTTONUP and state.drawing:
            state.drawing = False
            state.current_pt = (clamped_x, clamped_y)
            try:
                box = YoloBox.from_xyxy_pixels(
                    class_id=CLASS_ID,
                    x1=state.start_pt[0],
                    y1=state.start_pt[1],
                    x2=state.current_pt[0],
                    y2=state.current_pt[1],
                    img_width=state.img_width,
                    img_height=state.img_height,
                )
                state.boxes.append(box)
                state.dirty = True
                state.is_confirmed_negative = False
                state.awaiting_negative_confirm = False
                state.status_message = "Added bounding box. Press [Y/S] to save & advance."
            except ValueError:
                pass

    cv2.setMouseCallback(window_name, on_mouse)

    def load_image_state(idx: int):
        img_path = images[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            return None, None
        state.img_height, state.img_width = image.shape[:2]
        state.drawing = False
        state.dirty = False
        state.awaiting_negative_confirm = False
        state.status_message = ""
        existing_lbl = resolve_raw_label_path(img_path, args.images_dir, args.labels_dir)
        if existing_lbl is not None:
            state.has_label_file = True
            try:
                state.boxes = parse_yolo_label_file(
                    existing_lbl, num_classes=len(CLASSES), allow_empty=True
                )
                state.is_confirmed_negative = len(state.boxes) == 0
            except DatasetValidationError as exc:
                print(f"[Warning] {exc}; starting with empty boxes.")
                state.boxes = []
                state.is_confirmed_negative = False
        else:
            state.has_label_file = False
            state.is_confirmed_negative = False
            state.boxes = []
        return img_path, image

    def save_positive_boxes(img_path: Path) -> None:
        if not state.boxes:
            return
        target_lbl = get_target_label_path(img_path, args.images_dir, args.labels_dir)
        write_yolo_label_file(target_lbl, state.boxes)
        state.has_label_file = True
        state.is_confirmed_negative = False
        state.dirty = False
        print(f"[Saved Positive] {target_lbl.name} ({len(state.boxes)} box(es))")

    def save_confirmed_negative(img_path: Path) -> None:
        target_lbl = get_target_label_path(img_path, args.images_dir, args.labels_dir)
        write_yolo_label_file(target_lbl, [])
        state.boxes.clear()
        state.has_label_file = True
        state.is_confirmed_negative = True
        state.awaiting_negative_confirm = False
        state.dirty = False
        state.status_message = "Visually confirmed NEGATIVE (empty .txt saved)."
        print(f"[Confirmed Negative] {target_lbl.name} (empty label)")

    def remove_label_file(img_path: Path) -> None:
        existing_lbl = resolve_raw_label_path(img_path, args.images_dir, args.labels_dir)
        if existing_lbl is not None and existing_lbl.exists():
            existing_lbl.unlink()
            print(f"[Removed Label] Deleted {existing_lbl.name}")
        state.has_label_file = False
        state.is_confirmed_negative = False
        state.dirty = False

    idx = 0
    img_path, image = load_image_state(idx)
    while image is None and idx + 1 < len(images):
        idx += 1
        img_path, image = load_image_state(idx)
    if image is None or img_path is None:
        print("[Error] Unable to read any images.")
        cv2.destroyAllWindows()
        return 1

    print("=== YOLO Mobile Phone Annotator & Reviewer Started ===")
    print("Draw tight boxes covering ONLY the phone (exclude fingers/background).")
    print("Review keys: [Y/K/S] Accept & Next, [R] Reject boxes, [E] Confirm empty negative, [Q] Quit")

    try:
        while True:
            canvas = draw_annotation_canvas(
                image=image,
                state=state,
                index=idx,
                total=len(images),
                image_name=img_path.name,
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                if state.dirty and state.boxes:
                    save_positive_boxes(img_path)
                break
            elif key in (ord("z"), ord("u")):
                if state.boxes:
                    state.boxes.pop()
                    state.dirty = True
                    if not state.boxes:
                        state.awaiting_negative_confirm = True
                        state.is_confirmed_negative = False
                        state.status_message = (
                            "No boxes left. Press [E] to confirm NO phone, or draw a box."
                        )
            elif key in (ord("r"), ord("x")):
                # Reject draft/existing boxes WITHOUT auto-creating a negative label
                state.boxes.clear()
                remove_label_file(img_path)
                state.awaiting_negative_confirm = True
                state.status_message = (
                    "Rejected boxes! Visually confirm: [E] Save empty negative | Drag box | [D] Skip"
                )
            elif key == ord("e"):
                if state.boxes:
                    state.status_message = (
                        "Clear/reject boxes with [R] first before confirming empty negative."
                    )
                else:
                    save_confirmed_negative(img_path)
            elif key in (ord("y"), ord("k"), ord("s"), 13):
                if state.boxes:
                    save_positive_boxes(img_path)
                elif state.is_confirmed_negative:
                    print(f"[Accepted Negative] {img_path.name}")
                else:
                    state.awaiting_negative_confirm = True
                    state.status_message = (
                        "No box! Visually confirm NO phone with [E] or draw box before accepting."
                    )
                    continue

                if idx + 1 < len(images):
                    idx += 1
                    img_path, image = load_image_state(idx)
                else:
                    print("[Info] Reached last image.")
            elif key in (ord("d"), ord("n")):
                if state.dirty and state.boxes:
                    save_positive_boxes(img_path)
                if idx + 1 < len(images):
                    idx += 1
                    img_path, image = load_image_state(idx)
                else:
                    print("[Info] Reached last image.")
            elif key in (ord("a"), ord("p")):
                if state.dirty and state.boxes:
                    save_positive_boxes(img_path)
                if idx > 0:
                    idx -= 1
                    img_path, image = load_image_state(idx)
                else:
                    print("[Info] Already at first image.")
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
