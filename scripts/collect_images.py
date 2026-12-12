"""Webcam image collection script for diverse Mobile Phone (positive) and negative images.

Supports:
- Positive collection (`mobile_<scenario>_*.jpg`) across angles, lighting,
  distances, hand-held, table/bed, front/back, and partial views (target: 250-400).
- Negative collection (`neg_<scenario>_*.jpg`) with NO mobile phone (empty hands,
  fingers close to camera, empty tables, room backgrounds, phone-like objects;
  target: 100-150), automatically saving an empty YOLO .txt file.
- Near-duplicate frame filtering using 64-bit perceptual dHash.

Usage:
    python scripts/collect_images.py
    python scripts/collect_images.py --mode negative
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_COLORS_BGR,
    CLASS_ID,
    CLASS_NAME,
    DEFAULT_DHASH_THRESHOLD,
    NEGATIVE_COLOR_BGR,
    NEGATIVE_SCENARIOS,
    POSITIVE_SCENARIOS,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    TARGET_NEGATIVE_MAX,
    TARGET_NEGATIVE_MIN,
    TARGET_POSITIVE_MAX,
    TARGET_POSITIVE_MIN,
    slugify_class_name,
)
from src.dataset_utils import (  # noqa: E402
    compute_dhash,
    compute_dhash_from_array,
    hamming_distance,
    list_image_files,
    resolve_raw_label_path,
    write_yolo_label_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect diverse positive (Mobile Phone) and negative (no-phone) webcam images."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("positive", "negative"),
        default="positive",
        help="Initial capture mode: 'positive' (Mobile Phone) or 'negative' (no phone).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_IMAGES_DIR,
        help=f"Directory to save captured images (default: {RAW_IMAGES_DIR}).",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=RAW_LABELS_DIR,
        help=f"Directory for empty .txt labels on negative images (default: {RAW_LABELS_DIR}).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested webcam frame width (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested webcam frame height (default: 720).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.85,
        help="Capture interval in seconds during auto-capture mode (default: 0.85).",
    )
    parser.add_argument(
        "--dup-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"Perceptual dHash Hamming distance threshold to skip near-duplicates (default: {DEFAULT_DHASH_THRESHOLD}).",
    )
    parser.add_argument(
        "--no-dup-check",
        action="store_true",
        help="Disable near-duplicate frame filtering during capture.",
    )
    return parser.parse_args()


def is_near_duplicate_frame(
    frame_dhash: int,
    existing_dhashes: list[int],
    threshold: int,
) -> bool:
    """Return True if frame_dhash is within `threshold` bits of any previously seen hash."""
    return any(hamming_distance(frame_dhash, prev) <= threshold for prev in existing_dhashes)


def draw_collection_hud(
    frame,
    active_label: str,
    color: tuple[int, int, int],
    session_count: int,
    total_count: int,
    auto_capture: bool,
    flash_active: bool,
    scenario: str = "",
    pos_count: int = 0,
    neg_count: int = 0,
    status_note: str = "",
):
    """Draw a non-destructive status overlay onto a copy of the webcam frame."""
    display = frame.copy()
    height, width = display.shape[:2]

    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (width, 122), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)

    mode_text = "AUTO-CAPTURE: ON" if auto_capture else "MANUAL MODE"
    scenario_part = f"  |  Scenario: {scenario}" if scenario else ""
    header = f"Mode: {active_label}{scenario_part}  |  {mode_text}"
    stats = (
        f"Session: {session_count}  |  Total Raw: {total_count}  |  "
        f"Positives: {pos_count} (target {TARGET_POSITIVE_MIN}-{TARGET_POSITIVE_MAX})  |  "
        f"Negatives: {neg_count} (target {TARGET_NEGATIVE_MIN}-{TARGET_NEGATIVE_MAX})"
    )
    controls = (
        "Keys: [SPACE/C] Capture | [F] Force Capture | [A] Auto | "
        "[M] Pos/Neg Mode | [[/]] Scenario | [Q/ESC] Quit"
    )

    cv2.putText(display, header, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(display, stats, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(display, controls, (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 220, 255), 1, cv2.LINE_AA)
    if status_note:
        cv2.putText(display, status_note, (14, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 215, 255), 1, cv2.LINE_AA)

    if flash_active:
        cv2.rectangle(display, (4, 4), (width - 5, height - 5), (0, 255, 0), 6)

    return display


def save_frame(
    frame,
    output_dir: Path,
    label_slug: str = CLASS_NAME,
    is_negative: bool = False,
    labels_dir: Path = RAW_LABELS_DIR,
) -> Path:
    """Save raw frame without overlays; write an empty .txt label only for negative mode."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filepath = output_dir / f"{label_slug}_{timestamp}.jpg"
    cv2.imwrite(str(filepath), frame)

    if is_negative:
        lbl_path = labels_dir / f"{filepath.stem}.txt"
        write_yolo_label_file(lbl_path, [])

    return filepath


def _count_initial_pos_neg(images_dir: Path, labels_dir: Path) -> tuple[int, int, int]:
    """Count existing images roughly into (total, positive_or_labeled, negative_empty)."""
    images = list_image_files(images_dir, recursive=True)
    pos = 0
    neg = 0
    for img in images:
        lbl = resolve_raw_label_path(img, images_dir, labels_dir)
        if lbl is not None and lbl.read_text(encoding="utf-8").strip() == "":
            neg += 1
        else:
            pos += 1
    return len(images), pos, neg


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output_dir
    labels_dir: Path = args.labels_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"[Error] Could not open webcam at index {args.camera}. "
            "Check camera connection/permissions or pass --camera <index>."
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    existing_images = list_image_files(output_dir, recursive=True)
    existing_dhashes: list[int] = []
    if not args.no_dup_check:
        for img_path in existing_images:
            dh = compute_dhash(img_path)
            if dh is not None:
                existing_dhashes.append(dh)

    total_count, pos_count, neg_count = _count_initial_pos_neg(output_dir, labels_dir)
    is_negative = args.mode == "negative"
    pos_idx = 0
    neg_idx = 0
    auto_capture = False
    last_auto_time = 0.0
    last_flash_time = 0.0
    session_count = 0
    status_note = "Vary angles, distances, lighting, and backgrounds; avoid duplicate poses."

    print("=== Webcam Dataset Collection Started ===")
    print("Positive target: 250-400 varied Mobile Phone images")
    print("Negative target: 100-150 NO-PHONE images (empty hands, fingers, tables, backgrounds)")
    print("Keys: SPACE/C=Capture, F=Force capture, A=Auto, M=Switch Pos/Neg, [/]=Scenario, Q/ESC=Quit")

    window_name = "Mobile Phone Dataset Collector (Positive & Negative)"

    def attempt_capture(frame, force: bool = False) -> None:
        nonlocal session_count, total_count, pos_count, neg_count, last_flash_time, status_note
        frame_hash = compute_dhash_from_array(frame)
        if not force and not args.no_dup_check:
            if is_near_duplicate_frame(frame_hash, existing_dhashes, args.dup_threshold):
                status_note = "Skipped near-duplicate frame! Move phone/camera or press [F] to force."
                print(f"[Skipped Duplicate] Move object/angle slightly or press 'F' to force save.")
                return

        if is_negative:
            scenario = NEGATIVE_SCENARIOS[neg_idx]
            slug = f"neg_{slugify_class_name(scenario)}"
        else:
            scenario = POSITIVE_SCENARIOS[pos_idx]
            slug = f"{CLASS_NAME}_{slugify_class_name(scenario)}"

        saved_path = save_frame(
            frame,
            output_dir=output_dir,
            label_slug=slug,
            is_negative=is_negative,
            labels_dir=labels_dir,
        )
        existing_dhashes.append(frame_hash)
        session_count += 1
        total_count += 1
        if is_negative:
            neg_count += 1
            status_note = f"Saved NEGATIVE (empty label): {saved_path.name}"
            print(f"[Saved Negative] {saved_path.name} + empty .txt ({scenario})")
        else:
            pos_count += 1
            status_note = f"Saved POSITIVE: {saved_path.name}"
            print(f"[Saved Positive] {saved_path.name} ({scenario})")
        last_flash_time = time.monotonic()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Warning] Failed to read frame from webcam. Exiting.")
                break

            now = time.monotonic()
            if is_negative:
                active_label = "NEGATIVE (NO Phone)"
                scenario = NEGATIVE_SCENARIOS[neg_idx]
                color = NEGATIVE_COLOR_BGR
            else:
                active_label = f"POSITIVE (0: {CLASS_NAME})"
                scenario = POSITIVE_SCENARIOS[pos_idx]
                color = CLASS_COLORS_BGR[CLASS_ID]

            if auto_capture and (now - last_auto_time >= args.interval):
                attempt_capture(frame, force=False)
                last_auto_time = now

            flash_active = (now - last_flash_time) < 0.15
            display = draw_collection_hud(
                frame=frame,
                active_label=active_label,
                color=color,
                session_count=session_count,
                total_count=total_count,
                auto_capture=auto_capture,
                flash_active=flash_active,
                scenario=scenario,
                pos_count=pos_count,
                neg_count=neg_count,
                status_note=status_note,
            )
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord(" "), ord("c")):
                attempt_capture(frame, force=False)
            elif key == ord("f"):
                attempt_capture(frame, force=True)
            elif key == ord("a"):
                auto_capture = not auto_capture
                last_auto_time = now
                status_note = f"Auto-capture {'ON' if auto_capture else 'OFF'}"
                print(f"[Info] Auto-capture {'enabled' if auto_capture else 'disabled'}.")
            elif key == ord("m"):
                is_negative = not is_negative
                auto_capture = False
                mode_str = "NEGATIVE (NO Phone)" if is_negative else "POSITIVE (Mobile Phone)"
                status_note = f"Switched to {mode_str} (auto-capture paused)"
                print(f"[Mode] Switched to {mode_str}")
            elif key == ord("]"):
                if is_negative:
                    neg_idx = (neg_idx + 1) % len(NEGATIVE_SCENARIOS)
                else:
                    pos_idx = (pos_idx + 1) % len(POSITIVE_SCENARIOS)
            elif key == ord("["):
                if is_negative:
                    neg_idx = (neg_idx - 1) % len(NEGATIVE_SCENARIOS)
                else:
                    pos_idx = (pos_idx - 1) % len(POSITIVE_SCENARIOS)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Collection finished. Captured {session_count} new image(s) into {output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
