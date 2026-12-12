"""Real-time Mobile Phone detection using YOLOv8 and OpenCV webcam feed.

Displays "Mobile" and its confidence percentage on detected bounding boxes
and prints detections in the terminal.

Usage:
    python scripts/detect_webcam.py
    python scripts/detect_webcam.py --conf 0.55 --camera 0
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
    BEST_MODEL_PATH,
    CLASS_COLORS_BGR,
    CLASS_ID,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMG_SIZE,
    DEFAULT_IOU_THRESHOLD,
    DISPLAY_CLASS_NAME,
    DISPLAY_NAMES,
    RUNS_DIR,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time Mobile Phone detection via webcam."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=BEST_MODEL_PATH,
        help=f"Path to trained YOLOv8 weights (default: {BEST_MODEL_PATH}).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"Initial confidence threshold in (0, 1] (default: {DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help=f"NMS IoU threshold (default: {DEFAULT_IOU_THRESHOLD}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Inference image size (default: {DEFAULT_IMG_SIZE}).",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=20,
        help="Maximum simultaneous detections per frame (default: 20).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device for inference, e.g. '0' or 'cpu' (default: auto).",
    )
    return parser.parse_args()


def resolve_display_name(model_names: dict[int, str] | list[str] | None, class_id: int) -> str:
    """Return 'Mobile' for class 0 ('mobile') during webcam detection."""
    if class_id in DISPLAY_NAMES:
        return DISPLAY_NAMES[class_id]
    if isinstance(model_names, dict) and class_id in model_names:
        raw_name = str(model_names[class_id])
        return DISPLAY_CLASS_NAME if raw_name.lower() == "mobile" else raw_name
    if isinstance(model_names, list) and 0 <= class_id < len(model_names):
        raw_name = str(model_names[class_id])
        return DISPLAY_CLASS_NAME if raw_name.lower() == "mobile" else raw_name
    return DISPLAY_CLASS_NAME


def draw_detections(
    frame,
    detections: list[tuple[int, str, float, tuple[int, int, int, int]]],
    conf_threshold: float,
    fps: float,
):
    """Draw bounding boxes, 'Mobile: <conf>%', and status HUD on a frame."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for class_id, class_name, confidence, (x1, y1, x2, y2) in detections:
        color = CLASS_COLORS_BGR.get(class_id, CLASS_COLORS_BGR[CLASS_ID])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label_text = f"{class_name}: {confidence * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2
        )
        label_y = max(text_h + baseline + 8, y1)
        cv2.rectangle(
            annotated,
            (x1, label_y - text_h - baseline - 8),
            (min(width - 1, x1 + text_w + 10), label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label_text,
            (x1 + 5, label_y - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (width, 64), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)

    status = (
        f"Detections: {len(detections)}  |  Conf Threshold: {conf_threshold * 100:.0f}%  |  "
        f"FPS: {fps:.1f}"
    )
    controls = "Controls: [+/-] or Trackbar: Conf Threshold  |  [S] Snapshot  |  [Q/ESC] Quit"
    cv2.putText(annotated, status, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 180), 2, cv2.LINE_AA)
    cv2.putText(annotated, controls, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return annotated


def clamp_confidence(conf: float) -> float:
    """Keep confidence threshold within [0.05, 0.99]."""
    return round(max(0.05, min(0.99, conf)), 2)


def main() -> int:
    args = parse_args()

    if not (0.01 <= args.conf <= 1.0):
        print(f"[Error] --conf must be between 0.01 and 1.0 (got {args.conf}).")
        return 1

    if not args.weights.is_file():
        print(
            f"[Error] Trained model weights not found at {args.weights}.\n"
            "Please collect Mobile Phone images, annotate them, prepare the dataset, and run:\n"
            "  python scripts/train_model.py"
        )
        return 1

    from ultralytics import YOLO

    print(f"Loading trained model from {args.weights}...")
    model = YOLO(str(args.weights))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"[Error] Could not open webcam at index {args.camera}. "
            "Check camera connection/permissions or pass --camera <index>."
        )
        return 1

    window_name = "Mobile Phone Detection (YOLOv8 + OpenCV)"
    trackbar_name = "Conf %"
    conf_threshold = clamp_confidence(args.conf)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.createTrackbar(
        trackbar_name,
        window_name,
        int(round(conf_threshold * 100)),
        99,
        lambda _val: None,
    )

    print("=== Real-Time Mobile Phone Detection Started ===")
    print("Controls: '+' / '-' (or trackbar) to adjust confidence threshold, 's' snapshot, 'q'/'Esc' to quit.")

    frame_idx = 0
    prev_time = time.monotonic()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Warning] Failed to read frame from webcam. Exiting.")
                break

            frame_idx += 1
            tb_val = max(5, cv2.getTrackbarPos(trackbar_name, window_name))
            conf_threshold = clamp_confidence(tb_val / 100.0)

            predict_kwargs = {
                "source": frame,
                "conf": conf_threshold,
                "iou": args.iou,
                "imgsz": args.imgsz,
                "max_det": args.max_det,
                "classes": [CLASS_ID],
                "verbose": False,
            }
            if args.device:
                predict_kwargs["device"] = args.device

            results = model.predict(**predict_kwargs)
            detections: list[tuple[int, str, float, tuple[int, int, int, int]]] = []

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                model_names = getattr(results[0], "names", None)
                for box in boxes:
                    class_id = int(box.cls[0].item())
                    if class_id != CLASS_ID:
                        continue
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                    display_name = resolve_display_name(model_names, class_id)
                    detections.append((class_id, display_name, confidence, (x1, y1, x2, y2)))

            if detections:
                summary = ", ".join(
                    f"{name} ({conf * 100:.1f}%)"
                    for _cid, name, conf, _xyxy in detections
                )
                print(f"[Frame {frame_idx} | Conf>={conf_threshold * 100:.0f}%] {summary}")

            now = time.monotonic()
            elapsed = max(now - prev_time, 1e-6)
            fps = 1.0 / elapsed
            prev_time = now

            output_frame = draw_detections(frame, detections, conf_threshold, fps)
            cv2.imshow(window_name, output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("+"), ord("="), ord("]")):
                conf_threshold = clamp_confidence(conf_threshold + 0.05)
                cv2.setTrackbarPos(trackbar_name, window_name, int(round(conf_threshold * 100)))
                print(f"[Threshold] Confidence set to {conf_threshold * 100:.0f}%")
            elif key in (ord("-"), ord("_"), ord("[")):
                conf_threshold = clamp_confidence(conf_threshold - 0.05)
                cv2.setTrackbarPos(trackbar_name, window_name, int(round(conf_threshold * 100)))
                print(f"[Threshold] Confidence set to {conf_threshold * 100:.0f}%")
            elif key == ord("s"):
                snap_dir = RUNS_DIR / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                snap_path = snap_dir / f"detect_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(snap_path), output_frame)
                print(f"[Snapshot] Saved {snap_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Real-time webcam detection stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
