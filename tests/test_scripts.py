"""Verification tests for dataset utilities, duplicate grouping, negative samples, and CLIs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.annotate_images import AnnotatorState, draw_annotation_canvas
from scripts.auto_annotate import (
    COCO_CELL_PHONE_CLASS_ID,
    auto_annotate_images,
    extract_cell_phone_boxes,
)
from scripts.collect_images import (
    draw_collection_hud,
    is_near_duplicate_frame,
    save_frame,
)
from scripts.detect_webcam import clamp_confidence, draw_detections, resolve_display_name
from scripts.train_model import resolve_non_overwriting_output_path
from src.config import (
    BEST_MODEL_PATH,
    CLASS_COLORS_BGR,
    CLASS_ID,
    CLASS_NAME,
    CLASSES,
    DATA_YAML_PATH,
    DISPLAY_CLASS_NAME,
    IMPROVED_DATA_YAML_PATH,
)
from src.dataset_utils import (
    DatasetValidationError,
    OutOfBoundsAnnotationError,
    YoloBox,
    compute_dhash_from_array,
    find_duplicate_groups,
    inspect_raw_dataset,
    parse_yolo_label_file,
    split_dataset,
    validate_data_yaml,
    validate_prepared_dataset,
    write_data_yaml,
    write_yolo_label_file,
)


def _make_patterned_image(seed_val: int, width: int = 320, height: int = 240) -> np.ndarray:
    """Create a deterministic patterned image with a unique perceptual hash."""
    rng = np.random.default_rng(seed_val)
    small = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _write_dhash_pattern(path: Path, rising_bits: set[int]) -> None:
    image = np.empty((8, 9), dtype=np.uint8)
    for row in range(8):
        value = 128
        image[row, 0] = value
        for column in range(8):
            bit_index = row * 8 + column
            value += 1 if bit_index in rising_bits else -1
            image[row, column + 1] = value
    cv2.imwrite(str(path), image)


class DatasetUtilsTests(unittest.TestCase):
    def test_single_class_config_and_data_yamls(self) -> None:
        self.assertEqual(CLASS_ID, 0)
        self.assertEqual(CLASS_NAME, "mobile")
        self.assertEqual(CLASSES, ["mobile"])
        for yaml_path in (DATA_YAML_PATH, IMPROVED_DATA_YAML_PATH):
            payload = validate_data_yaml(yaml_path)
            self.assertEqual(payload["nc"], 1)
            self.assertEqual(payload["names"], {0: "mobile"})

    def test_yolo_box_roundtrip_and_negative_empty_label(self) -> None:
        box = YoloBox.from_xyxy_pixels(
            class_id=CLASS_ID, x1=100, y1=80, x2=300, y2=280, img_width=640, img_height=480
        )
        with tempfile.TemporaryDirectory() as tmp:
            lbl_path = Path(tmp) / "pos.txt"
            write_yolo_label_file(lbl_path, [box])
            parsed = parse_yolo_label_file(lbl_path, num_classes=1)
            self.assertEqual(len(parsed), 1)

            neg_path = Path(tmp) / "neg.txt"
            write_yolo_label_file(neg_path, [])
            self.assertEqual(parse_yolo_label_file(neg_path, num_classes=1, allow_empty=True), [])
            with self.assertRaises(DatasetValidationError):
                parse_yolo_label_file(neg_path, num_classes=1, allow_empty=False)

    def test_out_of_bounds_and_invalid_class_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_cls = Path(tmp) / "bad_cls.txt"
            bad_cls.write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                parse_yolo_label_file(bad_cls, num_classes=1)

            oob = Path(tmp) / "oob.txt"
            oob.write_text("0 0.1 0.5 0.5 0.2\n", encoding="utf-8")  # x1 = -0.15 < 0
            with self.assertRaises(OutOfBoundsAnnotationError):
                parse_yolo_label_file(oob, num_classes=1)

    def test_dhash_groups_do_not_chain_transitively_and_keep_exact_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_dir = Path(tmp)
            image_a = image_dir / "a.png"
            image_b = image_dir / "b.png"
            image_b_copy = image_dir / "b_copy.png"
            image_c = image_dir / "c.png"
            _write_dhash_pattern(image_a, set())
            _write_dhash_pattern(image_b, {0, 1, 2})
            image_b_copy.write_bytes(image_b.read_bytes())
            _write_dhash_pattern(image_c, {0, 1, 2, 3, 4, 5})

            groups, path_to_group = find_duplicate_groups(
                [image_a, image_b, image_b_copy, image_c], dhash_threshold=3
            )

            self.assertEqual(path_to_group[image_a], path_to_group[image_b])
            self.assertEqual(path_to_group[image_b], path_to_group[image_b_copy])
            self.assertNotEqual(path_to_group[image_b], path_to_group[image_c])
            self.assertEqual(sorted(len(group) for group in groups), [3])

    def test_inspect_raw_dataset_and_duplicate_grouped_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_img_dir = root / "raw" / "images"
            raw_lbl_dir = root / "raw" / "labels"
            out_dir = root / "improved"
            raw_img_dir.mkdir(parents=True)
            raw_lbl_dir.mkdir(parents=True)

            # 7 distinct positive images + 1 exact duplicate of pos_0, plus 3 distinct negative images
            for idx in range(7):
                img = _make_patterned_image(100 + idx)
                cv2.imwrite(str(raw_img_dir / f"pos_{idx}.jpg"), img)
                write_yolo_label_file(
                    raw_lbl_dir / f"pos_{idx}.txt",
                    [YoloBox(class_id=CLASS_ID, x_center=0.5, y_center=0.5, width=0.4, height=0.4)],
                )

            # Exact duplicate of pos_0
            cv2.imwrite(str(raw_img_dir / "pos_0_dup.jpg"), _make_patterned_image(100))
            write_yolo_label_file(
                raw_lbl_dir / "pos_0_dup.txt",
                [YoloBox(class_id=CLASS_ID, x_center=0.5, y_center=0.5, width=0.4, height=0.4)],
            )

            # 3 valid negative images with empty .txt files
            for idx in range(3):
                cv2.imwrite(str(raw_img_dir / f"neg_{idx}.jpg"), _make_patterned_image(200 + idx))
                write_yolo_label_file(raw_lbl_dir / f"neg_{idx}.txt", [])

            report = inspect_raw_dataset(raw_img_dir, raw_lbl_dir)
            self.assertEqual(report.total_images, 11)
            self.assertEqual(len(report.positive_images), 8)
            self.assertEqual(len(report.negative_images), 3)
            self.assertEqual(len(report.missing_labels), 0)
            self.assertEqual(len(report.out_of_bounds_annotations), 0)
            self.assertEqual(len(report.duplicate_groups), 1)

            stats = split_dataset(
                raw_images_dir=raw_img_dir,
                raw_labels_dir=raw_lbl_dir,
                output_dataset_dir=out_dir,
                train_ratio=0.70,
                val_ratio=0.20,
                test_ratio=0.10,
                seed=42,
            )
            total_split_imgs = sum(s.image_count for s in stats.values())
            self.assertEqual(total_split_imgs, 11)
            self.assertEqual(sum(s.negative_count for s in stats.values()), 3)

            # Verify pos_0 and pos_0_dup landed in the exact same split (no leakage)
            split_membership = {}
            for sname in ("train", "val", "test"):
                names = {p.name for p in (out_dir / sname / "images").iterdir()}
                if "pos_0.jpg" in names:
                    split_membership["pos_0"] = sname
                if "pos_0_dup.jpg" in names:
                    split_membership["pos_0_dup"] = sname
            self.assertEqual(split_membership["pos_0"], split_membership["pos_0_dup"])

            revalidated = validate_prepared_dataset(out_dir, require_test=True)
            self.assertEqual(revalidated["train"].positive_count + revalidated["val"].positive_count + revalidated["test"].positive_count, 8)
            split_ratios = {"train": 0.70, "val": 0.20, "test": 0.10}
            for stats in revalidated.values():
                self.assertGreater(stats.positive_count, 0)
                self.assertGreater(stats.negative_count, 0)
                ratio = split_ratios[stats.split_name]
                self.assertLessEqual(abs(stats.positive_count - 8 * ratio), 1.2)
                self.assertLessEqual(abs(stats.negative_count - 3 * ratio), 1.2)

            split_by_name = {
                image.name: split_name
                for split_name in ("train", "val", "test")
                for image in (out_dir / split_name / "images").iterdir()
            }
            duplicate_groups, _ = find_duplicate_groups(sorted(raw_img_dir.iterdir()))
            for group in duplicate_groups:
                self.assertEqual(len({split_by_name[path.name] for path in group}), 1)

            yaml_path = root / "data_improved.yaml"
            write_data_yaml(yaml_path, out_dir, use_absolute_path=True)
            parsed_yaml = validate_data_yaml(yaml_path)
            self.assertEqual(parsed_yaml["nc"], 1)


class _FakeScalar:
    def __init__(self, value: float) -> None:
        self._value = value

    def item(self) -> float:
        return self._value


class _FakeCoords:
    def __init__(self, coords: list[float]) -> None:
        self._coords = coords

    def tolist(self) -> list[float]:
        return list(self._coords)


class _FakeDetBox:
    def __init__(self, cls_id: int, xyxy: list[float], conf: float = 0.85) -> None:
        self.cls = [_FakeScalar(float(cls_id))]
        self.conf = [_FakeScalar(float(conf))]
        self.xyxy = [_FakeCoords(xyxy)]


class _FakeResult:
    def __init__(self, boxes: list[_FakeDetBox]) -> None:
        self.boxes = boxes


class AutoAnnotateAndTrainingGuardTests(unittest.TestCase):
    def test_extract_filters_coco_67_and_rejects_oversized_box(self) -> None:
        result = _FakeResult(
            [
                _FakeDetBox(0, [10, 10, 100, 100], 0.90),  # COCO person (ignored)
                _FakeDetBox(COCO_CELL_PHONE_CLASS_ID, [100, 80, 300, 280], 0.82),  # Valid phone
                _FakeDetBox(COCO_CELL_PHONE_CLASS_ID, [0, 0, 635, 475], 0.60),  # Oversized bg box
            ]
        )
        boxes, confs, rejected = extract_cell_phone_boxes(
            result, img_width=640, img_height=480, min_box_area=0.005, max_box_area=0.85
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].class_id, 0)
        self.assertAlmostEqual(confs[0], 0.82, places=2)
        self.assertEqual(len(rejected), 1)

    def test_auto_annotate_skips_existing_and_no_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "raw" / "images"
            labels_dir = root / "raw" / "labels"
            images_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)

            dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
            img_existing = images_dir / "already.jpg"
            img_phone = images_dir / "phone.jpg"
            img_empty = images_dir / "empty.jpg"
            for p in (img_existing, img_phone, img_empty):
                cv2.imwrite(str(p), dummy_img)

            existing_lbl = labels_dir / "already.txt"
            original_content = "0 0.250000 0.250000 0.100000 0.100000\n"
            existing_lbl.write_text(original_content, encoding="utf-8")

            def fake_predictor(img_path: Path, _conf: float) -> list:
                if img_path.name == "phone.jpg":
                    return [_FakeResult([_FakeDetBox(COCO_CELL_PHONE_CLASS_ID, [100, 80, 300, 280], 0.88)])]
                return [_FakeResult([_FakeDetBox(63, [10, 10, 120, 120], 0.70)])]

            summary = auto_annotate_images(
                images_dir=images_dir,
                labels_dir=labels_dir,
                predictor=fake_predictor,
                conf_threshold=0.50,
                overwrite=False,
            )

            self.assertEqual(summary.total_images, 3)
            self.assertEqual(len(summary.annotated), 1)
            self.assertEqual(len(summary.skipped_existing), 1)
            self.assertEqual(summary.no_detection, [img_empty])
            self.assertEqual(existing_lbl.read_text(encoding="utf-8"), original_content)
            self.assertTrue((labels_dir / "phone.txt").is_file())
            self.assertFalse((labels_dir / "empty.txt").exists())

    def test_train_output_never_overwrites_original_best_pt(self) -> None:
        with self.assertRaises(DatasetValidationError):
            resolve_non_overwriting_output_path(BEST_MODEL_PATH)

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            out_path = resolve_non_overwriting_output_path(None, models_dir=models_dir)
            self.assertTrue(out_path.name.startswith("best_improved_"))
            self.assertEqual(out_path.suffix, ".pt")


class OpenCVHelpersTests(unittest.TestCase):
    def test_collection_negative_empty_label_and_duplicate_check(self) -> None:
        img1 = _make_patterned_image(10, width=640, height=480)
        img2 = _make_patterned_image(20, width=640, height=480)
        h1 = compute_dhash_from_array(img1)
        h2 = compute_dhash_from_array(img2)
        self.assertTrue(is_near_duplicate_frame(h1, [h1], threshold=6))
        self.assertFalse(is_near_duplicate_frame(h2, [h1], threshold=6))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs_dir = root / "images"
            lbls_dir = root / "labels"
            saved_neg = save_frame(
                img1,
                output_dir=imgs_dir,
                label_slug="neg_empty_hands",
                is_negative=True,
                labels_dir=lbls_dir,
            )
            neg_lbl = lbls_dir / f"{saved_neg.stem}.txt"
            self.assertTrue(neg_lbl.is_file())
            self.assertEqual(neg_lbl.read_text(encoding="utf-8"), "")

    def test_rendering_helpers_and_display_name(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        hud = draw_collection_hud(
            frame=frame,
            active_label="POSITIVE (0: mobile)",
            color=CLASS_COLORS_BGR[CLASS_ID],
            session_count=3,
            total_count=10,
            auto_capture=False,
            flash_active=True,
            scenario="held_in_hand",
            pos_count=8,
            neg_count=2,
        )
        self.assertEqual(hud.shape, frame.shape)

        state = AnnotatorState()
        state.boxes.append(YoloBox(class_id=CLASS_ID, x_center=0.5, y_center=0.5, width=0.3, height=0.3))
        canvas = draw_annotation_canvas(frame, state, index=0, total=5, image_name="mobile_1.jpg")
        self.assertEqual(canvas.shape, frame.shape)

        display_name = resolve_display_name({0: "mobile"}, 0)
        self.assertEqual(display_name, DISPLAY_CLASS_NAME)
        self.assertEqual(display_name, "Mobile")

        detections = [(0, display_name, 0.92, (40, 60, 200, 240))]
        detected_frame = draw_detections(frame, detections, conf_threshold=0.50, fps=28.5)
        self.assertEqual(detected_frame.shape, frame.shape)
        self.assertEqual(clamp_confidence(1.5), 0.99)
        self.assertEqual(clamp_confidence(0.0), 0.05)


class ScriptCliTests(unittest.TestCase):
    SCRIPTS = (
        "scripts/collect_images.py",
        "scripts/auto_annotate.py",
        "scripts/annotate_images.py",
        "scripts/prepare_dataset.py",
        "scripts/train_model.py",
        "scripts/evaluate_model.py",
        "scripts/detect_webcam.py",
    )

    def test_all_scripts_support_help(self) -> None:
        for script in self.SCRIPTS:
            with self.subTest(script=script):
                proc = subprocess.run(
                    [sys.executable, str(PROJECT_ROOT / script), "--help"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_guards_fail_cleanly_without_dataset_or_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            missing_weights = Path(tmp) / "missing_best.pt"
            missing_yaml = Path(tmp) / "missing_data.yaml"

            cases = [
                (["scripts/auto_annotate.py", "--images-dir", str(empty_dir)],),
                (["scripts/prepare_dataset.py", "--raw-images", str(empty_dir)],),
                (["scripts/prepare_dataset.py", "--output-dir", str(PROJECT_ROOT / "dataset")],),
                (["scripts/train_model.py", "--data", str(missing_yaml)],),
                (["scripts/evaluate_model.py", "--weights", str(missing_weights)],),
                (["scripts/detect_webcam.py", "--weights", str(missing_weights)],),
            ]
            for (cmd_args,) in cases:
                with self.subTest(cmd=cmd_args):
                    proc = subprocess.run(
                        [sys.executable, str(PROJECT_ROOT / cmd_args[0]), *cmd_args[1:]],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("[Error]", proc.stdout)


if __name__ == "__main__":
    unittest.main()
