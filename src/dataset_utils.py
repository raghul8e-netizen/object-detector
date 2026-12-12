"""Utilities for YOLO bounding-box validation, duplicate detection, inspection, and splitting."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import random
import shutil
from typing import Iterable

import cv2
import numpy as np
import yaml

from src.config import (
    CLASSES,
    DATA_YAML_PATH,
    DATASET_DIR,
    DEFAULT_DHASH_THRESHOLD,
    IMAGE_EXTENSIONS,
    IMPROVED_DATA_YAML_PATH,
    IMPROVED_DATASET_DIR,
    IMPROVED_V2_DATASET_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)


class DatasetValidationError(RuntimeError):
    """Raised when the dataset is missing, empty, or contains invalid annotations."""


class OutOfBoundsAnnotationError(DatasetValidationError):
    """Raised when a YOLO bounding box extends outside image boundaries [0, 1]."""


@dataclass(frozen=True)
class YoloBox:
    """Normalized YOLO bounding box (class_id, x_center, y_center, width, height)."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        """Format box as a single YOLO annotation line."""
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} "
            f"{self.y_center:.6f} "
            f"{self.width:.6f} "
            f"{self.height:.6f}"
        )

    def to_xyxy_pixels(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        """Convert normalized YOLO box to pixel coordinates (x1, y1, x2, y2)."""
        x1 = int(round((self.x_center - self.width / 2.0) * img_width))
        y1 = int(round((self.y_center - self.height / 2.0) * img_height))
        x2 = int(round((self.x_center + self.width / 2.0) * img_width))
        y2 = int(round((self.y_center + self.height / 2.0) * img_height))
        x1 = max(0, min(img_width - 1, x1))
        y1 = max(0, min(img_height - 1, y1))
        x2 = max(0, min(img_width - 1, x2))
        y2 = max(0, min(img_height - 1, y2))
        return x1, y1, x2, y2

    @classmethod
    def from_xyxy_pixels(
        cls,
        class_id: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        img_width: int,
        img_height: int,
    ) -> "YoloBox":
        """Create a normalized YoloBox from pixel coordinates."""
        if img_width <= 0 or img_height <= 0:
            raise ValueError("Image dimensions must be positive.")

        left = max(0.0, min(float(x1), float(x2)))
        right = min(float(img_width), max(float(x1), float(x2)))
        top = max(0.0, min(float(y1), float(y2)))
        bottom = min(float(img_height), max(float(y1), float(y2)))

        box_w = right - left
        box_h = bottom - top
        if box_w <= 1.0 or box_h <= 1.0:
            raise ValueError("Bounding box must have positive width and height.")

        x_center = ((left + right) / 2.0) / img_width
        y_center = ((top + bottom) / 2.0) / img_height
        norm_w = box_w / img_width
        norm_h = box_h / img_height
        return cls(
            class_id=class_id,
            x_center=x_center,
            y_center=y_center,
            width=norm_w,
            height=norm_h,
        )


def list_image_files(directory: Path, recursive: bool = True) -> list[Path]:
    """Return sorted image files in a directory."""
    if not directory.exists():
        return []
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def parse_yolo_label_file(
    label_path: Path,
    num_classes: int = len(CLASSES),
    allow_empty: bool = False,
    bounds_tolerance: float = 1e-4,
) -> list[YoloBox]:
    """Parse and validate a YOLO .txt annotation file.

    Empty .txt files are valid when `allow_empty=True` (negative/background images).
    """
    if not label_path.exists():
        raise DatasetValidationError(f"Missing label file: {label_path}")

    raw_text = label_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        if allow_empty:
            return []
        raise DatasetValidationError(f"Label file is empty: {label_path}")

    boxes: list[YoloBox] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise DatasetValidationError(
                f"{label_path}:{line_no} expected 5 values (class x y w h), got {len(parts)}"
            )
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = (float(val) for val in parts[1:])
        except ValueError as exc:
            raise DatasetValidationError(
                f"{label_path}:{line_no} contains non-numeric values: {line}"
            ) from exc

        if not (0 <= class_id < num_classes):
            raise DatasetValidationError(
                f"{label_path}:{line_no} invalid class_id {class_id} (expected 0..{num_classes - 1})"
            )

        for field_name, val in (
            ("x_center", x_center),
            ("y_center", y_center),
            ("width", width),
            ("height", height),
        ):
            if not (0.0 <= val <= 1.0):
                raise OutOfBoundsAnnotationError(
                    f"{label_path}:{line_no} {field_name}={val} outside [0, 1] range"
                )

        if width <= 0.0 or height <= 0.0:
            raise DatasetValidationError(
                f"{label_path}:{line_no} width and height must be > 0"
            )

        x1 = x_center - width / 2.0
        x2 = x_center + width / 2.0
        y1 = y_center - height / 2.0
        y2 = y_center + height / 2.0
        if (
            x1 < -bounds_tolerance
            or y1 < -bounds_tolerance
            or x2 > 1.0 + bounds_tolerance
            or y2 > 1.0 + bounds_tolerance
        ):
            raise OutOfBoundsAnnotationError(
                f"{label_path}:{line_no} box ({x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}) "
                "extends outside image boundaries [0, 1]"
            )

        boxes.append(
            YoloBox(
                class_id=class_id,
                x_center=x_center,
                y_center=y_center,
                width=width,
                height=height,
            )
        )

    if not boxes and not allow_empty:
        raise DatasetValidationError(f"No bounding boxes found in {label_path}")
    return boxes


def write_yolo_label_file(label_path: Path, boxes: Iterable[YoloBox]) -> None:
    """Write a list of YoloBox objects (or empty negative label) to a YOLO .txt file."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [box.to_yolo_line() for box in boxes]
    content = "\n".join(lines) + ("\n" if lines else "")
    label_path.write_text(content, encoding="utf-8")


def resolve_raw_label_path(
    image_path: Path,
    raw_images_dir: Path,
    raw_labels_dir: Path,
) -> Path | None:
    """Locate the matching .txt label file for a raw image."""
    candidates: list[Path] = []
    try:
        rel_path = image_path.relative_to(raw_images_dir)
        candidates.append((raw_labels_dir / rel_path).with_suffix(".txt"))
    except ValueError:
        pass
    candidates.append(raw_labels_dir / f"{image_path.stem}.txt")
    candidates.append(image_path.with_suffix(".txt"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash_from_array(image: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) for a BGR or grayscale image array."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    hash_val = 0
    for bit in diff.flatten():
        hash_val = (hash_val << 1) | int(bool(bit))
    return hash_val


def compute_dhash(image_path: Path) -> int | None:
    """Compute 64-bit perceptual dHash for an image file."""
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    return compute_dhash_from_array(image)


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def find_duplicate_groups(
    image_paths: list[Path],
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> tuple[list[list[Path]], dict[Path, int]]:
    """Cluster exact duplicates and pairwise-bounded perceptual near-duplicates.

    Returns (duplicate_groups_with_size>=2, mapping_of_path_to_group_index).
    """
    n = len(image_paths)
    if n == 0:
        return [], {}

    dhashes: list[int | None] = []
    exact_groups: dict[str, list[int]] = {}

    for idx, path in enumerate(image_paths):
        sha = compute_file_sha256(path)
        exact_groups.setdefault(sha, []).append(idx)
        dhashes.append(compute_dhash(path))

    # Exact file matches are atomic. Add near-duplicates only when every pair
    # across the candidate and an existing group is within the threshold.
    all_groups: list[list[int]] = []
    sorted_exact_groups = sorted(
        exact_groups.values(),
        key=lambda indices: min(str(image_paths[idx]) for idx in indices),
    )
    for exact_group in sorted_exact_groups:
        best_cluster: int | None = None
        best_distance: int | None = None
        if dhash_threshold >= 0 and all(dhashes[idx] is not None for idx in exact_group):
            for cluster_idx, cluster in enumerate(all_groups):
                if any(dhashes[idx] is None for idx in cluster):
                    continue
                distances = [
                    hamming_distance(dhashes[left], dhashes[right])
                    for left in exact_group
                    for right in cluster
                ]
                if distances and max(distances) <= dhash_threshold:
                    cluster_distance = max(distances)
                    if best_distance is None or cluster_distance < best_distance:
                        best_cluster = cluster_idx
                        best_distance = cluster_distance

        if best_cluster is None:
            all_groups.append(list(exact_group))
        else:
            all_groups[best_cluster].extend(exact_group)

    path_to_group: dict[Path, int] = {}
    groups_as_paths: list[list[Path]] = []
    for gid, group_indices in enumerate(all_groups):
        group_paths = [image_paths[idx] for idx in group_indices]
        groups_as_paths.append(group_paths)
        for path in group_paths:
            path_to_group[path] = gid

    duplicate_groups = [grp for grp in groups_as_paths if len(grp) > 1]
    return duplicate_groups, path_to_group


@dataclass
class RawDatasetReport:
    """Comprehensive verification report for raw images and annotations."""

    total_images: int = 0
    positive_images: list[Path] = field(default_factory=list)
    negative_images: list[Path] = field(default_factory=list)
    missing_labels: list[Path] = field(default_factory=list)
    invalid_annotations: list[tuple[Path, str]] = field(default_factory=list)
    out_of_bounds_annotations: list[tuple[Path, str]] = field(default_factory=list)
    duplicate_groups: list[list[Path]] = field(default_factory=list)
    total_boxes: int = 0

    @property
    def images_without_phone(self) -> list[Path]:
        """All images that currently have no phone bounding boxes (negatives + missing)."""
        return list(self.negative_images) + list(self.missing_labels)


def inspect_raw_dataset(
    images_dir: Path,
    labels_dir: Path,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> RawDatasetReport:
    """Inspect raw dataset for positives, valid empty negatives, errors, bounds, and duplicates."""
    images = list_image_files(images_dir, recursive=True)
    report = RawDatasetReport(total_images=len(images))
    if not images:
        return report

    for img_path in images:
        lbl_path = resolve_raw_label_path(img_path, images_dir, labels_dir)
        if lbl_path is None:
            report.missing_labels.append(img_path)
            continue
        try:
            boxes = parse_yolo_label_file(
                lbl_path,
                num_classes=len(CLASSES),
                allow_empty=True,
            )
            if boxes:
                report.positive_images.append(img_path)
                report.total_boxes += len(boxes)
            else:
                report.negative_images.append(img_path)
        except OutOfBoundsAnnotationError as exc:
            report.out_of_bounds_annotations.append((img_path, str(exc)))
        except DatasetValidationError as exc:
            report.invalid_annotations.append((img_path, str(exc)))

    dup_groups, _group_map = find_duplicate_groups(images, dhash_threshold=dhash_threshold)
    report.duplicate_groups = dup_groups
    return report


@dataclass
class SplitStats:
    """Summary statistics for a dataset split."""

    split_name: str
    image_count: int
    positive_count: int
    negative_count: int
    box_count: int
    class_counts: dict[int, int]


def validate_prepared_dataset(
    dataset_dir: Path = IMPROVED_DATASET_DIR,
    require_test: bool = False,
) -> dict[str, SplitStats]:
    """Verify that train/val (and optionally test) folders have valid YOLO image-label pairs.

    Supports both positive images (non-empty .txt) and negative images (empty .txt).
    """
    required_splits = ["train", "val"] + (["test"] if require_test else [])
    optional_splits = [] if require_test else ["test"]
    results: dict[str, SplitStats] = {}

    for split_name in required_splits + optional_splits:
        images_dir = dataset_dir / split_name / "images"
        labels_dir = dataset_dir / split_name / "labels"
        is_required = split_name in required_splits

        if not images_dir.exists() or not labels_dir.exists():
            if is_required:
                raise DatasetValidationError(
                    f"Missing '{split_name}' directories ({images_dir} / {labels_dir}). "
                    "Run scripts/prepare_dataset.py after annotating your images."
                )
            continue

        images = list_image_files(images_dir, recursive=False)
        if not images:
            if is_required:
                raise DatasetValidationError(
                    f"No images found in '{images_dir}'. "
                    "Collect, annotate, and split your dataset before training or evaluating."
                )
            results[split_name] = SplitStats(
                split_name, 0, 0, 0, 0, {i: 0 for i in range(len(CLASSES))}
            )
            continue

        class_counts = {i: 0 for i in range(len(CLASSES))}
        total_boxes = 0
        positive_count = 0
        negative_count = 0

        for image_path in images:
            label_path = labels_dir / f"{image_path.stem}.txt"
            boxes = parse_yolo_label_file(
                label_path,
                num_classes=len(CLASSES),
                allow_empty=True,
            )
            if boxes:
                positive_count += 1
                for box in boxes:
                    class_counts[box.class_id] += 1
                    total_boxes += 1
            else:
                negative_count += 1

        if is_required and positive_count == 0:
            raise DatasetValidationError(
                f"Split '{split_name}' has {negative_count} negative image(s) and 0 positive images."
            )

        results[split_name] = SplitStats(
            split_name=split_name,
            image_count=len(images),
            positive_count=positive_count,
            negative_count=negative_count,
            box_count=total_boxes,
            class_counts=class_counts,
        )

    return results


def write_data_yaml(
    data_yaml_path: Path = IMPROVED_DATA_YAML_PATH,
    dataset_dir: Path = IMPROVED_DATASET_DIR,
    use_absolute_path: bool = False,
) -> Path:
    """Write or update a YOLO data.yaml for the single mobile class."""
    if use_absolute_path:
        dataset_path_str = str(dataset_dir.resolve())
    else:
        try:
            rel = dataset_dir.resolve().relative_to(PROJECT_ROOT.resolve())
            dataset_path_str = f"./{rel.as_posix()}"
        except ValueError:
            dataset_path_str = str(dataset_dir.resolve())

    payload = {
        "path": dataset_path_str,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": {idx: name for idx, name in enumerate(CLASSES)},
    }
    data_yaml_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return data_yaml_path


def validate_data_yaml(data_yaml_path: Path = DATA_YAML_PATH) -> dict:
    """Ensure data.yaml exists and is configured strictly for class 0 ('mobile')."""
    if not data_yaml_path.is_file():
        raise DatasetValidationError(f"data.yaml not found at {data_yaml_path}.")

    payload = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DatasetValidationError(f"Invalid YAML structure in {data_yaml_path}.")

    nc = payload.get("nc")
    names = payload.get("names")
    if nc != len(CLASSES):
        raise DatasetValidationError(
            f"{data_yaml_path} must define nc={len(CLASSES)} (found nc={nc!r})."
        )

    expected_names = {idx: name for idx, name in enumerate(CLASSES)}
    if isinstance(names, list):
        normalized_names = {idx: str(name) for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        normalized_names = {int(k): str(v) for k, v in names.items()}
    else:
        normalized_names = {}

    if normalized_names != expected_names:
        raise DatasetValidationError(
            f"{data_yaml_path} must define names={expected_names} (found {names!r})."
        )
    return payload


def resolve_dataset_dir_from_yaml(data_yaml_path: Path) -> Path:
    """Resolve the dataset root directory declared by a data YAML file."""
    payload = validate_data_yaml(data_yaml_path)
    raw_path = payload.get("path", "./dataset")
    candidate = Path(str(raw_path))
    if candidate.is_absolute():
        return candidate
    return (data_yaml_path.resolve().parent / candidate).resolve()


def _assign_groups_to_splits(
    groups: list[list[tuple[Path, Path, list[YoloBox]]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> dict[str, list[tuple[Path, Path, list[YoloBox]]]]:
    """Assign whole groups while balancing class and total-image targets."""
    assigned: dict[str, list[tuple[Path, Path, list[YoloBox]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    if not groups:
        return assigned

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active_splits = [split for split in ("train", "val", "test") if ratios[split] > 0]
    metrics = ["positive", "negative", "total"]

    def group_counts(group: list[tuple[Path, Path, list[YoloBox]]]) -> dict[str, int]:
        positive = sum(bool(item[2]) for item in group)
        return {"positive": positive, "negative": len(group) - positive, "total": len(group)}

    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    shuffled_groups.sort(key=len, reverse=True)
    group_data = [(group, group_counts(group)) for group in shuffled_groups]
    totals = {
        metric: sum(counts[metric] for _group, counts in group_data)
        for metric in metrics
    }
    targets = {
        split: {metric: totals[metric] * ratios[split] for metric in metrics}
        for split in active_splits
    }
    split_counts = {
        split: {metric: 0 for metric in metrics}
        for split in active_splits
    }
    remaining_class_groups = {
        metric: sum(counts[metric] > 0 for _group, counts in group_data)
        for metric in ("positive", "negative")
    }

    for group, counts in group_data:
        for metric in remaining_class_groups:
            remaining_class_groups[metric] -= counts[metric] > 0

        feasible_splits: list[str] = []
        for candidate in active_splits:
            can_preserve_coverage = all(
                remaining_class_groups[metric]
                >= sum(
                    split_counts[split][metric] == 0
                    and not (split == candidate and counts[metric] > 0)
                    for split in active_splits
                )
                for metric in remaining_class_groups
            )
            if can_preserve_coverage:
                feasible_splits.append(candidate)

        if not feasible_splits:
            feasible_splits = active_splits

        candidate_scores: list[tuple[float, float, str]] = []
        for candidate in feasible_splits:
            score = 0.0
            for split in active_splits:
                for metric in metrics:
                    projected = split_counts[split][metric]
                    if split == candidate:
                        projected += counts[metric]
                    scale = max(totals[metric], 1)
                    error = (projected - targets[split][metric]) / scale
                    score += error * error
            candidate_scores.append((score, rng.random(), candidate))

        best_split = min(candidate_scores)[2]
        assigned[best_split].extend(group)
        for metric in metrics:
            split_counts[best_split][metric] += counts[metric]

    return assigned


def split_dataset(
    raw_images_dir: Path,
    raw_labels_dir: Path,
    output_dataset_dir: Path = IMPROVED_V2_DATASET_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
    clean_output: bool = True,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
) -> dict[str, SplitStats]:
    """Validate raw annotated pairs (positive & empty negative) and split without duplicate leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio:.4f})"
        )
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio < 0:
        raise ValueError("train_ratio and val_ratio must be > 0, and test_ratio must be >= 0.")

    protected_roots = (
        IMPROVED_DATASET_DIR,
        RAW_DIR,
        RAW_IMAGES_DIR,
        RAW_LABELS_DIR,
        TEST_DIR,
        TRAIN_DIR,
        VAL_DIR,
    )
    resolved_output = output_dataset_dir.resolve()
    protected_output = resolved_output == DATASET_DIR.resolve() or any(
        resolved_output == protected_root.resolve()
        or protected_root.resolve() in resolved_output.parents
        for protected_root in protected_roots
    )
    if protected_output:
        raise ValueError(f"Refusing to overwrite a protected dataset directory: {resolved_output}")

    raw_images = list_image_files(raw_images_dir, recursive=True)
    if not raw_images:
        raise DatasetValidationError(
            f"No raw images found in {raw_images_dir}. "
            "Run scripts/collect_images.py first."
        )

    valid_pairs: list[tuple[Path, Path, list[YoloBox]]] = []
    unannotated: list[Path] = []

    for img_path in raw_images:
        lbl_path = resolve_raw_label_path(img_path, raw_images_dir, raw_labels_dir)
        if lbl_path is None:
            unannotated.append(img_path)
            continue
        boxes = parse_yolo_label_file(lbl_path, num_classes=len(CLASSES), allow_empty=True)
        valid_pairs.append((img_path, lbl_path, boxes))

    if not valid_pairs:
        raise DatasetValidationError(
            f"Found {len(raw_images)} image(s) in {raw_images_dir}, "
            f"but 0 annotated label files in {raw_labels_dir}. "
            "Run scripts/annotate_images.py to annotate your images before preparing the dataset."
        )

    if unannotated:
        print(
            f"[Warning] Skipping {len(unannotated)} unannotated image(s) without .txt labels."
        )

    positive_pairs = [pair for pair in valid_pairs if len(pair[2]) > 0]
    if not positive_pairs:
        raise DatasetValidationError(
            "Dataset contains only negative images and 0 positive mobile phone annotations."
        )

    pair_by_img = {pair[0]: pair for pair in valid_pairs}
    valid_imgs = [p[0] for p in valid_pairs]
    _dup_groups, path_to_gid = find_duplicate_groups(valid_imgs, dhash_threshold=dhash_threshold)

    grouped: dict[int, list[tuple[Path, Path, list[YoloBox]]]] = {}
    for img_path in valid_imgs:
        gid = path_to_gid[img_path]
        grouped.setdefault(gid, []).append(pair_by_img[img_path])

    rng = random.Random(seed)
    splits = _assign_groups_to_splits(
        list(grouped.values()), train_ratio, val_ratio, test_ratio, rng
    )

    for split_name in ("train", "val", "test"):
        img_out_dir = output_dataset_dir / split_name / "images"
        lbl_out_dir = output_dataset_dir / split_name / "labels"
        if clean_output:
            if img_out_dir.exists():
                shutil.rmtree(img_out_dir)
            if lbl_out_dir.exists():
                shutil.rmtree(lbl_out_dir)
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    for split_name, items in splits.items():
        img_out_dir = output_dataset_dir / split_name / "images"
        lbl_out_dir = output_dataset_dir / split_name / "labels"

        for idx, (img_path, lbl_path, _boxes) in enumerate(items):
            stem = img_path.stem
            candidate_name = f"{stem}{img_path.suffix.lower()}"
            if candidate_name in used_names:
                candidate_name = f"{stem}_{idx}{img_path.suffix.lower()}"
            used_names.add(candidate_name)

            dest_img = img_out_dir / candidate_name
            dest_lbl = lbl_out_dir / f"{dest_img.stem}.txt"
            shutil.copy2(img_path, dest_img)
            shutil.copy2(lbl_path, dest_lbl)

    return validate_prepared_dataset(output_dataset_dir, require_test=test_ratio > 0)
