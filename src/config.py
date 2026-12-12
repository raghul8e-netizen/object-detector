"""Shared configuration and constants for the single-class Mobile Phone detection pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
IMPROVED_DATASET_DIR = DATASET_DIR / "improved"
RAW_DIR = DATASET_DIR / "raw"
RAW_IMAGES_DIR = RAW_DIR / "images"
RAW_LABELS_DIR = RAW_DIR / "labels"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

DATA_YAML_PATH = PROJECT_ROOT / "data.yaml"
IMPROVED_DATA_YAML_PATH = PROJECT_ROOT / "data_improved.yaml"
IMPROVED_V2_DATASET_DIR = DATASET_DIR / "improved_v2"
IMPROVED_V2_DATA_YAML_PATH = PROJECT_ROOT / "data_improved_v2.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best.pt"
IMPROVED_MODEL_PREFIX = "best_improved"
RUNS_DIR = PROJECT_ROOT / "runs"

CLASS_ID = 0
CLASS_NAME = "mobile"
DISPLAY_CLASS_NAME = "Mobile"

CLASSES: list[str] = [CLASS_NAME]

CLASS_ID_TO_NAME: dict[int, str] = {CLASS_ID: CLASS_NAME}
CLASS_NAME_TO_ID: dict[str, int] = {CLASS_NAME: CLASS_ID}
DISPLAY_NAMES: dict[int, str] = {CLASS_ID: DISPLAY_CLASS_NAME}

# BGR color for OpenCV bounding boxes (Dodger Blue)
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    CLASS_ID: (255, 144, 30),
}
NEGATIVE_COLOR_BGR: tuple[int, int, int] = (0, 200, 255)

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DEFAULT_CONF_THRESHOLD = 0.50
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_IMG_SIZE = 640

# Recommended dataset collection targets
TARGET_POSITIVE_MIN = 250
TARGET_POSITIVE_MAX = 400
TARGET_NEGATIVE_MIN = 100
TARGET_NEGATIVE_MAX = 150

# Pairwise dHash Hamming distance threshold (out of 64 bits) for near-duplicates
DEFAULT_DHASH_THRESHOLD = 2

POSITIVE_SCENARIOS: list[str] = [
    "angled_views",
    "front_and_back",
    "held_in_hand",
    "on_table_or_bed",
    "varied_distances",
    "varied_lighting",
    "varied_backgrounds",
    "partially_visible",
]

NEGATIVE_SCENARIOS: list[str] = [
    "empty_hands_fingers",
    "fingers_close_camera",
    "empty_table_desk",
    "room_backgrounds",
    "phone_like_objects",
]


def slugify_class_name(class_name: str) -> str:
    """Convert a class name or scenario tag to a filesystem-safe lowercase slug."""
    return class_name.strip().lower().replace(" ", "_")
