# YOLOv8 Mobile Phone Object Detection

A Python project for detecting mobile phones in images and live webcam video. It uses a single-class YOLOv8 model with an image-collection, annotation, dataset preparation, training, evaluation, and inference workflow.

## Objectives

- Detect the `mobile` object class and display phone locations and confidence scores.
- Build and validate a dataset containing both phone and no-phone images.
- Reduce data leakage by grouping exact and near-duplicate images before splitting.
- Compare an original model with an improved model using held-out evaluation data.

## Technologies

- Python
- Ultralytics YOLOv8
- OpenCV
- NumPy and PyYAML
- `unittest` for project tests

## YOLOv8 overview

YOLOv8 is a single-stage object detector: it processes an image in one forward pass. Its backbone extracts visual features, its neck combines features at different scales, and its detection head predicts bounding boxes, class labels, and confidence scores. Non-maximum suppression filters overlapping predictions. This project uses one class, `mobile` (class ID `0`).

## Project structure

```text
Object detector/
├── .gitignore
├── README.md
├── requirements.txt
├── data.yaml
├── data_improved.yaml
├── data_improved_v2.yaml
├── models/
│   ├── best.pt
│   └── best_improved_20261211_234505.pt
├── scripts/
│   ├── annotate_images.py
│   ├── auto_annotate.py
│   ├── collect_images.py
│   ├── detect_webcam.py
│   ├── evaluate_model.py
│   ├── prepare_dataset.py
│   └── train_model.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── dataset_utils.py
└── tests/
    └── test_scripts.py
```

The local `dataset/`, `runs/`, `.venv/`, Python caches, and the downloaded `yolov8n.pt` starting checkpoint are not included in the repository. The dataset YAML files describe the expected local dataset layout.

## Dataset

The improved dataset used for the reported evaluation contains:

| Split / category | Images |
| --- | ---: |
| Total | 172 |
| Positive (phone present) | 117 |
| Negative (no phone present) | 55 |
| Train | 121 |
| Validation | 34 |
| Test | 17 |

Images and YOLO label files are intentionally not distributed in this repository. Obtain the project dataset from the project owner through an approved file-sharing method, or create a replacement dataset locally. The collection and annotation scripts can be used to gather webcam images, create draft labels, review them, and prepare a split:

```powershell
python scripts/collect_images.py --mode positive
python scripts/collect_images.py --mode negative
python scripts/auto_annotate.py --conf 0.50
python scripts/annotate_images.py --labeled-only
python scripts/annotate_images.py --unlabeled-only
python scripts/annotate_images.py --verify
python scripts/prepare_dataset.py
```

Review auto-generated annotations manually before training. The preparation script writes the duplicate-grouped improved split under `dataset/improved_v2/` and its configuration to `data_improved_v2.yaml`. Keep the dataset layout and YAML paths aligned when supplying data locally.

## Trained weights

The original model (`models/best.pt`) and improved model (`models/best_improved_20261211_234505.pt`) are included. Each is approximately 6.2 MB, below GitHub's 100 MB per-file limit. The pretrained `yolov8n.pt` starting checkpoint is not included; Ultralytics can download it when training if it is not already available.

## Installation

Use Python 3.10 or newer. From the project root, create and activate a virtual environment in PowerShell, then install the listed dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the activation instructions for your Python installation or run the commands from Command Prompt with `.venv\Scripts\activate.bat`. The virtual environment is local and is not committed.

## Train

Place the dataset in the paths specified by `data_improved_v2.yaml`, then train a new model:

```powershell
python scripts/train_model.py --data data_improved_v2.yaml --epochs 60 --batch 16 --patience 20
```

Training saves a timestamped model under `models/` and training artifacts under `runs/`. It does not overwrite `models/best.pt`. To train from an alternate dataset configuration, pass its YAML file with `--data`.

## Evaluate

Evaluate the included improved checkpoint on the test split:

```powershell
python scripts/evaluate_model.py --weights models/best_improved_20261211_234505.pt --data data_improved_v2.yaml --split test
```

To evaluate the original checkpoint, use `models/best.pt` and the matching dataset YAML:

```powershell
python scripts/evaluate_model.py --weights models/best.pt --data data.yaml --split test
```

Evaluation requires the corresponding dataset locally. Results and plots are written under `runs/val/`.

## Reported improved-model results

| Metric | Result |
| --- | ---: |
| Precision | 100% |
| Recall | 91.46% |
| mAP@50 | 91.09% |
| mAP@50-95 | 65.46% |

Evaluation was performed on a small test set of only 17 images. These results are limited by the dataset size and should not be interpreted as production-level performance or a guarantee of real-world accuracy.

## Webcam detection

Connect a webcam and run:

```powershell
python scripts/detect_webcam.py --weights models/best_improved_20261211_234505.pt --conf 0.50
```

Use `--camera 1` to select another camera index. In the display, adjust the confidence threshold with the trackbar or `+`/`-`, press `S` to save a snapshot, and press `Q` or `Esc` to quit. The original model can be selected with `--weights models/best.pt`.

## Tests

Run the project tests from the activated environment:

```powershell
python -m unittest discover -s tests -v
```

## Limitations and future improvements

- The dataset and test set are small and may not represent different devices, lighting, backgrounds, viewpoints, and phone types.
- The model detects phones only; it does not identify a phone's make, model, or activity.
- Webcam performance depends on camera quality, lighting, hardware, and confidence threshold.
- Collect a larger, more varied dataset; evaluate on independent real-world data; and track per-condition results before considering deployment.
