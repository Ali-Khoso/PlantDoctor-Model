"""Paths and constants shared by every script. Change values here, not in the scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "plantvillage"
IMAGES_SUBDIR = "raw/color"
SPLITS_DIR = ROOT / "splits"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
HANDOFF_DIR = ROOT / "handoff"

# Pinned dataset sources, so every download gives the same files.
DATASET_REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
DATASET_COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
OFFICIAL_SPLITS_URL = (
    "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/"
    "9e97599868962bd0079b8db4b7f1efa9185fa1e7/splits/color_{split}.txt"
)

NUM_CLASSES = 38
IMAGE_SIZE = 224
# ImageNet statistics, because the backbone was pretrained on ImageNet. Applied inside the model.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SEED = 42
VAL_FRACTION = 0.10

MODEL_NAME = "PlantDiseaseClassifier"
MODEL_VERSION = "1.0.0"
# The app shows "Not sure" below this confidence (ScanStatus.minimumConfidence).
APP_CONFIDENCE_THRESHOLD = 0.60
# Temperature baked into the exported model. The value fitted on lab photos (about 0.5) makes the
# model more confident, so on busy backgrounds the "Not sure" rule misses most mistakes. 1.0 keeps
# it cautious. See reports/backgrounds.md.
SHIPPED_TEMPERATURE = 1.0
