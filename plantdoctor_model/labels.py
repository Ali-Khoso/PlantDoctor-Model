"""Class labels. The order is the model's output order and must match the app's labels.json."""

import json
from pathlib import Path


def labels_from_folders(names: list[str]) -> list[str]:
    """Sorted by code point, the same order as the app's labels.json and the spec's list."""
    return sorted(names)


def save_labels(path: Path, labels: list[str]) -> None:
    path.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")


def load_labels(path: Path) -> list[str]:
    labels = json.loads(path.read_text())
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError(f"{path} must be a JSON array of strings")
    return labels
