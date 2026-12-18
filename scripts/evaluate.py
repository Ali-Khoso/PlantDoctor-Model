"""Evaluates the trained model on the leak-free test split and measures its confidence.

    .venv/bin/python scripts/evaluate.py [--name mobilenetv3]

1. Fits a temperature on the validation split. Reported only: the app gets config.SHIPPED_TEMPERATURE.
2. Reports test accuracy, per-class scores, the most common mix-ups and calibration.
3. Shows how the app's "Not sure" rule (below 60%) behaves.
4. Stress-tests a sample of test images under phone-like conditions.

Writes runs/<name>/calibration.json and reports/evaluation.md, metrics.json,
confusion_matrix.csv.
"""

import argparse
import csv
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plantdoctor_model import config  # noqa: E402
from plantdoctor_model.data import LeafDataset, eval_transform  # noqa: E402
from plantdoctor_model.metrics import (  # noqa: E402
    confidence_rule, confusion_matrix, expected_calibration_error, fit_temperature, nll,
    per_class_scores, softmax, top_k_accuracy,
)
from plantdoctor_model.model import load_checkpoint, pick_device  # noqa: E402
from plantdoctor_model.splits import read_split  # noqa: E402


def _jpeg(image: PILImage.Image, quality: int) -> PILImage.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return PILImage.open(io.BytesIO(buffer.getvalue())).convert("RGB")


def _zoom(image: PILImage.Image, keep: float) -> PILImage.Image:
    w, h = image.size
    cw, ch = int(w * keep), int(h * keep)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


# Rough stand-ins for phone photos. None of them adds a cluttered background, which is the
# biggest real-world gap, so treat these numbers as an upper bound.
PERTURBATIONS = {
    "Dim light (50% brightness)": lambda im: ImageEnhance.Brightness(im).enhance(0.5),
    "Bright light (160% brightness)": lambda im: ImageEnhance.Brightness(im).enhance(1.6),
    "Out of focus (blur radius 2)": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "Close-up (center 60%)": lambda im: _zoom(im, 0.6),
    "Rotated 90°": lambda im: im.rotate(90, expand=True),
    "Heavy JPEG compression (quality 20)": lambda im: _jpeg(im, 20),
}


class Perturbed(Dataset):
    """Takes the perturbation's name, because data-loader workers cannot receive a lambda."""

    def __init__(self, base: LeafDataset, name: str) -> None:
        self.base, self.name, self.transform = base, name, eval_transform()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        path, target = self.base.items[i]
        with PILImage.open(path) as image:
            return self.transform(PERTURBATIONS[self.name](image.convert("RGB"))), target


@torch.no_grad()
def predict(model, dataset, device) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=128, num_workers=6)
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(logits), np.concatenate(targets)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="mobilenetv3")
    p.add_argument("--stress-sample", type=int, default=2000)
    args = p.parse_args()

    run_dir = config.RUNS_DIR / args.name
    device = pick_device()
    model, checkpoint = load_checkpoint(run_dir / "best.pt", device)
    labels = checkpoint["labels"]
    n = len(labels)

    val = LeafDataset(read_split(config.SPLITS_DIR / "val.csv"), labels, config.DATASET_DIR, eval_transform())
    test = LeafDataset(read_split(config.SPLITS_DIR / "test.csv"), labels, config.DATASET_DIR, eval_transform())
    val_logits, val_targets = predict(model, val, device)
    test_logits, test_targets = predict(model, test, device)

    temperature = fit_temperature(val_logits, val_targets)
    raw, calibrated = softmax(test_logits), softmax(test_logits, temperature)
    predictions = calibrated.argmax(1)
    cm = confusion_matrix(test_targets, predictions, n)
    scores = per_class_scores(cm)

    rng = random.Random(config.SEED)
    sample = rng.sample(range(len(test)), min(args.stress_sample, len(test)))
    subset = LeafDataset([], labels, config.DATASET_DIR, eval_transform())
    subset.items = [test.items[i] for i in sample]
    stress = {"Original (same sample)": float((calibrated[sample].argmax(1) == test_targets[sample]).mean())}
    for name in PERTURBATIONS:
        logits, targets = predict(model, Perturbed(subset, name), device)
        stress[name] = float((logits.argmax(1) == targets).mean())
        print(f"{name}: {stress[name]:.3f}", flush=True)

    metrics = {
        "checkpoint": {"epoch": checkpoint["epoch"], "val_acc": checkpoint["val_acc"]},
        "test_images": int(len(test_targets)),
        "top1": float((predictions == test_targets).mean()),
        "top3": top_k_accuracy(calibrated, test_targets, 3),
        "macro_f1": float(np.mean([s["f1"] for s in scores])),
        "worst_recall": min((s["recall"], labels[i]) for i, s in enumerate(scores)),
        "temperature": temperature,
        "calibration": {
            "ece_before": expected_calibration_error(raw, test_targets),
            "ece_after": expected_calibration_error(calibrated, test_targets),
            "nll_before": nll(raw, test_targets),
            "nll_after": nll(calibrated, test_targets),
        },
        "app_rule": confidence_rule(softmax(test_logits, config.SHIPPED_TEMPERATURE), test_targets,
                                    config.APP_CONFIDENCE_THRESHOLD),
        "stress_sample": len(sample),
        "stress": stress,
        "per_class": {labels[i]: s for i, s in enumerate(scores)},
    }

    (run_dir / "calibration.json").write_text(json.dumps({"temperature": temperature}, indent=2) + "\n")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (config.REPORTS_DIR / "confusion_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted"] + labels)
        for i, label in enumerate(labels):
            writer.writerow([label] + cm[i].tolist())
    write_report(metrics, labels, cm)
    print(f"test top-1 {metrics['top1']:.4f}  top-3 {metrics['top3']:.4f}  T {temperature:.2f}  "
          f"ECE {metrics['calibration']['ece_before']:.4f} -> {metrics['calibration']['ece_after']:.4f}")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def write_report(m: dict, labels: list[str], cm: np.ndarray) -> None:
    c, rule = m["calibration"], m["app_rule"]
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], i, j) for i in range(len(labels)) for j in range(len(labels)) if off[i, j]), reverse=True)

    lines = [
        "# Evaluation",
        "",
        f"Generated by `scripts/evaluate.py` on the leak-free test split ({m['test_images']:,} images, "
        f"never used for training or model selection). Checkpoint from epoch {m['checkpoint']['epoch']} "
        f"(validation accuracy {pct(m['checkpoint']['val_acc'], 2)}).",
        "",
        "> These are **lab photos**: one leaf, plain background, good light. Expect clearly lower accuracy",
        "> on real phone photos. That is why the app says \"Not sure\" below 60% and shows a disclaimer.",
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Top-1 accuracy | **{pct(m['top1'], 2)}** |",
        f"| Top-3 accuracy | {pct(m['top3'], 2)} |",
        f"| Macro F1 (every class counts equally) | {pct(m['macro_f1'], 2)} |",
        f"| Lowest class recall | {pct(m['worst_recall'][0])} ({m['worst_recall'][1]}) |",
        "",
        "## Confidence calibration",
        "",
        f"Temperature scaling fitted on validation gives T = {m['temperature']:.2f}. It changes how sure the model",
        f"sounds, not which class it picks. **It is not shipped; the app gets T = {config.SHIPPED_TEMPERATURE:.1f} (\"Before\").** Lab photos are",
        "easy, so the fitted value makes the model more confident, also where it is wrong. With busy",
        "backgrounds that hides most mistakes from the \"Not sure\" rule (see `backgrounds.md`). The cost is that",
        "the app sounds less sure than it could on clean photos.",
        "",
        "| | Before | After |",
        "|---|---:|---:|",
        f"| Expected calibration error (lower is better) | {pct(c['ece_before'], 2)} | {pct(c['ece_after'], 2)} |",
        f"| Negative log-likelihood | {c['nll_before']:.4f} | {c['nll_after']:.4f} |",
        "",
        f"## The app's \"Not sure\" rule (below {pct(rule['threshold'], 0)})",
        "",
        "| | Value |",
        "|---|---:|",
        f"| Answers shown | {pct(rule['shown_share'])} |",
        f"| Accuracy of shown answers | {pct(rule['accuracy_when_shown'], 2)} |",
        f"| Accuracy of answers held back as \"Not sure\" | {pct(rule['accuracy_when_not_sure'])} |",
        f"| Share of all mistakes caught by the rule | {pct(rule['mistakes_caught_share'])} |",
        "",
        f"## Stress test ({m['stress_sample']:,} random test images)",
        "",
        "Rough stand-ins for phone photos. None adds a cluttered background, the biggest real-world gap,",
        "so treat these as upper bounds.",
        "",
        "| Condition | Top-1 accuracy |",
        "|---|---:|",
    ] + [f"| {name} | {pct(acc)} |" for name, acc in m["stress"].items()] + [
        "",
        "## Most common mix-ups",
        "",
        "| True class | Predicted as | Images |",
        "|---|---|---:|",
    ] + [f"| {labels[i]} | {labels[j]} | {n} |" for n, i, j in pairs[:10]] + [
        "",
        "## Per class",
        "",
        "| Class | Precision | Recall | F1 | Test images |",
        "|---|---:|---:|---:|---:|",
    ] + [
        f"| {label} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | {s['support']} |"
        for label, s in m["per_class"].items()
    ] + ["", "The full confusion matrix is in `confusion_matrix.csv` (rows: true class).", ""]
    (config.REPORTS_DIR / "evaluation.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
