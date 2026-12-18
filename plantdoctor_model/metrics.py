"""Metrics on NumPy arrays: accuracy, per-class scores, calibration and the app's confidence rule."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def top_k_accuracy(probs: np.ndarray, targets: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float((top == targets[:, None]).any(axis=1).mean())


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets, predictions), 1)
    return cm  # rows: true class, columns: predicted class


def per_class_scores(cm: np.ndarray) -> list[dict]:
    rows = []
    for i in range(len(cm)):
        tp, support, predicted = cm[i, i], cm[i].sum(), cm[:, i].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"precision": float(precision), "recall": float(recall), "f1": float(f1), "support": int(support)})
    return rows


def nll(probs: np.ndarray, targets: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(targets)), targets], 1e-12, None)).mean())


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    """Average gap between confidence and accuracy, weighted by how many predictions fall in each bin."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == targets
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Temperature scaling (Guo et al. 2017): the T that minimizes validation NLL. Accuracy is unchanged."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(5.0), 400))
    losses = [nll(softmax(logits, t), targets) for t in grid]
    return float(grid[int(np.argmin(losses))])


def confidence_rule(probs: np.ndarray, targets: np.ndarray, threshold: float) -> dict:
    """How the app's "Not sure" rule behaves: shown answers vs answers held back."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == targets
    shown = confidence >= threshold
    wrong = ~correct
    return {
        "threshold": threshold,
        "shown_share": float(shown.mean()),
        "accuracy_when_shown": float(correct[shown].mean()) if shown.any() else float("nan"),
        "accuracy_when_not_sure": float(correct[~shown].mean()) if (~shown).any() else float("nan"),
        "mistakes_caught_share": float((wrong & ~shown).sum() / wrong.sum()) if wrong.any() else float("nan"),
    }
