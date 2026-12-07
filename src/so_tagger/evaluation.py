"""Model-agnostic evaluation helpers shared by the ML and DL pipelines."""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score

from so_tagger import config


def evaluate(y_true: list[str], y_pred_top: list[list[str]], labels: list[str]) -> dict:
    """Compute test metrics from ranked predictions.

    ``y_pred_top[i]`` is the list of predicted labels for sample ``i``, best first;
    its first element is the top-1 prediction.
    """
    if len(y_true) != len(y_pred_top):
        raise ValueError("y_true and y_pred_top must have the same length")
    if not y_true:
        raise ValueError("Cannot evaluate on an empty set")

    y_pred = [preds[0] for preds in y_pred_top]
    top3_hits = [truth in preds[:3] for truth, preds in zip(y_true, y_pred_top)]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": sum(top3_hits) / len(top3_hits),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "n_test": len(y_true),
        "per_class": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


def save_report(metrics: dict, name: str) -> Path:
    """Write ``metrics`` as JSON to ``reports/{name}.json`` and return the path."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return path
