"""Train the TF-IDF + logistic regression tagger, evaluate it on the test split and save it.

Usage:
    python scripts/train_ml.py [--top-k 20] [--data data/stackoverflow_posts.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from so_tagger import AUTHOR, config
from so_tagger.data import build_dataset
from so_tagger.evaluation import evaluate, save_report
from so_tagger.ml_model import TfidfTagger

REPORT_NAME = f"{AUTHOR}_tfidf_logreg_metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top-k", type=int, default=config.TOP_K_TAGS, help="number of tags kept")
    parser.add_argument("--data", type=Path, default=config.DATA_PATH, help="raw CSV path")
    parser.add_argument("--output", type=Path, default=config.ML_MODEL_PATH, help="model path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = build_dataset(args.data, top_k=args.top_k)
    print(f"Train: {len(dataset.X_train)} titles | Test: {len(dataset.X_test)} | "
          f"{len(dataset.labels)} tags")

    tagger = TfidfTagger().fit(dataset.X_train, dataset.y_train)
    predictions = tagger.predict(dataset.X_test, top_n=3)
    metrics = evaluate(
        dataset.y_test,
        [[tag for tag, _ in preds] for preds in predictions],
        dataset.labels,
    )
    metrics["model"] = "tfidf_word_char + logistic_regression"
    clf = tagger.pipeline.named_steps["clf"]
    metrics["params"] = {"C": clf.C, "class_weight": clf.class_weight, "top_k": args.top_k}

    model_path = tagger.save(args.output)
    report_path = save_report(metrics, REPORT_NAME)
    print(f"Accuracy      : {metrics['accuracy']:.4f}")
    print(f"Top-3 accuracy: {metrics['top3_accuracy']:.4f}")
    print(f"Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"Weighted F1   : {metrics['weighted_f1']:.4f}")
    print(f"Model saved to  {model_path}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
