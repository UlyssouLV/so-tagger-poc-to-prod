"""Fine-tune DistilBERT on post titles, evaluate on the shared test split, save model + metrics.

Usage: python scripts/train_dl.py [--epochs 8] [--batch-size 32] [--lr 5e-5] [--max-length 48]

10% of the TRAINING set is held out (stratified) for early stopping and best-epoch selection;
the test set is only used once, for the final evaluation.
"""
from __future__ import annotations

import argparse
import logging
import time

from sklearn.model_selection import train_test_split

from so_tagger import config, dl_model
from so_tagger.data import build_dataset
from so_tagger.dl_model import BertTagger
from so_tagger.evaluation import evaluate, save_report

REPORT_NAME = f"{config.DL_MODEL_DIR.name}_metrics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=dl_model.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=dl_model.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=dl_model.DEFAULT_LR)
    parser.add_argument("--max-length", type=int, default=dl_model.DEFAULT_MAX_LENGTH)
    parser.add_argument("--base-model", default=config.DL_BASE_MODEL)
    parser.add_argument("--patience", type=int, default=dl_model.DEFAULT_PATIENCE)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--device", default=None, help="Force a device (cpu, mps, cuda)")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    dl_model.set_seed(config.RANDOM_STATE)

    data = build_dataset()
    X_fit, X_val, y_fit, y_val = train_test_split(
        data.X_train,
        data.y_train,
        test_size=args.val_size,
        random_state=config.RANDOM_STATE,
        stratify=data.y_train,
    )
    print(f"train={len(X_fit)} val={len(X_val)} test={len(data.X_test)} labels={len(data.labels)}")

    tagger = BertTagger.from_base(
        data.labels, base_model=args.base_model, max_length=args.max_length, device=args.device
    )
    print(f"Fine-tuning {args.base_model} on {tagger.device}")
    start = time.perf_counter()
    history = tagger.fit(
        X_fit,
        y_fit,
        X_val,
        y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
    train_seconds = time.perf_counter() - start
    for record in history:
        print(record)

    predictions = tagger.predict(data.X_test, top_n=3)
    metrics = evaluate(data.y_test, [[tag for tag, _ in row] for row in predictions], data.labels)
    best = max(history, key=lambda r: r["val_accuracy"])
    metrics["model"] = config.DL_MODEL_DIR.name
    metrics["training"] = {
        "base_model": args.base_model,
        "device": str(tagger.device),
        "epochs_max": args.epochs,
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_length": args.max_length,
        "patience": args.patience,
        "val_size": args.val_size,
        "seed": config.RANDOM_STATE,
        "train_seconds": round(train_seconds, 1),
        "history": history,
    }

    model_dir = tagger.save(config.DL_MODEL_DIR)
    report = save_report(metrics, REPORT_NAME)
    print(
        f"Test accuracy={metrics['accuracy']:.4f} top3={metrics['top3_accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} (best epoch {best['epoch']}, {train_seconds:.0f}s)"
    )
    print(f"Model saved to {model_dir}\nMetrics saved to {report}")


if __name__ == "__main__":
    main()
