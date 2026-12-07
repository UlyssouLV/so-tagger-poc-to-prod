# Stack Overflow tag predictor — From POC to Prod

**Author: UlyssouLV** — EPF 5A, *From POC to Prod*.

Predict the **primary tag** of a Stack Overflow post from its **title**, with two models:

| Deliverable | Model | File |
|---|---|---|
| Machine-learning model | TF-IDF (word 1-2 grams + char 2-5 grams) + Logistic Regression | [`models/UlyssouLV_tfidf_logreg.joblib`](models/UlyssouLV_tfidf_logreg.joblib) |
| Deep-learning model | Fine-tuned `distilbert-base-uncased` (BERT family) | `models/UlyssouLV_distilbert_finetuned/` — 256 MB, attached to the [GitHub Release](../../releases/latest) (`python scripts/download_bert.py`) |

## Results

Same stratified test split for both models (20 % of the data, 654 posts, 20 most frequent primary tags):

| Metric | TF-IDF + LogReg | DistilBERT fine-tuned |
|---|---|---|
| Accuracy | 0.592 | **0.595** |
| Top-3 accuracy | **0.783** | 0.772 |
| Macro-F1 | **0.531** | 0.484 |
| Weighted-F1 | **0.589** | 0.580 |
| Model size | **9.8 MB** | 256 MB |

Full per-class reports: [`reports/`](reports/).

**Takeaway.** On ~2.6k short titles, the fine-tuned transformer only matches the linear baseline on accuracy and does worse on rare tags (macro-F1). The TF-IDF model is 25× lighter and much faster, so it is the sensible production default; BERT would pay off with more data or with the post body. Many errors are between genuinely ambiguous tags (`c#` / `.net` / `asp.net`, `c` / `c++`, `iphone` / `objective-c`), which a multi-label formulation would handle better.

## Method

- **Data** (`data/stackoverflow_posts.csv`): one row per (post, tag). We keep the tag with `tag_position == 0` for each of the 4,609 posts, then the 20 most frequent tags → 3,270 posts, split 80/20 stratified (`random_state=42`).
- **ML**: hyper-parameters chosen by 5-fold CV on the train split only (LogReg `C=30`, `class_weight="balanced"`; a calibrated LinearSVC scored the same). Custom token pattern keeps `c#`, `c++`, `.net`, `asp.net-mvc` intact.
- **DL**: full fine-tuning, AdamW lr 5e-5, linear warm-up, batch 32, max length 48, best epoch selected on a 10 % validation split of train with early stopping (best: epoch 6). Trained in 265 s on an Apple M4 (MPS).
- The test set is never used for any choice.

## Project structure

```
src/so_tagger/
  config.py       paths, hyper-parameters, artefact names
  data.py         loading, primary-tag filtering, shared train/test split
  ml_model.py     TfidfTagger   (fit / predict / save / load)
  dl_model.py     BertTagger    (same interface)
  evaluation.py   shared metrics (accuracy, top-3, F1, per-class)
  registry.py     lazy model loading
  api.py          FastAPI micro-service
scripts/          train_ml.py, train_dl.py, predict.py, download_bert.py
tests/            30 pytest tests (data, both models, API) — no trained artefact or network needed
reports/          test metrics of each model (JSON)
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Train (or download the fine-tuned BERT instead of retraining it)
python scripts/train_ml.py
python scripts/train_dl.py          # ~5 min on Apple Silicon / GPU
python scripts/download_bert.py

# Predict
python scripts/predict.py "How to sort a dictionary by value in Python?" --model ml
python scripts/predict.py "Segmentation fault when using std::vector" --model dl

# Serve as a micro-service, docs at http://127.0.0.1:8000/docs
uvicorn so_tagger.api:app
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"titles": ["How do I parse JSON in C#?"], "model": "ml", "top_n": 3}'

# Tests
pytest -q
```

Docker: `docker build -t so-tagger . && docker run -p 8000:8000 so-tagger` (copies `models/`: download BERT first to serve it).

## From POC to Prod: how the course recommendations are applied

1. **Organized code** — an installable package with one module per responsibility; notebooks are not used.
2. **Version control** — git + GitHub; heavy weights go in a Release, not in the history.
3. **Good practices** — single source of truth for config and data split, a common `predict` interface for both models, type hints.
4. **Portable & reproducible** — `requirements.txt`, `pyproject.toml`, fixed seeds, Dockerfile.
5. **Notebooks limited to exploration** — everything runs from scripts.
6. **Tests** — 30 unit tests, including a tiny random DistilBERT so the DL tests run offline in seconds.
7. **Automation** — GitHub Actions runs the tests and retrains the ML model on every push.
8. **Cloud-ready** — the container runs on any cloud container service.
9. **Micro-service** — the FastAPI `/predict` and `/health` endpoints.
