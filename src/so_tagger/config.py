"""Central configuration: paths, hyper-parameters shared by every model."""
from pathlib import Path

from so_tagger import AUTHOR

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "stackoverflow_posts.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Task definition: predict the primary tag (tag_position == 0) among the TOP_K most frequent.
TOP_K_TAGS = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Model artefacts: the author's name is part of every filename (delivery requirement).
ML_MODEL_PATH = MODELS_DIR / f"{AUTHOR}_tfidf_logreg.joblib"
DL_MODEL_DIR = MODELS_DIR / f"{AUTHOR}_distilbert_finetuned"
DL_BASE_MODEL = "distilbert-base-uncased"
