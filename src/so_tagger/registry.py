"""Lazy loading of the trained models, shared by the CLI and the API."""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from so_tagger import config

MODEL_NAMES = ("ml", "dl")


class Tagger(Protocol):
    labels: list[str]

    def predict(self, titles: list[str], top_n: int = 3) -> list[list[tuple[str, float]]]: ...


def is_available(name: str) -> bool:
    if name == "ml":
        return config.ML_MODEL_PATH.exists()
    if name == "dl":
        return (config.DL_MODEL_DIR / "config.json").exists()
    raise ValueError(f"Unknown model {name!r}, expected one of {MODEL_NAMES}")


@lru_cache(maxsize=None)
def get_model(name: str) -> Tagger:
    """Load a model once and cache it (heavy imports such as torch only happen on demand)."""
    if not is_available(name):
        raise FileNotFoundError(
            f"Model {name!r} not found. Train it (scripts/train_{name}.py)"
            + (" or run scripts/download_bert.py" if name == "dl" else "")
        )
    if name == "ml":
        from so_tagger.ml_model import TfidfTagger

        return TfidfTagger.load(config.ML_MODEL_PATH)
    from so_tagger.dl_model import BertTagger

    return BertTagger.load(config.DL_MODEL_DIR)
