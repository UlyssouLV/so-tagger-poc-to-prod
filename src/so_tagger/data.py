"""Data loading and preparation, shared by the ML and DL pipelines.

Every model is trained and evaluated on exactly the same split so that results compare fairly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from so_tagger import config

REQUIRED_COLUMNS = {"post_id", "tag_name", "tag_position", "title"}


@dataclass(frozen=True)
class Dataset:
    """A train/test split of (title, primary tag) pairs plus the label vocabulary."""

    X_train: list[str]
    X_test: list[str]
    y_train: list[str]
    y_test: list[str]
    labels: list[str]


def load_raw(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV (one row per (post, tag)) and check its schema."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df


def to_primary_tag(df: pd.DataFrame, top_k: int = config.TOP_K_TAGS) -> pd.DataFrame:
    """Keep one row per post, its primary tag, and only posts whose tag is in the top_k."""
    primary = (
        df[df["tag_position"] == 0][["post_id", "title", "tag_name"]]
        .dropna()
        .drop_duplicates("post_id")
    )
    primary["title"] = primary["title"].astype(str).str.strip()
    primary = primary[primary["title"] != ""]
    top_tags = primary["tag_name"].value_counts().nlargest(top_k).index
    return primary[primary["tag_name"].isin(top_tags)].reset_index(drop=True)


def build_dataset(
    path: Path | str = config.DATA_PATH,
    top_k: int = config.TOP_K_TAGS,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Dataset:
    """Load, filter and split (stratified) the data: the single entry point for training."""
    primary = to_primary_tag(load_raw(path), top_k)
    X_train, X_test, y_train, y_test = train_test_split(
        primary["title"].tolist(),
        primary["tag_name"].tolist(),
        test_size=test_size,
        random_state=random_state,
        stratify=primary["tag_name"],
    )
    return Dataset(X_train, X_test, y_train, y_test, sorted(primary["tag_name"].unique()))
