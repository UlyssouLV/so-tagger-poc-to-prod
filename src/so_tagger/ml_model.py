"""Classical ML baseline: TF-IDF (word + character n-grams) + logistic regression.

Titles are short and full of technical tokens ("c#", "c++", ".net", "asp.net"), so the word
tokenizer keeps the characters ``# + . -`` inside tokens, and character n-grams add robustness
to spelling variants (``jquery`` / ``jQuery's``).
"""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from so_tagger import config

# A token is a run of letters/digits/#/+/./- that ends with a letter, digit, '#' or '+':
# "c#", "c++", ".net", "asp.net-mvc" survive, while a trailing "." or "-" is dropped.
TOKEN_PATTERN = r"[\w#+.\-]*[\w#+]"

# Chosen by 5-fold stratified CV on the training set only (the test set is never used for tuning).
# CV accuracy / macro-F1: LogReg C=30 balanced 0.566 / 0.533, unbalanced 0.557 / 0.513,
# calibrated LinearSVC C=0.3 0.572 / 0.533 (same within +-0.02 std, worse log-loss) -> LogReg,
# which also gives native probabilities.
DEFAULT_C = 30.0


def build_pipeline(C: float = DEFAULT_C, random_state: int = config.RANDOM_STATE) -> Pipeline:
    """Return the untrained sklearn pipeline: word+char TF-IDF features -> logistic regression."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    token_pattern=TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(
        C=C, class_weight="balanced", max_iter=2000, random_state=random_state
    )
    return Pipeline([("features", features), ("clf", classifier)])


class TfidfTagger:
    """Predicts the primary Stack Overflow tag of a post from its title."""

    def __init__(self, C: float = DEFAULT_C, random_state: int = config.RANDOM_STATE) -> None:
        self.pipeline = build_pipeline(C=C, random_state=random_state)
        self._fitted = False

    @property
    def labels(self) -> list[str]:
        """Tags the model can predict, in the classifier's (sorted) order."""
        self._check_fitted()
        return [str(label) for label in self.pipeline.classes_]

    def fit(self, titles: list[str], tags: list[str]) -> TfidfTagger:
        if len(titles) != len(tags):
            raise ValueError("titles and tags must have the same length")
        self.pipeline.fit(list(titles), list(tags))
        self._fitted = True
        return self

    def predict(self, titles: list[str], top_n: int = 3) -> list[list[tuple[str, float]]]:
        """Return, for each title, the ``top_n`` (tag, probability) pairs, most likely first."""
        self._check_fitted()
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        probas = self.pipeline.predict_proba(list(titles))
        labels = self.labels
        results = []
        for row in probas:
            best = row.argsort()[::-1][:top_n]
            results.append([(labels[i], float(row[i])) for i in best])
        return results

    def save(self, path: Path | str = config.ML_MODEL_PATH) -> Path:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        return path

    @classmethod
    def load(cls, path: Path | str = config.ML_MODEL_PATH) -> TfidfTagger:
        tagger = cls.__new__(cls)
        tagger.pipeline = joblib.load(path)
        tagger._fitted = True
        return tagger

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("The model is not trained: call fit() or load() first")
