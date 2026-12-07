"""Tests of the TF-IDF tagger and of the shared evaluation helpers (no trained artefact needed)."""
import json
import re

import pytest

from so_tagger import config
from so_tagger.evaluation import evaluate, save_report
from so_tagger.ml_model import TOKEN_PATTERN, TfidfTagger

TITLES = [
    "How to read a file in python",
    "python list comprehension syntax",
    "pandas dataframe in python",
    "java NullPointerException on string",
    "java generics wildcard",
    "spring boot java bean",
    "c# LINQ query on list",
    "c# async await task",
    "events in c# winforms",
]
TAGS = ["python"] * 3 + ["java"] * 3 + ["c#"] * 3


@pytest.fixture(scope="module")
def tagger():
    return TfidfTagger().fit(TITLES, TAGS)


def test_tokenizer_keeps_technical_tokens():
    tokens = re.findall(TOKEN_PATTERN, "using c# and c++ with .net / asp.net-mvc.")
    assert {"c#", "c++", ".net", "asp.net-mvc"} <= set(tokens)


def test_labels(tagger):
    assert tagger.labels == ["c#", "java", "python"]


def test_predict_shape_order_and_probabilities(tagger):
    predictions = tagger.predict(["python file", "c# task"], top_n=2)
    assert len(predictions) == 2
    for preds in predictions:
        assert len(preds) == 2
        probas = [p for _, p in preds]
        assert probas == sorted(probas, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probas)
        assert sum(probas) <= 1.0 + 1e-9
    assert predictions[0][0][0] == "python"
    assert predictions[1][0][0] == "c#"


def test_predict_top_n_larger_than_labels(tagger):
    preds = tagger.predict(["java"], top_n=10)[0]
    assert len(preds) == 3
    assert sum(p for _, p in preds) == pytest.approx(1.0)


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        TfidfTagger().predict(["anything"])


def test_save_load_round_trip(tagger, tmp_path):
    path = tagger.save(tmp_path / "model.joblib")
    loaded = TfidfTagger.load(path)
    sample = ["java string", "python pandas", "something else"]
    assert loaded.labels == tagger.labels
    assert loaded.predict(sample) == tagger.predict(sample)


def test_evaluate_toy_case():
    y_true = ["a", "b", "c", "a"]
    y_pred_top = [["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"], ["b", "c", "d"]]
    metrics = evaluate(y_true, y_pred_top, labels=["a", "b", "c"])
    assert metrics["accuracy"] == pytest.approx(0.25)
    assert metrics["top3_accuracy"] == pytest.approx(0.75)
    assert metrics["n_test"] == 4
    # a: P=1/3 R=1/2 F1=0.4 ; b and c: F1=0
    assert metrics["macro_f1"] == pytest.approx(0.4 / 3)
    assert metrics["weighted_f1"] == pytest.approx(0.4 * 2 / 4)
    assert set(metrics["per_class"]) >= {"a", "b", "c", "macro avg"}


def test_evaluate_length_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate(["a"], [["a"], ["b"]], labels=["a", "b"])


def test_save_report(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    path = save_report({"accuracy": 0.5}, "toy")
    assert path == tmp_path / "reports" / "toy.json"
    assert json.loads(path.read_text()) == {"accuracy": 0.5}
