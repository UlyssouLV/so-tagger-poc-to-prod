"""Fast, offline tests for the DistilBERT tagger.

A tiny randomly-initialised DistilBERT (2 layers, dim 32) and a hand-made vocabulary replace the
real checkpoint, so nothing is downloaded and the whole file runs in a few seconds on CPU.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizer

from so_tagger.dl_model import BertTagger, select_device, set_seed

LABELS = ["java", "javascript", "python"]
WORDS = ["how", "to", "sort", "a", "list", "in", "python", "java", "javascript", "array", "dict"]
TITLES = ["How to sort a list in python", "java array", "javascript sort", "python dict"]
TAGS = ["python", "java", "javascript", "python"]


def make_tagger(max_length: int = 16) -> BertTagger:
    set_seed(0)
    vocab = {tok: i for i, tok in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS])}
    tokenizer = DistilBertTokenizer(vocab=vocab, model_max_length=max_length)
    model_config = DistilBertConfig(
        vocab_size=len(vocab),
        dim=32,
        hidden_dim=64,
        n_layers=2,
        n_heads=2,
        max_position_embeddings=64,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    return BertTagger(DistilBertForSequenceClassification(model_config), tokenizer, device="cpu")


@pytest.fixture
def tagger() -> BertTagger:
    return make_tagger()


def test_labels_follow_config_order(tagger):
    assert tagger.labels == LABELS
    assert tagger.max_length == 16


def test_predict_shape_order_and_probabilities(tagger):
    preds = tagger.predict(TITLES, top_n=2)
    assert len(preds) == len(TITLES)
    for row in preds:
        assert len(row) == 2
        assert all(tag in LABELS for tag, _ in row)
        probas = [p for _, p in row]
        assert probas == sorted(probas, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probas)


def test_full_distribution_sums_to_one(tagger):
    probas = tagger.predict_proba(TITLES)
    assert probas.shape == (len(TITLES), len(LABELS))
    np.testing.assert_allclose(probas.sum(axis=1), 1.0, rtol=1e-5)
    full = tagger.predict(TITLES, top_n=len(LABELS))
    assert sum(p for _, p in full[0]) == pytest.approx(1.0, rel=1e-5)


def test_batched_inference_matches_single(tagger):
    batched = tagger.predict_proba(TITLES, batch_size=3)
    single = np.concatenate([tagger.predict_proba([t]) for t in TITLES])
    np.testing.assert_allclose(batched, single, atol=1e-5)


def test_long_titles_are_truncated(tagger):
    assert len(tagger.predict(["python " * 500])[0]) == 3


def test_empty_input_and_invalid_top_n(tagger):
    assert tagger.predict([]) == []
    with pytest.raises(ValueError):
        tagger.predict(TITLES, top_n=0)


def test_fit_learns_toy_data_and_reports_history(tagger):
    history = tagger.fit(
        TITLES * 4, TAGS * 4, TITLES, TAGS, epochs=30, batch_size=4, lr=5e-3, patience=30
    )
    assert {"epoch", "train_loss", "val_loss", "val_accuracy"} <= history[0].keys()
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert [row[0][0] for row in tagger.predict(TITLES)] == TAGS


def test_fit_is_reproducible():
    a, b = make_tagger(), make_tagger()
    hist_a = a.fit(TITLES, TAGS, epochs=2, batch_size=2)
    hist_b = b.fit(TITLES, TAGS, epochs=2, batch_size=2)
    assert [h["train_loss"] for h in hist_a] == [h["train_loss"] for h in hist_b]


def test_fit_rejects_unknown_tags_and_length_mismatch(tagger):
    with pytest.raises(ValueError, match="Unknown tags"):
        tagger.fit(["some title"], ["cobol"], epochs=1)
    with pytest.raises(ValueError):
        tagger.fit(TITLES, TAGS[:-1], epochs=1)


def test_save_load_round_trip(tagger, tmp_path):
    saved = tagger.save(tmp_path / "model")
    cfg = json.loads((saved / "config.json").read_text())
    assert cfg["id2label"] == {str(i): label for i, label in enumerate(LABELS)}

    reloaded = BertTagger.load(saved, device="cpu")
    assert reloaded.labels == LABELS
    assert reloaded.max_length == tagger.max_length
    np.testing.assert_allclose(
        reloaded.predict_proba(TITLES), tagger.predict_proba(TITLES), atol=1e-6
    )


def test_select_device_returns_a_torch_device():
    assert isinstance(select_device(), torch.device)
