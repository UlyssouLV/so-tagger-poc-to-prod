"""Deep-learning model: DistilBERT fine-tuned for primary-tag classification of post titles.

Same public interface as :class:`so_tagger.ml_model.TfidfTagger` (``fit``, ``predict``,
``labels``, ``save``, ``load``) so that the CLI, the API and the evaluation code treat both
models alike. The saved directory is self-contained: weights, tokenizer, the label mapping
(``id2label`` / ``label2id`` in ``config.json``) and the maximum sequence length
(``model_max_length`` in the tokenizer config).
"""
from __future__ import annotations

import copy
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from so_tagger import config

logger = logging.getLogger(__name__)

# Titles are short (median 13, max 43 word-pieces on the training set): 48 loses nothing.
DEFAULT_MAX_LENGTH = 48
DEFAULT_EPOCHS = 8
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 5e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.1
DEFAULT_PATIENCE = 3


def set_seed(seed: int = config.RANDOM_STATE) -> None:
    """Seed every random generator involved in training (python, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the CUDA and MPS generators


def select_device() -> torch.device:
    """Pick the fastest available accelerator: Apple MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BertTagger:
    """Predicts the primary Stack Overflow tag of a post from its title with a fine-tuned BERT."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: torch.device | str | None = None,
    ) -> None:
        if not model.config.id2label:
            raise ValueError("The model config must define id2label")
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else select_device()
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------ construction / IO
    @classmethod
    def from_base(
        cls,
        labels: list[str],
        base_model: str = config.DL_BASE_MODEL,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: torch.device | str | None = None,
    ) -> BertTagger:
        """Start from a pre-trained checkpoint with a fresh classification head over ``labels``."""
        labels = sorted(set(labels))
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        tokenizer.model_max_length = max_length
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: i for i, label in enumerate(labels)},
        )
        return cls(model, tokenizer, device=device)

    def save(self, path: Path | str = config.DL_MODEL_DIR) -> Path:
        """Write weights, config (with the label mapping) and tokenizer to directory ``path``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        return path

    @classmethod
    def load(
        cls, path: Path | str = config.DL_MODEL_DIR, device: torch.device | str | None = None
    ) -> BertTagger:
        """Reload a tagger written by :meth:`save` (no network access needed)."""
        path = Path(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        return cls(model, tokenizer, device=device)

    # ------------------------------------------------------------------ properties
    @property
    def labels(self) -> list[str]:
        """Tags the model can predict, in class-index order."""
        id2label = self.model.config.id2label
        return [id2label[i] for i in range(len(id2label))]

    @property
    def max_length(self) -> int:
        return int(self.tokenizer.model_max_length)

    # ------------------------------------------------------------------ training
    def fit(
        self,
        titles: list[str],
        tags: list[str],
        val_titles: list[str] | None = None,
        val_tags: list[str] | None = None,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        lr: float = DEFAULT_LR,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        warmup_ratio: float = DEFAULT_WARMUP_RATIO,
        patience: int = DEFAULT_PATIENCE,
        seed: int = config.RANDOM_STATE,
    ) -> list[dict]:
        """Fine-tune the whole network with AdamW and a linear warm-up/decay schedule.

        If a validation set is given, the weights of the epoch with the best validation
        accuracy are kept, and training stops after ``patience`` epochs without improvement.
        Returns the per-epoch history (train loss, and validation loss/accuracy if any).
        """
        if len(titles) != len(tags):
            raise ValueError("titles and tags must have the same length")
        has_val = val_titles is not None and val_tags is not None
        set_seed(seed)

        train_loader = self._loader(
            titles, self._encode_labels(tags), batch_size, shuffle=True, seed=seed
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = epochs * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(warmup_ratio * total_steps), total_steps
        )

        history: list[dict] = []
        best_acc, best_state, stale = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            self.model.train()
            running_loss = 0.0
            for batch in train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                running_loss += loss.item()
            record = {"epoch": epoch, "train_loss": running_loss / len(train_loader)}

            if has_val:
                record.update(self._validate(val_titles, val_tags, batch_size))
                if record["val_accuracy"] > best_acc:
                    best_acc, stale = record["val_accuracy"], 0
                    best_state = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                    )
                else:
                    stale += 1
            record["seconds"] = round(time.perf_counter() - start, 1)
            history.append(record)
            logger.info("epoch %s", record)
            if has_val and stale >= patience:
                logger.info("Early stopping: no improvement for %d epochs", patience)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_proba(self, titles: list[str], batch_size: int = 64) -> np.ndarray:
        """Return the (n_titles, n_labels) matrix of softmax probabilities."""
        self.model.eval()
        chunks = []
        for start in range(0, len(titles), batch_size):
            enc = self._tokenize(titles[start : start + batch_size]).to(self.device)
            logits = self.model(**enc).logits
            chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        if not chunks:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        return np.concatenate(chunks)

    def predict(self, titles: list[str], top_n: int = 3) -> list[list[tuple[str, float]]]:
        """Return, for each title, the ``top_n`` (tag, probability) pairs, most likely first."""
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        probas = self.predict_proba(list(titles))
        labels = self.labels
        results = []
        for row in probas:
            best = row.argsort()[::-1][:top_n]
            results.append([(labels[i], float(row[i])) for i in best])
        return results

    # ------------------------------------------------------------------ helpers
    def _tokenize(self, titles: list[str]):
        return self.tokenizer(
            list(titles),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def _encode_labels(self, tags: list[str]) -> list[int]:
        label2id = {label: i for i, label in enumerate(self.labels)}
        unknown = sorted(set(tags) - set(label2id))
        if unknown:
            raise ValueError(f"Unknown tags (not in the model labels): {unknown}")
        return [label2id[tag] for tag in tags]

    def _loader(
        self,
        titles: list[str],
        label_ids: list[int],
        batch_size: int,
        shuffle: bool,
        seed: int = config.RANDOM_STATE,
    ) -> DataLoader:
        """Batches are padded dynamically to their longest title (cheaper than fixed padding)."""

        def collate(items: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
            texts, ids = zip(*items)
            batch = dict(self._tokenize(list(texts)))
            batch["labels"] = torch.tensor(ids, dtype=torch.long)
            return batch

        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            list(zip(titles, label_ids)),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            generator=generator,
        )

    @torch.no_grad()
    def _validate(self, titles: list[str], tags: list[str], batch_size: int) -> dict:
        self.model.eval()
        loader = self._loader(titles, self._encode_labels(tags), batch_size, shuffle=False)
        total_loss, correct = 0.0, 0
        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            out = self.model(**batch)
            total_loss += out.loss.item() * len(batch["labels"])
            correct += (out.logits.argmax(-1) == batch["labels"]).sum().item()
        return {"val_loss": total_loss / len(titles), "val_accuracy": correct / len(titles)}
