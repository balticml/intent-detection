"""Shared helpers: config loading, seeding, run directories, tokenisation, device."""

from __future__ import annotations

import json
import os
import random
import sys
import time
import unicodedata
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# MASSIVE is not ASCII and Windows consoles default to a legacy code page.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

T = TypeVar("T")


def load_config(cls: type[T], path: str | Path, overrides: list[str] | None = None) -> T:
    """Build a config dataclass from a YAML file plus `key=value` overrides (YAML-typed)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        raw[key.strip()] = yaml.safe_load(value)
    unknown = sorted(set(raw) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown config key(s): {unknown}")
    return cls(**raw)


@dataclass
class TrainConfig:
    """Everything a training run needs. Lives in `configs/*.yaml`; nothing is hard-coded."""

    name: str = "mmbert-small"
    model: str = "jhu-clsp/mmBERT-small"
    train_locales: str = "all"
    eval_locales: str = "all"
    limit_per_locale: int | None = None
    max_length: int = 64
    epochs: float = 3.0
    learning_rate: float = 5e-5
    batch_size: int = 64
    eval_batch_size: int = 256
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    lr_scheduler: str = "linear"
    label_smoothing: float = 0.0
    dropout: float = 0.0  # ModernBERT ships with every dropout at 0; applied to all four
    select_best: bool = False  # keep the epoch with the best validation accuracy
    oos: bool = False  # add the out_of_scope class from data/oos (see oos.py)
    oos_cache_dir: str = "data/oos"
    oos_limit_per_locale: int | None = None  # seeded subsample of the out-of-scope rows
    oos_weight: float = 1.0  # loss weight of the out_of_scope class (<1: reject less eagerly)
    augment: float = 0.0  # share of training utterances given one typo or one swapped word
    bf16: bool = True
    seed: int = 42
    logging_steps: int = 50
    cache_dir: str = "data/massive"
    runs_dir: str = "runs"

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
        return load_config(cls, path, overrides)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def new_run_dir(root: str | Path, name: str) -> Path:
    """`<root>/<YYYYmmdd-HHMMSS>-<name>/`, created; refuses to reuse an existing directory."""
    run = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalise_text(text: str) -> str:
    """Lower-case, no punctuation, single spaces: what MASSIVE looks like.

    Applied to every input, in training and in the widget, so that casing and punctuation
    can never become the feature that separates commands from everything else.
    """
    chars = (c for c in text.lower() if c == "'" or not unicodedata.category(c).startswith("P"))
    return " ".join("".join(chars).split())


def tokenize_dataset(ds, tokenizer, max_length: int):
    """Normalise and tokenise `utt`, rename `intent` -> `labels`, drop the other columns."""

    def encode(batch):
        texts = [normalise_text(u) for u in batch["utt"]]
        return tokenizer(texts, truncation=True, max_length=max_length)

    keep = {"input_ids", "attention_mask", "labels"}
    out = ds.map(encode, batched=True).rename_column("intent", "labels")
    return out.remove_columns([c for c in out.column_names if c not in keep])


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def count_params(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embeddings = model.get_input_embeddings().weight.numel()
    return {"total": total, "embeddings": embeddings, "non_embedding": total - embeddings}
