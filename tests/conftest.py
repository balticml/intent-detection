"""Shared fixtures: a tiny synthetic MASSIVE-like parquet cache and a tiny random model.

No network, no GPU: every test must run in CI on a CPU runner in seconds.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from datasets import ClassLabel, Dataset, Features, Value

INTENTS = ["alarm_set", "alarm_remove", "weather_query", "play_music"]
SCENARIOS = ["alarm", "weather", "play"]

UTTS = {
    "en-US": [
        ("wake me up at seven", 0, 0),
        ("delete my alarm for tomorrow", 1, 0),
        ("what is the weather like", 2, 1),
        ("play some jazz", 3, 2),
    ],
    "pl-PL": [
        ("obudź mnie o siódmej", 0, 0),
        ("usuń budzik na jutro", 1, 0),
        ("jaka jest pogoda", 2, 1),
        ("zagraj jazz", 3, 2),
    ],
}


def make_dataset(locale: str, split: str) -> Dataset:
    rows = UTTS[locale]
    feats = Features(
        {
            "id": Value("string"),
            "locale": Value("string"),
            "partition": Value("string"),
            "utt": Value("string"),
            "annot_utt": Value("string"),
            "intent": ClassLabel(names=INTENTS),
            "scenario": ClassLabel(names=SCENARIOS),
        }
    )
    return Dataset.from_dict(
        {
            "id": [f"{split}-{i}" for i in range(len(rows))],
            "locale": [locale] * len(rows),
            "partition": [split] * len(rows),
            "utt": [u for u, _, _ in rows],
            "annot_utt": [u for u, _, _ in rows],
            "intent": [i for _, i, _ in rows],
            "scenario": [s for _, _, s in rows],
        },
        features=feats,
    )


def build_cache(root: Path) -> Path:
    for loc in UTTS:
        for split in ("train", "validation", "test"):
            dst = root / loc / f"{split}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            make_dataset(loc, split).to_parquet(str(dst))
    return root


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return build_cache(tmp_path / "massive")


@pytest.fixture(scope="session")
def session_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_cache(tmp_path_factory.mktemp("massive"))


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised 2-layer ModernBERT classifier with a tiny vocab, saved to disk."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        ModernBertConfig,
        ModernBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    out = tmp_path_factory.mktemp("tiny-model")
    vocab = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"] + [
        w for rows in UTTS.values() for u, _, _ in rows for w in u.split()
    ]
    vocab = [*dict.fromkeys(vocab), "unused_a", "unused_b"]  # rows that pruning can drop
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        model_max_length=32,
    )
    cfg = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        global_attn_every_n_layers=1,
        local_attention=8,
        pad_token_id=fast.pad_token_id,
        bos_token_id=fast.cls_token_id,
        eos_token_id=fast.sep_token_id,
        cls_token_id=fast.cls_token_id,
        sep_token_id=fast.sep_token_id,
        num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)),
        label2id={n: i for i, n in enumerate(INTENTS)},
        reference_compile=False,
    )
    model = ModernBertForSequenceClassification(cfg)
    model.save_pretrained(out)
    fast.save_pretrained(out)
    return out


OOS_UTTS = {
    "en-US": ["The river froze in January.", "I think he was tired.", "Prices rose by 3%."],
    "pl-PL": ["Rzeka zamarzła w styczniu.", "Chyba był zmęczony.", "Ceny wzrosły o 3%."],
}


def build_oos_cache(root: Path) -> Path:
    for loc, utts in OOS_UTTS.items():
        for split in ("train", "validation", "test"):
            dst = root / loc / f"{split}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Dataset.from_dict(
                {
                    "id": [f"oos-{loc}-{split}-{i}" for i in range(len(utts))],
                    "locale": [loc] * len(utts),
                    "utt": utts,
                    "source": ["flores"] * len(utts),
                }
            ).to_parquet(str(dst))
    return root


@pytest.fixture
def oos_cache_dir(tmp_path: Path) -> Path:
    return build_oos_cache(tmp_path / "oos")
