"""Export a run to ONNX for transformers.js: fp32, weight-only int8, optional vocabulary pruning.

    intent-export --run runs/<dir> --out artifacts/<name> --prune-vocab

Pruning keeps the embedding rows seen in train+validation (plus special tokens) and remaps ids
inside the graph, so the tokenizer is unchanged. Output layout follows transformers.js:
`<out>/config.json`, tokenizer files, `<out>/onnx/model.onnx`, `<out>/onnx/model_quantized.onnx`,
plus `<out>/export.json` with sizes, parity against PyTorch and ONNX Runtime latency. CPU only.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_detection import data, oos
from intent_detection.common import normalise_text, read_json, write_json
from intent_detection.quantize import quantize_weight_only_int8

OPSET = 17
TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


class ExportWrapper(nn.Module):
    """(input_ids, attention_mask) -> logits. Optionally remaps ids through a pruned vocabulary."""

    def __init__(self, model: nn.Module, vocab_map: torch.Tensor | None = None):
        super().__init__()
        self.model = model
        self.vocab_map: torch.Tensor | None
        self.register_buffer("vocab_map", vocab_map)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.vocab_map is not None:
            input_ids = self.vocab_map[input_ids]
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def used_token_ids(
    tokenizer,
    locales: str,
    cache_dir: Path,
    splits=("train", "validation"),
    oos_cache_dir: Path | None = None,
) -> set[int]:
    """Every token id the tokenizer produces on the given MASSIVE (and out-of-scope) splits."""
    ids: set[int] = set()
    for split in splits:
        utts = list(data.load_locales(locales, split, cache_dir)["utt"])
        if oos_cache_dir is not None:
            utts += list(oos.load_oos(locales, split, oos_cache_dir)["utt"])
        for start in range(0, len(utts), 4096):
            batch = [normalise_text(u) for u in utts[start : start + 4096]]
            for row in tokenizer(batch)["input_ids"]:
                ids.update(row)
    return ids


def build_vocab_map(
    keep: set[int], vocab_size: int, unk_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (old->new map of length vocab_size, kept old ids in new order). Unknown -> UNK."""
    kept = sorted(keep | {unk_id})
    new_of_old = {old: new for new, old in enumerate(kept)}
    vocab_map = torch.full((vocab_size,), new_of_old[unk_id], dtype=torch.long)
    for old, new in new_of_old.items():
        vocab_map[old] = new
    return vocab_map, torch.tensor(kept, dtype=torch.long)


def prune_embeddings(model: nn.Module, kept_old_ids: torch.Tensor) -> None:
    old = model.get_input_embeddings()
    new = nn.Embedding(len(kept_old_ids), old.embedding_dim)
    new.weight.data = old.weight.data[kept_old_ids].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(kept_old_ids)


def load_for_export(model_dir: Path):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, attn_implementation="eager", reference_compile=False, torch_dtype=torch.float32
    ).eval()
    return model, AutoTokenizer.from_pretrained(model_dir)


def export_fp32(wrapper: ExportWrapper, tokenizer, path: Path) -> None:
    sample = tokenizer(["wake me up at seven", "Skasuj alarm"], padding=True, return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
            },
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(path))


def export(
    run_dir: Path,
    out_dir: Path,
    prune_vocab: bool = False,
    cache_dir: Path = data.DEFAULT_CACHE,
    prune_locales: str = "all",
    parity_locales: str = "en-US,pl-PL,de-DE,ja-JP",
    parity_per_locale: int = 100,
    quantize: bool = True,
    oos_cache_dir: Path = oos.DEFAULT_CACHE,
) -> dict:
    model_dir = run_dir / "model"
    model, tokenizer = load_for_export(model_dir)
    summary_path = run_dir / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    max_length = int(summary.get("max_length", 64))
    stats: dict = {"pruned": prune_vocab, "vocab_size_original": int(model.config.vocab_size)}

    vocab_map = None
    if prune_vocab:
        special = {tokenizer.unk_token_id, tokenizer.pad_token_id, *tokenizer.all_special_ids}
        has_oos = oos.OOS_LABEL in model.config.label2id
        keep = used_token_ids(
            tokenizer, prune_locales, cache_dir, oos_cache_dir=oos_cache_dir if has_oos else None
        )
        keep |= special - {None}
        vocab_map, kept = build_vocab_map(keep, model.config.vocab_size, tokenizer.unk_token_id)
        prune_embeddings(model, kept)
        stats["vocab_size_pruned"] = len(kept)
    stats["params"] = sum(p.numel() for p in model.parameters())
    wrapper = ExportWrapper(model, vocab_map).eval()

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, out_dir / name)
    if prune_vocab:
        # The tokenizer still emits ids up to the original size; the graph remaps them.
        cfg = read_json(out_dir / "config.json")
        cfg["vocab_size"] = stats["vocab_size_original"]
        cfg["pruned_vocab_size"] = stats["vocab_size_pruned"]
        write_json(out_dir / "config.json", cfg)

    files = {"model.onnx": onnx_dir / "model.onnx"}
    export_fp32(wrapper, tokenizer, files["model.onnx"])
    if quantize:
        files["model_quantized.onnx"] = onnx_dir / "model_quantized.onnx"
        stats["quantized"] = quantize_weight_only_int8(
            files["model.onnx"], files["model_quantized.onnx"]
        )
    stats["size_mb"] = {k: round(v.stat().st_size / 1e6, 1) for k, v in files.items()}
    stats["parity"] = parity_check(
        wrapper, tokenizer, files, cache_dir, parity_locales, parity_per_locale, max_length
    )
    stats["latency_ms_cpu_bs1"] = {k: ort_latency_ms(v, tokenizer) for k, v in files.items()}
    write_json(out_dir / "export.json", stats)
    return stats


def ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def ort_logits(session: ort.InferenceSession, enc) -> np.ndarray:
    feed = {
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
    }
    return session.run(["logits"], feed)[0]


@torch.no_grad()
def parity_check(
    wrapper, tokenizer, files: dict[str, Path], cache_dir, locales, per_locale, max_length
) -> dict:
    """Torch fp32 vs each ONNX file on test utterances: argmax agreement, max |Δlogit|, accuracy."""
    ds = data.load_locales(locales, "test", cache_dir, per_locale, seed=0)
    enc = tokenizer(
        [normalise_text(u) for u in ds["utt"]],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ref = wrapper(enc["input_ids"], enc["attention_mask"]).numpy()
    labels = np.asarray(ds["intent"])
    out = {"n": len(ds), "torch_accuracy": round(float((ref.argmax(-1) == labels).mean()), 4)}
    for name, path in files.items():
        got = ort_logits(ort_session(path), enc)
        out[name] = {
            "argmax_agreement": round(float((got.argmax(-1) == ref.argmax(-1)).mean()), 4),
            "max_abs_logit_diff": round(float(np.abs(got - ref).max()), 4),
            "accuracy": round(float((got.argmax(-1) == labels).mean()), 4),
        }
    return out


def ort_latency_ms(path: Path, tokenizer, n: int = 50, text: str = "wake me up at seven") -> float:
    session = ort_session(path)
    enc = tokenizer(text, return_tensors="pt")
    for _ in range(5):
        ort_logits(session, enc)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        ort_logits(session, enc)
        times.append((time.perf_counter() - t0) * 1000)
    return round(float(np.median(times)), 2)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prune-vocab", action="store_true")
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    a = p.parse_args(argv)
    stats = export(a.run, a.out, a.prune_vocab, a.cache_dir, quantize=not a.no_quantize)
    print(
        f"params {stats['params'] / 1e6:.1f}M, sizes {stats['size_mb']}, "
        f"parity {stats['parity']}, latency {stats['latency_ms_cpu_bs1']}"
    )


if __name__ == "__main__":
    main()
