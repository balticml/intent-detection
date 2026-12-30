"""Evaluate a fine-tuned run on MASSIVE test sets: per-locale accuracy / macro-F1 and latency.

    intent-eval --run runs/20261030-235803-mmbert-small
    intent-eval --run runs/... --locales en-US,pl-PL --limit-per-locale 500

Writes `<run>/eval/<split>.json` and `<run>/eval/<split>_errors.json` (every misclassified
utterance), so error analysis never needs the GPU again.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_detection import data, metrics, oos
from intent_detection.common import normalise_text, pick_device, read_json, write_json

LATENCY_TEXT = "wake me up at seven tomorrow"


@torch.no_grad()
def predict(model, tokenizer, texts: list[str], max_length: int, batch_size: int) -> np.ndarray:
    """Argmax predictions, batched; bf16 autocast on CUDA. Keeps input order."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            [normalise_text(t) for t in texts[i : i + batch_size]],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**enc).logits
        out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


@torch.no_grad()
def latency_ms(model, tokenizer, device: str, n: int = 50, text: str = LATENCY_TEXT) -> float:
    """Median single-utterance latency in ms (batch size 1, fp32) on `device`."""
    model = model.to(device).float().eval()
    enc = tokenizer(text, return_tensors="pt").to(device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(5):
        model(**enc)
    times = []
    for _ in range(n):
        sync()
        t = time.perf_counter()
        model(**enc)
        sync()
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 2)


def evaluate_run(
    run_dir: Path,
    locales: str = "all",
    split: str = "test",
    limit_per_locale: int | None = None,
    batch_size: int = 256,
    cache_dir: Path = data.DEFAULT_CACHE,
    measure_latency: bool = True,
    oos_cache_dir: Path = oos.DEFAULT_CACHE,
) -> dict:
    model_dir = run_dir / "model"
    summary = read_json(run_dir / "summary.json")
    max_length = int(summary.get("max_length", 64))
    seed = int(summary.get("seed", 42))

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    device = pick_device()
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    ds = data.load_locales(locales, split, cache_dir, limit_per_locale, seed)
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    t0 = time.time()
    preds = predict(model, tokenizer, ds["utt"], max_length, batch_size)
    wall = time.time() - t0

    by_locale = metrics.per_locale(ds["locale"], ds["intent"], preds, len(names))
    result = {
        "run": run_dir.name,
        "model": summary.get("model"),
        "split": split,
        "limit_per_locale": limit_per_locale,
        "device": device,
        "overall": metrics.summarize(by_locale),
        "by_locale": by_locale,
        "throughput_utt_per_s": round(len(ds) / wall, 1) if wall else None,
    }
    if oos.OOS_LABEL in names:
        # share of non-commands caught, and share of MASSIVE commands wrongly rejected
        oos_id = names.index(oos.OOS_LABEL)
        oos_ds = oos.load_oos(locales, split, oos_cache_dir, limit_per_locale, seed)
        oos_preds = predict(model, tokenizer, oos_ds["utt"], max_length, batch_size)
        by_oos = metrics.per_locale(oos_ds["locale"], [oos_id] * len(oos_ds), oos_preds, len(names))
        result["out_of_scope"] = {
            "n": len(oos_ds),
            "recall": round(float((oos_preds == oos_id).mean()), 4),
            "mean_locale_recall": metrics.summarize(by_oos)["mean_locale_accuracy"],
            "false_reject_rate": round(float((preds == oos_id).mean()), 4),
            "by_locale_recall": {k: v["accuracy"] for k, v in by_oos.items()},
        }
    if measure_latency:
        result["latency_ms"] = {"cpu_bs1_fp32": latency_ms(model, tokenizer, "cpu")}
        if device == "cuda":
            result["latency_ms"]["cuda_bs1_fp32"] = latency_ms(model, tokenizer, "cuda")

    out_dir = run_dir / "eval"
    write_json(out_dir / f"{split}.json", result)
    columns = zip(ds["id"], ds["locale"], ds["utt"], ds["intent"], preds, strict=True)
    errors = [
        {"id": i, "locale": loc, "utt": utt, "label": names[gold], "pred": names[int(pred)]}
        for i, loc, utt, gold, pred in columns
        if gold != pred
    ]
    write_json(out_dir / f"{split}_errors.json", errors)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", required=True, type=Path, help="run directory with model/ inside")
    p.add_argument("--locales", default="all")
    p.add_argument("--split", default="test", choices=data.SPLITS)
    p.add_argument("--limit-per-locale", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    p.add_argument("--no-latency", action="store_true")
    p.add_argument("--oos-cache-dir", type=Path, default=oos.DEFAULT_CACHE)
    a = p.parse_args(argv)
    result = evaluate_run(
        a.run,
        a.locales,
        a.split,
        a.limit_per_locale,
        a.batch_size,
        a.cache_dir,
        not a.no_latency,
        a.oos_cache_dir,
    )
    print(metrics.format_table(result))
    if "out_of_scope" in result:
        o = result["out_of_scope"]
        print(
            f"out of scope: recall {o['recall']:.4f} (mean of locales"
            f" {o['mean_locale_recall']:.4f}), false reject rate {o['false_reject_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
