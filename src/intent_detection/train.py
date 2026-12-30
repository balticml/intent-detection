"""Fine-tune an mmBERT / ModernBERT encoder for intent classification on MASSIVE.

    intent-train --config configs/mmbert-small.yaml
    intent-train --config configs/smoke.yaml --set epochs=1 --set limit_per_locale=256

Writes `runs/<timestamp>-<name>/` with `config.yaml`, `log_history.json`, `summary.json` and the
final model in `model/`. The run directory is the single source of truth for a result.
"""

from __future__ import annotations

import argparse
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from intent_detection import data, oos
from intent_detection.common import (
    TrainConfig,
    count_params,
    new_run_dir,
    pick_device,
    set_seed,
    tokenize_dataset,
    write_json,
)


def accuracy_metric(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.asarray(logits).argmax(-1)
    return {"accuracy": float((preds == np.asarray(labels)).mean())}


def augment(utt: str, rng: random.Random, pool: list[str]) -> str:
    """One typo (two characters swapped or one dropped), or one word swapped for a random word
    from the whole training text, so that a single strange token never decides the class."""
    words = utt.split()
    if pool and len(words) > 2 and rng.random() < 0.4:
        words[rng.randrange(len(words))] = rng.choice(pool)
        return " ".join(words)
    if len(utt) < 6:
        return utt
    i = rng.randrange(1, len(utt) - 1)
    if rng.random() < 0.5:
        return utt[:i] + utt[i + 1] + utt[i] + utt[i + 2 :]
    return utt[:i] + utt[i + 1 :]


def with_noise(ds, share: float, seed: int):
    rng = random.Random(seed)
    pool = sorted({w for u in ds["utt"] for w in u.lower().split()})
    pool = rng.sample(pool, min(len(pool), 20000))

    def noisy(batch):
        return {"utt": [augment(u, rng, pool) if rng.random() < share else u for u in batch["utt"]]}

    return ds.map(noisy, batched=True)


class WeightedTrainer(Trainer):
    """Cross-entropy with a per-class weight (used to soften the out_of_scope class)."""

    def __init__(self, *args, class_weight: torch.Tensor, label_smoothing: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits.float(),
            labels,
            weight=self.class_weight.to(outputs.logits.device),
            label_smoothing=self.label_smoothing,
        )
        return (loss, outputs) if return_outputs else loss


def build_model(model_name: str, names: list[str], dropout: float = 0.0):
    """Classifier head on top of the encoder; label names stored in the config for export."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(names),
        id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)},
        reference_compile=False,
        ignore_mismatched_sizes=True,  # a checkpoint that already has a head of another size
        classifier_dropout=dropout,
        mlp_dropout=dropout,
        attention_dropout=dropout,
        embedding_dropout=dropout,
    )


def run(cfg: TrainConfig) -> Path:
    set_seed(cfg.seed)
    run_dir = new_run_dir(cfg.runs_dir, cfg.name)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)), encoding="utf-8")
    cache = Path(cfg.cache_dir)

    limit, seed = cfg.limit_per_locale, cfg.seed
    train_ds = data.load_locales(cfg.train_locales, "train", cache, limit, seed)
    val_ds = data.load_locales(cfg.eval_locales, "validation", cache, limit, seed)
    if cfg.oos:
        oos_cache = Path(cfg.oos_cache_dir)
        oos_limit = cfg.oos_limit_per_locale or limit
        oos_train = oos.load_oos(cfg.train_locales, "train", oos_cache, oos_limit, seed)
        oos_val = oos.load_oos(cfg.eval_locales, "validation", oos_cache, limit, seed)
        train_ds, val_ds = oos.add_oos(train_ds, oos_train), oos.add_oos(val_ds, oos_val)
    if cfg.augment:
        train_ds = with_noise(train_ds, cfg.augment, seed)
    names = data.intent_names(train_ds)
    print(f"train={len(train_ds)} validation={len(val_ds)} intents={len(names)} model={cfg.model}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    train_tok = tokenize_dataset(train_ds, tokenizer, cfg.max_length)
    val_tok = tokenize_dataset(val_ds, tokenizer, cfg.max_length)

    model = build_model(cfg.model, names, cfg.dropout)
    params = count_params(model)
    print(f"params: {params['total'] / 1e6:.1f}M, embeddings {params['embeddings'] / 1e6:.1f}M")

    device = pick_device()
    args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler,
        label_smoothing_factor=0.0 if cfg.oos_weight != 1.0 else cfg.label_smoothing,
        bf16=cfg.bf16 and device == "cuda",
        eval_strategy="epoch",
        save_strategy="epoch" if cfg.select_best else "no",
        save_total_limit=1,
        load_best_model_at_end=cfg.select_best,
        metric_for_best_model="accuracy",
        logging_steps=cfg.logging_steps,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=0,
        use_cpu=device == "cpu",
    )
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=accuracy_metric,
    )
    if cfg.oos_weight != 1.0:
        weight = torch.ones(len(names))
        weight[names.index(oos.OOS_LABEL)] = cfg.oos_weight
        trainer = WeightedTrainer(
            **trainer_kwargs, class_weight=weight, label_smoothing=cfg.label_smoothing
        )
    else:
        trainer = Trainer(**trainer_kwargs)
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0
    final = trainer.evaluate()

    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    shutil.rmtree(run_dir / "trainer", ignore_errors=True)

    write_json(run_dir / "log_history.json", trainer.state.log_history)
    summary = {
        "name": cfg.name,
        "model": cfg.model,
        "train_locales": cfg.train_locales,
        "n_train": len(train_ds),
        "n_validation": len(val_ds),
        "n_intents": len(names),
        "epochs": cfg.epochs,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "max_length": cfg.max_length,
        "seed": cfg.seed,
        "dropout": cfg.dropout,
        "label_smoothing": cfg.label_smoothing,
        "select_best": cfg.select_best,
        "oos": cfg.oos,
        "oos_limit_per_locale": cfg.oos_limit_per_locale,
        "oos_weight": cfg.oos_weight,
        "augment": cfg.augment,
        "device": device,
        "params": params,
        "train_seconds": round(train_seconds, 1),
        "validation_accuracy": round(final["eval_accuracy"], 4),
        "validation_loss": round(final["eval_loss"], 4),
    }
    write_json(run_dir / "summary.json", summary)
    print(f"done: validation accuracy {summary['validation_accuracy']:.4f} -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", required=True, help="YAML file, see configs/")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key")
    a = p.parse_args(argv)
    run(TrainConfig.load(a.config, a.set))


if __name__ == "__main__":
    main()
