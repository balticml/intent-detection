from pathlib import Path

import pytest

from intent_detection.baseline_llm import BaselineConfig
from intent_detection.common import TrainConfig, read_json
from intent_detection.train import run


def test_config_load_and_overrides(tmp_path: Path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("name: x\nepochs: 2\nlearning_rate: 1.0e-4\n", encoding="utf-8")
    cfg = TrainConfig.load(cfg_file, ["epochs=1", "limit_per_locale=8", "bf16=false"])
    assert cfg.name == "x"
    assert cfg.epochs == 1
    assert cfg.limit_per_locale == 8
    assert cfg.bf16 is False
    assert cfg.learning_rate == 1e-4
    with pytest.raises(ValueError, match="unknown config key"):
        TrainConfig.load(cfg_file, ["nope=1"])
    with pytest.raises(ValueError, match="key=value"):
        TrainConfig.load(cfg_file, ["epochs"])


def test_shipped_configs_parse():
    train_cfgs = [f for f in Path("configs").glob("*.yaml") if not f.name.startswith("baseline")]
    base_cfgs = list(Path("configs").glob("baseline*.yaml"))
    assert train_cfgs
    assert base_cfgs
    for f in train_cfgs:
        cfg = TrainConfig.load(f)
        assert cfg.name
        assert cfg.model.startswith("jhu-clsp/")
    for f in base_cfgs:
        assert BaselineConfig.load(f).model


def test_train_tiny_end_to_end(tmp_path: Path, cache_dir: Path, tiny_model_dir: Path):
    cfg = TrainConfig(
        name="tiny",
        model=str(tiny_model_dir),
        train_locales="en-US,pl-PL",
        eval_locales="en-US",
        max_length=16,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        bf16=False,
        dropout=0.1,
        select_best=True,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
        logging_steps=1,
    )
    run_dir = run(cfg)
    assert (run_dir / "model" / "config.json").exists()
    assert (run_dir / "model" / "tokenizer.json").exists()
    summary = read_json(run_dir / "summary.json")
    assert summary["n_train"] == 8
    assert summary["n_intents"] == 4
    assert 0.0 <= summary["validation_accuracy"] <= 1.0
    assert not (run_dir / "trainer").exists()
