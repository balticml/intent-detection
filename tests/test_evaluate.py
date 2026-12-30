from pathlib import Path

from intent_detection import metrics
from intent_detection.common import TrainConfig, read_json
from intent_detection.evaluate import evaluate_run
from intent_detection.train import run


def test_metrics_basic():
    assert metrics.accuracy([0, 1, 2], [0, 1, 1]) == 2 / 3
    assert metrics.accuracy([], []) == 0.0
    assert metrics.macro_f1([0, 1], [0, 1], 2) == 1.0
    # an unparsable prediction (-1) is simply wrong, never a crash
    assert 0.0 <= metrics.macro_f1([0, 1], [0, -1], 2) < 1.0


def test_per_locale_and_summary():
    locs = ["en-US", "en-US", "pl-PL", "pl-PL"]
    by = metrics.per_locale(locs, [0, 1, 0, 1], [0, 1, 0, 0], 2)
    assert by["en-US"]["accuracy"] == 1.0
    assert by["pl-PL"]["accuracy"] == 0.5
    s = metrics.summarize(by)
    assert s["n"] == 4
    assert s["n_locales"] == 2
    assert s["accuracy"] == 0.75
    assert s["mean_locale_accuracy"] == 0.75
    assert metrics.summarize({})["n"] == 0


def test_evaluate_tiny_run(tmp_path: Path, cache_dir: Path, tiny_model_dir: Path):
    cfg = TrainConfig(
        name="tiny",
        model=str(tiny_model_dir),
        train_locales="en-US",
        eval_locales="en-US",
        max_length=16,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        bf16=False,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    run_dir = run(cfg)
    result = evaluate_run(run_dir, "en-US,pl-PL", "test", cache_dir=cache_dir, batch_size=3)
    assert set(result["by_locale"]) == {"en-US", "pl-PL"}
    assert result["overall"]["n"] == 8
    assert "cpu_bs1_fp32" in result["latency_ms"]
    saved = read_json(run_dir / "eval" / "test.json")
    assert saved["overall"] == result["overall"]
    errors = read_json(run_dir / "eval" / "test_errors.json")
    assert all({"locale", "utt", "label", "pred"} <= set(e) for e in errors)
