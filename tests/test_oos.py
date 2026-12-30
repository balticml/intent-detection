import random
from pathlib import Path

from intent_detection import data, oos
from intent_detection.common import TrainConfig
from intent_detection.evaluate import evaluate_run
from intent_detection.train import augment, run


def test_clean_and_split():
    assert oos.clean(["  a  b ", "a b", "x", "", "y" * 201]) == ["a b"]
    train, val, test = oos.split3([str(i) for i in range(20)], seed=1)
    assert len(train) == 16 and len(val) == 2 and len(test) == 2
    assert set(train) | set(val) | set(test) == {str(i) for i in range(20)}


def test_sources_cover_every_locale():
    assert set(oos.SOURCES) == set(data.LOCALES)


def test_add_oos_extends_labels(cache_dir: Path, oos_cache_dir: Path):
    massive = data.load_locales("en-US,pl-PL", "train", cache_dir)
    extra = oos.load_oos("en-US,pl-PL", "train", oos_cache_dir)
    ds = oos.add_oos(massive, extra)
    names = data.intent_names(ds)
    assert names[-1] == oos.OOS_LABEL
    assert len(ds) == len(massive) + len(extra) == 14
    assert ds["intent"].count(len(names) - 1) == 6
    assert set(ds.column_names) == {"id", "locale", "utt", "intent"}


def test_augment_one_typo_or_one_word():
    rng = random.Random(0)
    outs = {augment("wake me up at seven", rng, []) for _ in range(50)}
    assert "wake me up at seven" not in outs
    assert {len(o) for o in outs} == {18, 19}
    assert augment("hi", rng, []) == "hi"
    swapped = {augment("wake me up at seven", random.Random(i), ["zzz"]) for i in range(50)}
    assert any("zzz" in o and len(o.split()) == 5 for o in swapped)


def test_train_and_eval_with_oos(
    tmp_path: Path, cache_dir: Path, oos_cache_dir: Path, tiny_model_dir: Path
):
    cfg = TrainConfig(
        name="tiny-oos",
        model=str(tiny_model_dir),
        train_locales="en-US,pl-PL",
        eval_locales="en-US",
        max_length=16,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        bf16=False,
        oos=True,
        oos_cache_dir=str(oos_cache_dir),
        oos_limit_per_locale=2,
        oos_weight=0.3,
        augment=0.5,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    run_dir = run(cfg)
    result = evaluate_run(
        run_dir,
        "en-US,pl-PL",
        "test",
        cache_dir=cache_dir,
        oos_cache_dir=oos_cache_dir,
        measure_latency=False,
    )
    assert result["overall"]["n"] == 8
    o = result["out_of_scope"]
    assert o["n"] == 6
    assert 0.0 <= o["recall"] <= 1.0 and 0.0 <= o["false_reject_rate"] <= 1.0
    assert set(o["by_locale_recall"]) == {"en-US", "pl-PL"}
