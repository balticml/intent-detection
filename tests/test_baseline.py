from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from intent_detection import baseline_llm as bl
from intent_detection.common import read_json

NAMES = ["alarm_set", "alarm_remove", "weather_query", "play_music"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("alarm_set", 0),
        ("  Alarm_Set.\n", 0),
        ("`weather_query`", 2),
        ("The intent is: play_music", 3),
        ("alarm remove", 1),
        ("alarm_remov", 1),
        ("I don't know", -1),
        ("", -1),
    ],
)
def test_normalise(answer, expected):
    assert bl.normalise(answer, NAMES) == expected


def test_run_baseline_with_fake_llm_and_resume(tmp_path: Path, cache_dir: Path):
    calls = []

    def fake(system: str, user: str):
        calls.append(user)
        # "right" for alarms, garbage otherwise
        answer = "alarm_set" if "wake" in user or "obud" in user else "no idea"
        return {"text": answer, "prompt_tokens": 100, "output_tokens": 3}

    cfg = bl.BaselineConfig(
        name="fake",
        locales="en-US,pl-PL",
        limit_per_locale=None,
        parallel=2,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    res = bl.run_baseline(cfg, fake)
    assert res["overall"]["n"] == 8
    assert res["by_locale"]["en-US"]["accuracy"] == 0.25
    assert res["unparsable"] == 6
    assert res["tokens"]["prompt_mean"] == 100
    run_dir = Path(cfg.runs_dir) / res["run"]
    assert read_json(run_dir / "eval" / "test.json")["overall"] == res["overall"]
    assert len(calls) == 8

    # resuming the same run dir queries nothing new
    res2 = bl.run_baseline(cfg, fake, run_dir)
    assert len(calls) == 8
    assert res2["overall"] == res["overall"]


def test_batch_prompt_round_trip():
    assert "numbered" in bl.build_system_prompt(NAMES, batch_size=5)
    assert "numbered" not in bl.build_system_prompt(NAMES)
    assert bl.number_utterances(["a", "b"]) == "1. a\n2. b"
    answer = "1. alarm_set\n3) play_music\nnoise\n2. weather_query\n9. ignored"
    assert bl.split_numbered(answer, 3) == ["alarm_set", "weather_query", "play_music"]
    assert bl.split_numbered("", 2) == ["", ""]


def test_run_baseline_batched(tmp_path: Path, cache_dir: Path):
    sizes = []

    def fake(system: str, user: str):
        lines = user.splitlines()
        sizes.append(len(lines))
        return {
            "text": "\n".join(f"{i}. alarm_set" for i in range(1, len(lines) + 1)),
            "prompt_tokens": 50 * len(lines),
            "output_tokens": 2 * len(lines),
        }

    cfg = bl.BaselineConfig(
        name="fake-batched",
        locales="en-US,pl-PL",
        limit_per_locale=None,
        batch_size=3,
        parallel=1,
        price_usd_per_m_input=1.0,
        price_usd_per_m_output=10.0,
        cache_dir=str(cache_dir),
        runs_dir=str(tmp_path / "runs"),
    )
    res = bl.run_baseline(cfg, fake)
    assert sizes == [3, 3, 2]
    assert res["overall"]["n"] == 8
    assert res["unparsable"] == 0
    assert res["tokens"] == {"prompt_mean": 50.0, "output_mean": 2.0}
    assert res["cost_usd_per_1m_requests"] == 70.0
    assert res["latency_ms"]["batch_size"] == 3


def test_gemini_completion_parses_usage_and_retries():
    status = iter([503, 200])
    thought = {"text": "think", "thought": True}
    usage = {"promptTokenCount": 40, "candidatesTokenCount": 5, "thoughtsTokenCount": 7}

    def handler(request: httpx.Request) -> httpx.Response:
        code = next(status)
        if code != 200:
            return httpx.Response(code, json={"error": {"message": "busy"}})
        body = request.read().decode()
        assert "x-goog-api-key" in request.headers
        assert "1. hi" in body
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [thought, {"text": "1. alarm_set"}]}}],
                "usageMetadata": usage,
            },
        )

    cfg = bl.BaselineConfig(backend="gemini", host="https://example.test", batch_size=2)
    complete = bl.gemini_completion(cfg, transport=httpx.MockTransport(handler))
    with patch.object(bl.time, "sleep") as sleep:
        out = complete("sys", "1. hi\n2. yo")
    assert sleep.call_count == 1
    assert out == {"text": "1. alarm_set", "prompt_tokens": 40, "output_tokens": 12}
