from pathlib import Path

from intent_detection.common import write_json
from intent_detection.report import (
    BEGIN,
    END,
    export_table,
    inject,
    load_exports,
    load_results,
    results_table,
)


def test_results_and_export_tables(tmp_path: Path):
    runs = tmp_path / "runs"
    write_json(
        runs / "a-small" / "eval" / "test.json",
        {
            "run": "a-small",
            "model": "jhu-clsp/mmBERT-small",
            "overall": {"n": 10, "n_locales": 2, "macro_f1": 0.8, "mean_locale_accuracy": 0.85},
            "by_locale": {"en-US": {"accuracy": 0.9}, "pl-PL": {"accuracy": 0.8}},
            "latency_ms": {"cpu_bs1_fp32": 12.3, "cuda_bs1_fp32": 4.0},
        },
    )
    write_json(
        runs / "b-llm" / "eval" / "test.json",
        {
            "run": "b-llm",
            "model": "qwen2.5:7b",
            "overall": {"n": 10, "n_locales": 2, "macro_f1": 0.5, "mean_locale_accuracy": 0.6},
            "by_locale": {"en-US": {"accuracy": 0.7}},
            "latency_ms": {"median": 300.0, "parallel": 4, "batch_size": 20},
            "cost_usd_per_1m_requests": 1234.6,
        },
    )
    write_json(
        runs / "c-oos" / "eval" / "test.json",
        {
            "run": "c-oos",
            "model": "jhu-clsp/mmBERT-small",
            "overall": {"n": 10, "n_locales": 2, "macro_f1": 0.8, "mean_locale_accuracy": 0.85},
            "by_locale": {"en-US": {"accuracy": 0.9}, "pl-PL": {"accuracy": 0.8}},
            "latency_ms": {"cpu_bs1_fp32": 12.3},
            "out_of_scope": {"mean_locale_recall": 0.948, "false_reject_rate": 0.0145},
        },
    )
    arts = tmp_path / "artifacts"
    write_json(
        arts / "m" / "export.json",
        {
            "pruned": True,
            "vocab_size_original": 256000,
            "vocab_size_pruned": 83710,
            "params": 74_505_276,
            "size_mb": {"model.onnx": 300.6, "model_quantized.onnx": 77.9},
            "parity": {"model_quantized.onnx": {"argmax_agreement": 0.973}},
            "latency_ms_cpu_bs1": {"model_quantized.onnx": 5.37},
        },
    )
    res = load_results(runs)
    assert [r["run"] for r in res] == ["a-small", "b-llm", "c-oos"]
    table = results_table(res, ["en-US", "pl-PL"])
    assert "| a-small | jhu-clsp/mmBERT-small | 90.0 | 80.0 | 85.0 | 80.0 | 10 |" in table
    assert "| 10 | 300 ms median (20 per request, 4 parallel) | $1,235 | — |" in table
    assert "| b-llm | qwen2.5:7b | 70.0 | — | 60.0 | 50.0 | 10 |" in table
    assert "| 10 | 12.3 ms cpu, 4.0 ms cuda | — | — |" in table
    assert table.endswith("| 10 | 12.3 ms cpu | — | 94.8 (1.5) |")
    et = export_table(load_exports(arts))
    assert "| m | 74.5M | 83,710 of 256,000 | 301 MB | 78 MB | 97.3 % | 5.4 ms |" in et


def test_inject_replaces_only_the_marked_block(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# t\n\n{BEGIN}\nold\n{END}\n\ntail\n", encoding="utf-8")
    inject(readme, "| a |\n|---|")
    text = readme.read_text(encoding="utf-8")
    assert text == f"# t\n\n{BEGIN}\n| a |\n|---|\n{END}\n\ntail\n"
    inject(readme, "new")
    assert "| a |" not in readme.read_text(encoding="utf-8")
