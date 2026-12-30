"""Build the README results tables from finished runs. Nothing is typed by hand.

    intent-report
    intent-report --locales en-US,pl-PL --readme README.md

Reads `runs/*/eval/test.json` (fine-tuned models and LLM baselines share the schema) and
`artifacts/*/export.json` (sizes, parity, ONNX latency), prints Markdown and optionally writes
it between the `RESULTS` markers of a README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from intent_detection.common import read_json

HEADLINE_LOCALES = ("en-US", "pl-PL", "de-DE", "fr-FR", "ja-JP")
BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
NA = "—"


def load_results(runs_dir: Path, split: str = "test") -> list[dict]:
    return [read_json(f) for f in sorted(Path(runs_dir).glob(f"*/eval/{split}.json"))]


def load_exports(artifacts_dir: Path) -> list[dict]:
    exports = []
    for f in sorted(Path(artifacts_dir).glob("*/export.json")):
        exports.append({"name": f.parent.name, **read_json(f)})
    return exports


def pct(x: float | None) -> str:
    return NA if x is None else f"{100 * x:.1f}"


def markdown_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def describe_latency(latency: dict) -> str:
    if not latency:
        return NA
    if "median" in latency:  # LLM baseline: wall time per utterance under concurrency
        how = f"{latency.get('parallel', 1)} parallel"
        if latency.get("batch_size", 1) > 1:
            how = f"{latency['batch_size']} per request, " + how
        return f"{latency['median']:.0f} ms median ({how})"
    return ", ".join(f"{v:.1f} ms {k.split('_')[0]}" for k, v in latency.items())


def describe_oos(o: dict | None) -> str:
    return NA if not o else f"{pct(o['mean_locale_recall'])} ({pct(o['false_reject_rate'])})"


def results_table(results: list[dict], locales: tuple[str, ...] = HEADLINE_LOCALES) -> str:
    """One row per run: headline locales, mean over all locales, macro-F1, n, latency, cost."""
    head = ["run", "model", *locales, "all (mean of locales)", "macro-F1", "n test", "latency"]
    head += ["API cost / 1M", "not-a-command recall (false reject)"]
    rows = []
    for r in results:
        by, overall = r.get("by_locale", {}), r.get("overall", {})
        rows.append(
            [
                r.get("run", "?"),
                str(r.get("model", "?")),
                *[pct(by[loc]["accuracy"]) if loc in by else NA for loc in locales],
                pct(overall.get("mean_locale_accuracy")) if overall.get("n_locales") else NA,
                pct(overall.get("macro_f1")),
                str(overall.get("n", NA)),
                describe_latency(r.get("latency_ms", {})),
                f"${r['cost_usd_per_1m_requests']:,.0f}" if "cost_usd_per_1m_requests" in r else NA,
                describe_oos(r.get("out_of_scope")),
            ]
        )
    return markdown_table(head, rows)


def export_table(exports: list[dict]) -> str:
    head = ["artifact", "params", "vocab", "fp32", "int8", "int8 vs fp32 agreement", "ORT CPU int8"]
    rows = []
    for e in exports:
        sizes = e.get("size_mb", {})
        parity = e.get("parity", {}).get("model_quantized.onnx", {})
        latency = e.get("latency_ms_cpu_bs1", {}).get("model_quantized.onnx")
        vocab = (
            f"{e['vocab_size_pruned']:,} of {e['vocab_size_original']:,}"
            if e.get("pruned")
            else f"{e.get('vocab_size_original', 0):,}"
        )
        rows.append(
            [
                e["name"],
                f"{e.get('params', 0) / 1e6:.1f}M",
                vocab,
                f"{sizes.get('model.onnx', 0):.0f} MB",
                f"{sizes.get('model_quantized.onnx', 0):.0f} MB",
                f"{pct(parity.get('argmax_agreement'))} %" if parity else NA,
                f"{latency:.1f} ms" if latency else NA,
            ]
        )
    return markdown_table(head, rows)


def inject(readme: Path, block: str) -> None:
    """Replace everything between the RESULTS markers in `readme` with `block`; LF line ends."""
    text = readme.read_text(encoding="utf-8")
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    text = text[:start] + "\n" + block.strip() + "\n" + text[end:]
    readme.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--locales", default=",".join(HEADLINE_LOCALES))
    p.add_argument("--readme", type=Path, default=None, help="write the tables into this README")
    a = p.parse_args(argv)
    block = "\n\n".join(
        [
            "**Accuracy on the MASSIVE test split (%)**",
            results_table(load_results(a.runs), tuple(a.locales.split(","))),
            "**Browser artefact**",
            export_table(load_exports(a.artifacts)),
        ]
    )
    print(block)
    if a.readme:
        inject(a.readme, block)


if __name__ == "__main__":
    main()
