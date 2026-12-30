# intent-detection

Multilingual intent classification: an 84M-parameter model that sorts voice-assistant commands
in 52 languages into 60 intents, says "not a command" to everything else and runs in the
browser, benchmarked against a hosted and a local LLM.

**Retired.** This was a demo on [balticml.eu](https://balticml.eu); the support-triage demo
replaced it and the old address redirects there. The repository is kept as a record of the work
and is no longer developed.

- Model: [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (ModernBERT,
  22 layers, hidden 384), fine-tuned for intent classification.
- Data: [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive): 60 intents,
  52 locales, 11.5k training utterances per locale; plus a 61st class, "not a command", from
  FLORES-200 and Tatoeba sentences in the same 52 languages.
- Baselines: Gemini 3.5 Flash-Lite (free-tier API) and Qwen2.5-7B-Instruct (Q4_K_M, local
  Ollama), both zero-shot. Nothing paid.
- Runtime: ONNX, weight-only int8, transformers.js; WebGPU with a WASM fallback. Text never
  leaves the page.

## The problem

Turning "Skasuj alarm na jutro rano" into `alarm_remove` is the first step of every assistant,
support inbox or chatbot router. Calling a large LLM for each utterance is slow, costs money per
request and sends user text to a third party. A small model fine-tuned on the task is faster,
cheaper, private, and on in-domain data more accurate. This repo is the whole path: data,
fine-tune, evaluate, compare, export, ship to a web page.

## Results

<!-- RESULTS:BEGIN -->
**Accuracy on the MASSIVE test split (%)**

| run | model | en-US | pl-PL | de-DE | fr-FR | ja-JP | all (mean of locales) | macro-F1 | n test | latency | API cost / 1M | not-a-command recall (false reject) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261030-235803-mmbert-small | jhu-clsp/mmBERT-small | 88.5 | 87.1 | 86.4 | 88.1 | 87.9 | 85.5 | 81.3 | 154648 | 14.1 ms cpu, 13.7 ms cuda | — | — |
| 20261031-002940-baseline-qwen2.5-7b | qwen2.5:7b-instruct-q4_K_M | 63.0 | 60.5 | 62.0 | 62.0 | 63.0 | 50.5 | 38.2 | 10400 | 148 ms median (4 parallel) | — | — |
| 20261031-094751-mmbert-small-reg | jhu-clsp/mmBERT-small | 88.8 | 87.3 | 86.9 | 88.1 | 88.3 | 85.6 | 81.0 | 154648 | 14.9 ms cpu, 13.8 ms cuda | — | — |
| 20261031-102802-mmbert-base | jhu-clsp/mmBERT-base | 89.6 | 88.3 | 87.8 | 88.8 | 88.9 | 86.6 | 82.3 | 154648 | 22.4 ms cpu, 14.0 ms cuda | — | — |
| 20261031-131753-baseline-gemini-3.5-flash-lite | gemini-3.5-flash-lite | 84.5 | 85.0 | 83.5 | 81.5 | 82.0 | 81.5 | 63.4 | 10400 | 36 ms median (25 per request, 2 parallel) | $26 | — |
| 20261031-171039-mmbert-small-oos | jhu-clsp/mmBERT-small | 88.4 | 86.2 | 86.3 | 87.3 | 87.2 | 85.1 | 79.8 | 154648 | 14.0 ms cpu, 13.7 ms cuda | — | 94.8 (1.5) |

**Browser artefact**

| artifact | params | vocab | fp32 | int8 | int8 vs fp32 agreement | ORT CPU int8 |
|---|---|---|---|---|---|---|
| mmbert-base-massive-intent | 175.3M | 83,712 of 256,000 | 704 MB | 179 MB | 99.8 % | 8.2 ms |
| mmbert-small-massive-intent | 84.1M | 108,659 of 256,000 | 339 MB | 88 MB | 99.8 % | 4.2 ms |
<!-- RESULTS:END -->

Accuracy is per locale on the MASSIVE test split (2,974 utterances each); "all" is the
unweighted mean over 52 locales. The LLMs are scored on 200 utterances per locale. The sample is
drawn with one seed and MASSIVE is a parallel corpus, so it is the same 200 utterances in every
locale, and the LLM rows are not like for like with the full-split rows. Macro-F1 is computed
per locale over all classes and averaged; a class with no test example in a locale counts as
zero. That lowers the LLM rows (47 of the 60 intents occur in their sample) and the 61-class row
(no MASSIVE utterance is `out_of_scope`), so macro-F1 compares only the three full-split
60-class rows.

Qwen sees one utterance per request (4 concurrent streams on the same RTX 5070 Ti); Gemini runs
on the free tier, whose daily request quota forces numbered batches (25 utterances per request),
so its latency is the per-utterance share of a request and includes quota waits. "API cost /
1M" is measured tokens per utterance times the public list price on the run date.
"Not-a-command recall" is the share of held-out FLORES and Tatoeba sentences the model rejects;
"false reject" the share of MASSIVE test commands it rejects. "int8 vs fp32 agreement" is the
share of utterances where the browser model picks the same intent as PyTorch fp32.

- The shipped model (`mmbert-small-oos`) scores 85.1 over 52 locales, against 81.5 for zero-shot
  Gemini 3.5 Flash-Lite and 50.5 for the local 7B Qwen on their sample. It rejects 95% of
  sentences that are not commands at the price of 1.5% of real commands; the 60-class-only
  recipe scores 85.6. Flash-Lite ranges from 70.0 on km-KH to 87.0 on nl-NL. For scale: the
  MASSIVE paper's XLM-R Base (270M) reaches 85.1, mT5 Encoder (258M) 86.1; mmBERT-base with the
  same recipe 86.6 at twice the model file.
- One million requests through Gemini 3.5 Flash-Lite cost $26 at list price with 25 utterances
  packed per request (the single-utterance prompt is ~10x the tokens). The small model needs
  ~2.5 GPU-minutes (6,800 utterances/s batched) or ~70 CPU-minutes (4.2 ms each on four
  threads), or nothing at all in the visitor's browser.
- The int8 browser model agrees with fp32 on 399 of the 400 parity utterances (en, pl, de, ja).

## Reproduce

### Locally (any CUDA 12.8 card; RTX 5070 Ti used here)

```bash
uv sync                                                  # torch from the CUDA 12.8 index
uv run intent-data --locales all                         # ~65 MB of parquet into data/massive/
uv run intent-oos                                        # FLORES-200 + Tatoeba -> data/oos/ (245 MB download)
uv run intent-train --config configs/smoke.yaml --set runs_dir=runs/_smoke   # en-US, 1 epoch, ~1 min
uv run intent-train --config configs/mmbert-small-oos.yaml   # the shipped recipe, ~47 min
uv run intent-eval --run runs/<timestamp>-mmbert-small-oos
ollama pull qwen2.5:7b-instruct-q4_K_M
uv run intent-baseline --config configs/baseline-qwen.yaml
GEMINI_API_KEY=... uv run intent-baseline --config configs/baseline-gemini-flash-lite.yaml   # free tier, one day
uv run intent-export --run runs/<timestamp>-mmbert-small-oos \
    --out artifacts/mmbert-small-massive-intent --prune-vocab
uv run intent-report --readme README.md
```

Each run writes `runs/<timestamp>-<name>/` with its config, log history, `summary.json` and
model. `intent-report` reads `runs/*/eval/test.json`, so the smoke run goes to `runs/_smoke/`
and stays out of the table. `data/`, `runs/` and `artifacts/` are not committed. CPU-only
machine: `uv sync --no-install-package torch`, then
`uv pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Widget against a local export

```bash
python -m http.server 8000     # repo root; open /web/?local=mmbert-small-massive-intent
```

`web/intent-widget.js` is a dependency-free ES module; transformers.js (4.3.1) is imported at
runtime from a pinned CDN URL. While the demo was live, the website vendored the file at a
release tag.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest                    # tiny random models, CPU, no network
node --test "web/*.test.js"
```

## Design

- **MASSIVE 1.1 from the Hub's parquet branch.** The original dataset repo is a loading script
  that current `datasets` no longer runs.
- **mmBERT-small.** It covers every MASSIVE language and fits a browser. mmBERT-base scores a
  point higher (86.6 against 85.6 with the same 60-class recipe) at twice the model file
  (179 MB against 88 MB).
- **A regularised recipe.** The plain one overfits: training loss 0.05 while validation loss
  rises from 0.68 to 1.02 over three epochs. Dropout 0.1, label smoothing 0.1, weight decay 0.05
  and the best of four epochs give 85.6 against 85.5.
- **A 61st class, `out_of_scope`, instead of a confidence threshold.** The softmax of a 60-class
  model is confident on non-commands too. Training adds FLORES-200 and Tatoeba sentences in the
  same languages (76,223 rows next to MASSIVE's 598,728) and costs half a point of MASSIVE
  accuracy.
- **The class is softened: 1,500 rows per locale, loss weight 0.3.** With every row at weight 1
  the model rejected 2.9% of MASSIVE test commands (recall 97.5, MASSIVE 84.4). Softened, it
  rejects 1.5% and recall falls to 94.8; rejecting a real command is the worse error in a demo.
- **Every input is lower-cased and stripped of punctuation**, in training, evaluation, export
  and the widget (`common.normalise_text`, `normaliseText`). MASSIVE is lower-case without
  punctuation and the non-command text is not, so a model trained on raw text separates the two
  by casing instead of content.
- **Noise on 30% of training utterances: one typo or one word swapped for a random training
  word**, so that a single rare word does not push a command into the new class. No change in
  accuracy was measured (85.0 without the word swap, 85.1 with it).
- **Zero-shot LLM baselines with bare labels: no glosses, no examples.** They measure what
  pointing an LLM at the label set gives with no task work. An answer that is not a label counts
  as wrong (76 of Qwen's 10,400).
- **Export with `torch.onnx.export`, not Optimum.** One dependency less to keep in step with
  transformers, at the price of the legacy exporter and eager attention.
- **Weight-only int8 with standard ONNX ops** (`quantize.py`); activations stay fp32. ONNX
  Runtime's dynamic int8, which also quantises activations, was measured and rejected.
- **Vocabulary pruned from the train and validation text only**, so the test split never
  influences it. 256,000 rows become 108,659 (141M → 84M parameters) and the ids are remapped
  inside the graph, so the tokenizer is unchanged.
- **The widget loads a tagged revision of the model, never `main`.** transformers.js caches
  model files in the browser by URL, so an untagged update would not reach returning visitors.

## How it works

1. `data.py`, `oos.py`: MASSIVE from the Hub's parquet branch and the non-command sentences,
   cached per locale.
2. `train.py`: Hugging Face `Trainer` from a YAML config, fixed seed, bf16, all 52 locales mixed.
3. `evaluate.py`: accuracy and macro-F1 per locale, latency, every error saved.
4. `baseline_llm.py`: the LLM sees the 60 labels and one utterance, or a numbered batch of them;
   answers are matched to a label (exact, substring, fuzzy). Ollama and Gemini backends,
   resumable.
5. `export_onnx.py`, `quantize.py`: ONNX export, vocabulary pruning, int8, parity against
   PyTorch.
6. `report.py`: the tables above, from `runs/` and `artifacts/`.
7. `web/`: transformers.js text-classification pipeline, top-3 intents, on-device latency,
   download progress, WebGPU → WASM fallback.

## Limitations

- MASSIVE is short, clean, assistant-style text in 18 scenarios. Other domains and noisy chat
  will score lower.
- Pruned vocabulary: tokens unseen in the training text map to UNK.
- No timer intent: MASSIVE has none, so "set a timer for 5 minutes" lands on the nearest
  command (usually `cooking_recipe` or `alarm_set`).
- The LLM baselines are zero-shot by design. Few-shot prompts with label glosses would score
  higher at more tokens per request.
- `tokenizer.json` is 34 MB on top of the 88 MB model.
- "Not a command" is learnt from Wikipedia, news and Tatoeba sentences. Text that is close to
  a command but is not one (a customer email about a kettle) tends to land on `general_quirky`,
  MASSIVE's own catch-all, rather than on the new class. The widget's examples are sentences the
  model handles, not a random sample.
- `intent-oos` downloads Tatoeba's current export, which changes weekly, so a rebuild samples
  other sentences than the shipped run did.
- One seed, one run per configuration; differences under a point are noise.

## Licence

Apache-2.0. mmBERT: Apache-2.0. MASSIVE: CC BY 4.0. Qwen2.5: Apache-2.0. The out-of-scope
class is trained on FLORES-200 (CC BY-SA 4.0) and Tatoeba sentences (CC BY 2.0 FR by default).
