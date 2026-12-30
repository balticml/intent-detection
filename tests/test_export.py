from pathlib import Path

import numpy as np
import pytest
import torch

from intent_detection import export_onnx as ex
from intent_detection.common import TrainConfig, read_json
from intent_detection.train import run


def test_build_vocab_map_remaps_and_defaults_to_unk():
    vocab_map, kept = ex.build_vocab_map({3, 7}, vocab_size=10, unk_id=0)
    assert kept.tolist() == [0, 3, 7]
    assert vocab_map[0].item() == 0
    assert vocab_map[3].item() == 1
    assert vocab_map[7].item() == 2
    assert vocab_map[5].item() == 0  # unseen -> UNK's new id
    assert vocab_map.shape == (10,)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory, tiny_model_dir, session_cache_dir):
    root = session_cache_dir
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
        cache_dir=str(root),
        runs_dir=str(tmp_path_factory.mktemp("runs")),
    )
    return run(cfg), root


@pytest.mark.parametrize("prune", [False, True])
def test_export_matches_torch(tmp_path: Path, tiny_run, prune):
    run_dir, cache = tiny_run
    out = tmp_path / ("pruned" if prune else "full")
    stats = ex.export(
        run_dir,
        out,
        prune_vocab=prune,
        cache_dir=cache,
        prune_locales="en-US,pl-PL",
        parity_locales="en-US,pl-PL",
        parity_per_locale=4,
        quantize=True,
    )
    assert (out / "onnx" / "model.onnx").exists()
    assert (out / "onnx" / "model_quantized.onnx").exists()
    assert (out / "tokenizer.json").exists()
    assert stats["parity"]["model.onnx"]["argmax_agreement"] == 1.0
    assert stats["parity"]["model.onnx"]["max_abs_logit_diff"] < 1e-3
    assert stats["parity"]["n"] == 8
    assert "model_quantized.onnx" in stats["latency_ms_cpu_bs1"]
    saved = read_json(out / "export.json")
    assert saved["pruned"] is prune
    if prune:
        assert saved["vocab_size_pruned"] < saved["vocab_size_original"]
        assert read_json(out / "config.json")["pruned_vocab_size"] == saved["vocab_size_pruned"]


def test_pruned_wrapper_maps_unseen_token_to_unk(tiny_run):
    run_dir, cache = tiny_run
    model, tok = ex.load_for_export(run_dir / "model")
    keep = ex.used_token_ids(tok, "en-US", cache)  # English only: Polish words become UNK
    vocab_map, kept = ex.build_vocab_map(keep, model.config.vocab_size, tok.unk_token_id)
    ex.prune_embeddings(model, kept)
    wrapper = ex.ExportWrapper(model, vocab_map).eval()
    polish = tok("obudź mnie", return_tensors="pt")
    unk_only = tok("[UNK] [UNK]", return_tensors="pt")
    with torch.no_grad():
        a = wrapper(polish["input_ids"], polish["attention_mask"]).numpy()
        b = wrapper(unk_only["input_ids"], unk_only["attention_mask"]).numpy()
    assert np.allclose(a, b, atol=1e-5)
