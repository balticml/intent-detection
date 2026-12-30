from pathlib import Path

import numpy as np
import onnx
import torch

from intent_detection import export_onnx as ex
from intent_detection.quantize import quantize_weight_only_int8, symmetric_int8


def test_symmetric_int8_roundtrip_is_close():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(16, 8)).astype(np.float32)
    q, scale = symmetric_int8(w, axis=0)
    assert q.dtype == np.int8
    assert scale.shape == (8,)
    err = np.abs(q.astype(np.float32) * scale - w).max()
    assert err <= (np.abs(w).max(axis=0) / 127).max() + 1e-6


def test_weight_only_int8_matches_fp32(tmp_path: Path, tiny_model_dir: Path):
    model, tok = ex.load_for_export(tiny_model_dir)
    wrapper = ex.ExportWrapper(model).eval()
    enc = tok(["wake me up at seven", "play some jazz"], padding=True, return_tensors="pt")
    fp32 = tmp_path / "m.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (enc["input_ids"], enc["attention_mask"]),
            str(fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}},
            opset_version=ex.OPSET,
            dynamo=False,
        )
    q = tmp_path / "q.onnx"
    stats = quantize_weight_only_int8(fp32, q)
    assert stats["matmul"] > 0
    assert stats["gather"] == 1
    ops = {n.op_type for n in onnx.load(str(q)).graph.node}
    assert "DequantizeLinear" in ops
    assert "MatMulInteger" not in ops  # no activation quantisation
    assert q.stat().st_size < fp32.stat().st_size

    ref = ex.ort_logits(ex.ort_session(fp32), enc)
    got = ex.ort_logits(ex.ort_session(q), enc)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 0.1 * (np.abs(ref).max() + 1e-6) + 1e-3
