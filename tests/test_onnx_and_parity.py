"""ONNX Runtime artifact, numerical parity, and offline-online feature parity tests."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

from src.features.chunking import CLOUD_FEATURE_NAMES, compute_query_chunk_features
from src.utils.config import PROJECT_ROOT, load_json_file


def test_cloud_reranker_onnx_loads_and_scores_deterministically() -> None:
    onnx_path = PROJECT_ROOT / "app" / "data" / "cloud_reranker.onnx"
    assert onnx_path.exists()
    assert onnx_path.stat().st_size <= 2 * 1024 * 1024

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feats = np.asarray(
        [
            compute_query_chunk_features(
                query="Apple FY2024 total net sales revenue",
                chunk_text="[AAPL FY2024 | Item 8 | in millions] Total net sales $391,035",
                bm25_score=9.4,
                bm25_rank=0,
                dense_sim=0.72,
                dense_rank=0,
                rrf_score=0.048,
                chunk_ticker="AAPL",
                chunk_fy=2024,
                is_table_chunk=True,
            )
        ],
        dtype=np.float32,
    )
    assert feats.shape == (1, len(CLOUD_FEATURE_NAMES))
    out1 = sess.run(None, {"input": feats})[0].reshape(-1)
    out2 = sess.run(None, {"input": feats})[0].reshape(-1)
    assert np.allclose(out1, out2, atol=1e-6)


def test_metrics_summary_parity_and_quantization_bounds() -> None:
    metrics = load_json_file(PROJECT_ROOT / "reports" / "metrics_summary.json")
    parity = metrics["benchmarking"]["offline_online_parity"]
    assert parity["feature_vector_max_abs_diff"] == 0.0
    assert parity["bm25_tokenizer_max_abs_diff"] == 0.0
    assert parity["rrf_fusion_max_abs_diff"] == 0.0
    assert metrics["cloud_bundle"]["cloud_reranker_onnx_parity_max_diff"] <= 1e-4

    bi = metrics["benchmarking"]["bi_encoder_quantization"]
    ce = metrics["benchmarking"]["cross_encoder_quantization"]
    assert bi["mean_cosine_parity"] >= 0.95
    assert ce["spearman_logit_corr"] >= 0.95
    assert bi["int8_size_mb"] < bi["fp32_size_mb"]
    assert ce["int8_size_mb"] < ce["fp32_size_mb"]


def test_cloud_dense_bundle_shapes_and_normalization() -> None:
    npz = np.load(PROJECT_ROOT / "app" / "data" / "cloud_dense_bundle.npz", allow_pickle=True)
    doc_emb = npz["doc_embeddings"].astype(np.float32)
    svd_comp = npz["svd_components"].astype(np.float32)
    assert doc_emb.shape[0] >= 1000
    assert doc_emb.shape[1] == svd_comp.shape[1]
    norms = np.linalg.norm(doc_emb, axis=1)
    assert np.all(norms > 0.98) and np.all(norms < 1.02)
