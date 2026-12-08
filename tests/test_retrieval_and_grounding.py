"""Hybrid retrieval, RRF monotonicity, citation grounding, numeric calculator, and abstention tests."""

from __future__ import annotations

import numpy as np

from src.inference.engine import HybridRagServingEngine
from src.models.grounding import (
    _strip_structural_tokens,
    compute_grounded_numeric_summary,
    synthesize_grounded_answer,
    verify_answer_grounding,
)
from src.models.retrieval import build_faiss_index, rrf_fuse
from src.utils.config import PROJECT_ROOT


def test_rrf_fusion_prefers_dual_channel_agreement() -> None:
    bm25 = [(10, 8.2), (11, 5.1), (12, 3.0)]
    dense = [(11, 0.91), (13, 0.85), (10, 0.77)]
    fused = rrf_fuse(bm25, dense, rrf_k=40)
    top_ids = [item["idx"] for item in fused[:2]]
    assert set(top_ids) == {10, 11}
    assert fused[0]["rrf_score"] >= fused[-1]["rrf_score"]


def test_numeric_calculator_yoy_and_margin() -> None:
    chunks = [
        {
            "chunk_id": "SEC_TEST_2024_0001",
            "ticker": "TEST",
            "fiscal_year": 2024,
            "unit_scale": "in millions",
            "text": "Total revenue | $120,000\nOperating income | $30,000",
        },
        {
            "chunk_id": "SEC_TEST_2023_0001",
            "ticker": "TEST",
            "fiscal_year": 2023,
            "unit_scale": "in millions",
            "text": "Total revenue | $100,000\nOperating income | $24,000",
        },
    ]
    yoy_val, yoy_disp, _ = compute_grounded_numeric_summary(
        "What was TEST year-over-year revenue growth rate from FY2023 to FY2024?",
        chunks,
    )
    assert yoy_val == 20.0
    assert yoy_disp == "+20.00%"

    m_val, m_disp, _ = compute_grounded_numeric_summary(
        "Calculate TEST operating margin percentage in FY2024.",
        chunks,
    )
    assert m_val == 25.0
    assert m_disp == "25.00%"


def test_abstention_triggers_on_out_of_scope_entity() -> None:
    chunks = [
        {
            "chunk_id": "SEC_AAPL_2024_0001",
            "doc_id": "AAPL_FY2024",
            "ticker": "AAPL",
            "fiscal_year": 2024,
            "section": "Item 7 (MD&A)",
            "chunk_type": "table",
            "rerank_score": 4.5,
            "text": "Apple Inc. FY2024 net sales were $391,035 million.",
        }
    ]
    res = synthesize_grounded_answer(
        question="What was TSLA Tesla FY2024 cloud segment revenue?",
        chunks=chunks,
        abstention_threshold=-1.5,
        allow_abstention=True,
    )
    assert res["abstained"] is True
    assert res["citations"] == []
    assert "Insufficient grounded evidence" in res["answer"]


def test_live_engine_cites_and_abstains_cleanly() -> None:
    engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    ans = engine.query(
        question="What was Apple AAPL total net sales and operating income in FY2024?",
        ticker="AAPL",
        stage="hybrid_rerank",
        top_k=5,
        use_preset_cache=False,
    )
    assert ans["abstained"] is False
    assert len(ans["citations"]) >= 1
    assert ans["citation_precision"] == 1.0
    assert ans["span_grounding_rate"] >= 0.5
    assert ans["numeric_verified"] is True

    abstain = engine.query(
        question="What was TSLA Tesla FY2024 operating margin?",
        stage="hybrid_rerank",
        top_k=5,
        use_preset_cache=False,
    )
    assert abstain["abstained"] is True
    assert abstain["citations"] == []


def test_faiss_index_variants_flat_hnsw_ivf() -> None:
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(120, 32)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    for kind in ("flat", "hnsw", "ivf"):
        idx = build_faiss_index(emb, index_type=kind, ivf_nlist=8, ivf_nprobe=4)
        sims, ids = idx.search(emb[:5], 3)
        assert ids.shape == (5, 3)
        assert all(ids[i, 0] == i for i in range(5))
        assert np.all(sims[:, 0] > 0.99)


def test_serving_engine_all_four_stages_live() -> None:
    engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    for stg in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
        res = engine.query(
            question="Apple AAPL total net sales and operating income",
            ticker="AAPL",
            stage=stg,
            top_k=4,
            use_preset_cache=False,
        )
        assert res["stage"] == stg
        assert res["engine_mode"] == "cloud_lean_live"
        assert len(res["retrieved_chunks"]) <= 4
        assert res["latency_ms"]["total_ms"] >= 0.0


def test_serving_engine_preset_replay_and_fy_filter() -> None:
    engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    preset = next(p for p in engine.presets if not p["expected_abstain"])
    res = engine.query(
        question=preset["question"],
        stage="hybrid_rerank",
        top_k=5,
        use_preset_cache=True,
    )
    assert res["engine_mode"] == "preset_bge_minilm_replay"

    fy_target = engine.available_years[-1]
    fy_res = engine.query(
        question="Total revenue and net income",
        fiscal_year=fy_target,
        stage="hybrid_rrf",
        top_k=5,
        use_preset_cache=False,
    )
    assert fy_res["retrieved_chunks"]
    assert all(int(c["fiscal_year"]) == fy_target for c in fy_res["retrieved_chunks"])


def test_verify_answer_grounding_flags_ungrounded_numbers() -> None:
    chunks = [
        {
            "chunk_id": "SEC_AAPL_2025_0015",
            "text": "[AAPL FY2025 | Item 8] Total net sales | $416,161 million.",
        }
    ]
    cits = [
        {
            "chunk_id": "SEC_AAPL_2025_0015",
            "snippet": "Total net sales | $416,161 million.",
        }
    ]
    bad = verify_answer_grounding(
        answer_text="Total net sales reached $999,888 million [SEC_AAPL_2025_0015].",
        citations=cits,
        retrieved_chunks=chunks,
    )
    assert bad["numeric_verified"] is False

    stripped = _strip_structural_tokens("Grounded metric: $416,161.0M [SEC_AAPL_2025_0015] in Form 10-K Item 8.")
    assert "SEC_AAPL_2025_0015" not in stripped
    assert "416,161.0M" in stripped


def test_apple_preset_revenue_extracts_exact_416161m_without_item8_leak() -> None:
    engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    aapl_rev = next(p for p in engine.presets if p["preset_id"] == "SEC_00")
    res = engine.query(
        question=aapl_rev["question"],
        ticker="AAPL",
        stage="hybrid_rerank",
        top_k=5,
        use_preset_cache=True,
    )
    assert res["abstained"] is False
    assert res["computed_display"] == "$416,161.0M"
    assert res["citation_precision"] == 1.0
    assert res["numeric_verified"] is True
    assert "| - |" not in res["answer"]
    assert all("Item 8" not in cit["snippet"] for cit in res["citations"])


def test_percentage_row_never_formatted_as_dollar_millions() -> None:
    chunks = [
        {
            "chunk_id": "SEC_AAPL_2026_0011",
            "doc_id": "AAPL_FY2026",
            "ticker": "AAPL",
            "fiscal_year": 2026,
            "section": "Item 7 (MD&A)",
            "chunk_type": "table",
            "unit_scale": "reported units",
            "rerank_score": 0.4,
            "text": (
                "[AAPL FY2026 | Item 7 (MD&A) | Operating Expenses | reported units]\n"
                "| Percentage of total net sales | 10 | % | 8 | % | 8 | % | - | - |"
            ),
        }
    ]
    res = synthesize_grounded_answer(
        question="What percentage of total net sales were operating expenses?",
        chunks=chunks,
        abstention_threshold=-3.5,
        explicit_ticker="AAPL",
    )
    assert res["abstained"] is False
    assert res["computed_display"] == "10%"
    assert "$10.0M" not in res["answer"]
    assert "| - |" not in res["citations"][0]["snippet"]
