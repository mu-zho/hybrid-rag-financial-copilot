"""Split isolation, anti-leakage, and metadata filter boundary tests."""

from __future__ import annotations

import pyarrow.parquet as pq

from src.inference.engine import HybridRagServingEngine
from src.utils.config import PROJECT_ROOT, load_json_file


def test_finqa_split_isolation() -> None:
    audit = load_json_file(PROJECT_ROOT / "reports" / "data_quality_audit.json")
    assert audit["finqa"]["overlapping_query_ids"] == 0
    assert audit["finqa"]["overlapping_doc_ids"] == 0
    assert audit["finqa"]["dev_queries"] >= 800
    assert audit["finqa"]["test_queries"] >= 1100


def test_preset_queries_disjoint_categories() -> None:
    tbl = pq.read_table(PROJECT_ROOT / "app" / "data" / "preset_queries.parquet")
    rows = tbl.to_pylist()
    assert len(rows) >= 60
    ids = [r["preset_id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert any(r["expected_abstain"] for r in rows)
    assert any(not r["expected_abstain"] for r in rows)


def test_metadata_ticker_filter_prevents_cross_issuer_leakage() -> None:
    engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    res = engine.query(
        question="What was total revenue and operating income?",
        ticker="AAPL",
        stage="hybrid_rerank",
        top_k=5,
        use_preset_cache=False,
    )
    assert res["retrieved_chunks"]
    assert all(ch["ticker"] == "AAPL" for ch in res["retrieved_chunks"])
