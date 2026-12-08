"""FastAPI endpoint schema, batch inference, and edge-case tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_and_model_info() -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] >= 1000

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["bi_encoder"] == "BAAI/bge-small-en-v1.5"
    assert info["cross_encoder"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_query_single_and_abstention() -> None:
    resp = client.post(
        "/query",
        json={
            "question": "What was Apple AAPL net sales in FY2024?",
            "ticker": "AAPL",
            "stage": "hybrid_rerank",
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert data["citation_precision"] == 1.0
    assert data["latency_ms"]["total_ms"] > 0.0

    abstain_resp = client.post(
        "/query",
        json={
            "question": "What was TSLA Tesla FY2024 operating margin?",
            "stage": "hybrid_rerank",
            "top_k": 5,
        },
    )
    assert abstain_resp.status_code == 200
    assert abstain_resp.json()["abstained"] is True


def test_batch_query_and_validation_error() -> None:
    resp = client.post(
        "/query/batch",
        json={
            "queries": [
                {"question": "Microsoft MSFT FY2024 operating income", "ticker": "MSFT"},
                {"question": "Nvidia NVDA FY2024 total revenue", "ticker": "NVDA"},
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.json()["count"] == 2

    bad = client.post("/query", json={"question": "hi"})
    assert bad.status_code == 422


def test_metrics_endpoint() -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload["retrieval_ablation"]) == 4
    assert "grounding_and_faithfulness" in payload


def test_query_all_stages_and_batch_bounds() -> None:
    for stg in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
        r = client.post(
            "/query",
            json={"question": "Microsoft revenue and operating income", "ticker": "MSFT", "stage": stg},
        )
        assert r.status_code == 200
        assert r.json()["stage"] == stg

    empty_batch = client.post("/query/batch", json={"queries": []})
    assert empty_batch.status_code == 422

    too_many = client.post(
        "/query/batch",
        json={"queries": [{"question": "Apple revenue"} for _ in range(33)]},
    )
    assert too_many.status_code == 422
