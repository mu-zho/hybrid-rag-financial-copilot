"""FastAPI serving service for Hybrid RAG Financial Copilot."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.engine import HybridRagServingEngine
from src.utils.config import PROJECT_ROOT, load_config, load_json_file

StageName = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=600)
    ticker: str | None = Field(default=None, max_length=12)
    fiscal_year: int | None = Field(default=None, ge=1995, le=2030)
    stage: StageName = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    abstention_threshold: float | None = Field(default=None, ge=-10.0, le=10.0)


class BatchQueryRequest(BaseModel):
    queries: list[QueryRequest] = Field(..., min_length=1, max_length=32)


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    ticker: str
    fiscal_year: int
    section: str
    chunk_type: str
    score: float
    snippet: str


class LatencyOut(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    synthesis_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    question: str
    stage: str
    engine_mode: str
    model_version: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    confidence: float
    computed_display: str | None = None
    citation_precision: float
    span_grounding_rate: float
    numeric_verified: bool
    citations: list[CitationOut]
    latency_ms: LatencyOut


class BatchQueryResponse(BaseModel):
    count: int
    results: list[QueryResponse]


class HealthResponse(BaseModel):
    status: str
    engine_mode: str
    indexed_chunks: int
    available_tickers: int
    model_version: str


@lru_cache(maxsize=1)
def get_engine() -> HybridRagServingEngine:
    cfg = load_config()
    return HybridRagServingEngine(
        app_data_dir=PROJECT_ROOT / "app" / "data",
        models_dir=PROJECT_ROOT / "models",
        prefer_full_onnx=True,
        rrf_k=int(cfg["retrieval"]["default_rrf_k"]),
        default_abstention_threshold=float(cfg["grounding"]["default_abstention_threshold"]),
    )


@lru_cache(maxsize=1)
def get_metrics_summary() -> dict[str, Any]:
    path = PROJECT_ROOT / "reports" / "metrics_summary.json"
    if not path.exists():
        return {}
    return load_json_file(path)


app = FastAPI(
    title="Hybrid RAG Financial Copilot API",
    version="0.1.0",
    description="Hybrid BM25, BGE-small dense, RRF, and ONNX INT8 cross-encoder serving over SEC 10-K filings.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    engine = get_engine()
    cfg = load_config()
    return HealthResponse(
        status="ok",
        engine_mode=engine.mode,
        indexed_chunks=len(engine.chunks),
        available_tickers=len(engine.available_tickers),
        model_version=str(cfg["project"]["version"]),
    )


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    engine = get_engine()
    cfg = load_config()
    metrics = get_metrics_summary()
    return {
        "project": cfg["project"],
        "engine_mode": engine.mode,
        "bi_encoder": cfg["models"]["bi_encoder_repo"],
        "cross_encoder": cfg["models"]["cross_encoder_repo"],
        "nli_verifier": cfg["models"]["nli_repo"],
        "cloud_bundle": metrics.get("cloud_bundle", {}),
        "grounding_and_faithfulness": metrics.get("grounding_and_faithfulness", {}),
    }


@app.get("/metrics")
def service_metrics() -> dict[str, Any]:
    metrics = get_metrics_summary()
    if not metrics:
        raise HTTPException(status_code=503, detail="Metrics summary not initialized.")
    return {
        "retrieval_ablation": metrics.get("retrieval_ablation", {}).get("stages", []),
        "grounding_and_faithfulness": metrics.get("grounding_and_faithfulness", {}),
        "benchmarking": metrics.get("benchmarking", {}),
        "drift_audit": {
            k: v
            for k, v in metrics.get("drift_audit", {}).items()
            if k in {"psi_alerts", "max_psi", "top500_vocab_turnover_pct", "prior_fy_recall_10", "latest_fy_recall_10"}
        },
    }


@app.post("/query", response_model=QueryResponse)
def query_copilot(req: QueryRequest) -> QueryResponse:
    engine = get_engine()
    cfg = load_config()
    res = engine.query(
        question=req.question,
        ticker=req.ticker,
        fiscal_year=req.fiscal_year,
        stage=req.stage,
        top_k=req.top_k,
        abstention_threshold=req.abstention_threshold,
    )
    return QueryResponse(
        question=res["question"],
        stage=res["stage"],
        engine_mode=res["engine_mode"],
        model_version=str(cfg["project"]["version"]),
        answer=res["answer"],
        abstained=res["abstained"],
        abstention_reason=res["abstention_reason"],
        confidence=res["confidence"],
        computed_display=res["computed_display"],
        citation_precision=res["citation_precision"],
        span_grounding_rate=res["span_grounding_rate"],
        numeric_verified=res["numeric_verified"],
        citations=[CitationOut(**c) for c in res["citations"]],
        latency_ms=LatencyOut(**res["latency_ms"]),
    )


@app.post("/query/batch", response_model=BatchQueryResponse)
def query_batch(req: BatchQueryRequest) -> BatchQueryResponse:
    results = [query_copilot(q) for q in req.queries]
    return BatchQueryResponse(count=len(results), results=results)
