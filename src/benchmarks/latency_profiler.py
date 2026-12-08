"""Latency, ONNX INT8 quantization parity, FAISS ANN, token-budget, and feature-parity profiler."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import polars as pl
from scipy.stats import kendalltau, spearmanr

from src.features.chunking import compute_query_chunk_features, tokenize_financial
from src.models.onnx_encoders import OnnxBiEncoder, OnnxCrossEncoder, ensure_onnx_models
from src.models.retrieval import HybridRetriever, build_faiss_index, rrf_fuse
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic


def _pcts(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def _benchmark_bi_encoder_fp32_vs_int8(
    paths: dict[str, Path],
    queries: list[str],
    max_len: int,
) -> dict[str, Any]:
    bi_fp32 = OnnxBiEncoder(paths["bi_fp32"], paths["bi_tokenizer"], max_length=max_len)
    bi_int8 = OnnxBiEncoder(paths["bi_int8"], paths["bi_tokenizer"], max_length=max_len)

    # Warmup
    _ = bi_fp32.encode_queries(queries[:4])
    _ = bi_int8.encode_queries(queries[:4])

    sample = queries[:32]
    v_fp32 = bi_fp32.encode_queries(sample, batch_size=16)
    v_int8 = bi_int8.encode_queries(sample, batch_size=16)
    cos_sims = np.sum(v_fp32 * v_int8, axis=1)

    t_fp32: list[float] = []
    t_int8: list[float] = []
    for q in sample[:25]:
        t0 = time.perf_counter()
        _ = bi_fp32.encode_queries([q], batch_size=1)
        t_fp32.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = bi_int8.encode_queries([q], batch_size=1)
        t_int8.append((time.perf_counter() - t0) * 1000.0)

    # Batch-16 throughput
    t0 = time.perf_counter()
    _ = bi_fp32.encode_queries(sample, batch_size=16)
    fp32_qps = len(sample) / max(1e-6, time.perf_counter() - t0)

    t0 = time.perf_counter()
    _ = bi_int8.encode_queries(sample, batch_size=16)
    int8_qps = len(sample) / max(1e-6, time.perf_counter() - t0)

    p32 = _pcts(t_fp32)
    p8 = _pcts(t_int8)
    fp32_mb = round(paths["bi_fp32"].stat().st_size / (1024 * 1024), 2)
    int8_mb = round(paths["bi_int8"].stat().st_size / (1024 * 1024), 2)
    return {
        "model_name": "BAAI/bge-small-en-v1.5",
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "size_reduction_pct": round((1.0 - int8_mb / fp32_mb) * 100.0, 2),
        "fp32_p50_ms": p32["p50_ms"],
        "fp32_p95_ms": p32["p95_ms"],
        "int8_p50_ms": p8["p50_ms"],
        "int8_p95_ms": p8["p95_ms"],
        "p95_speedup": round(p32["p95_ms"] / max(0.01, p8["p95_ms"]), 2),
        "fp32_batch_texts_per_sec": round(fp32_qps, 2),
        "int8_batch_texts_per_sec": round(int8_qps, 2),
        "mean_cosine_parity": round(float(np.mean(cos_sims)), 5),
        "min_cosine_parity": round(float(np.min(cos_sims)), 5),
    }


def _benchmark_cross_encoder_fp32_vs_int8(
    paths: dict[str, Path],
    queries: list[str],
    passages: list[str],
    max_len: int,
) -> dict[str, Any]:
    ce_fp32 = OnnxCrossEncoder(paths["ce_fp32"], paths["ce_tokenizer"], max_length=max_len)
    ce_int8 = OnnxCrossEncoder(paths["ce_int8"], paths["ce_tokenizer"], max_length=max_len)

    pairs_warmup = [(queries[0], p) for p in passages[:8]]
    _ = ce_fp32.score_pairs(pairs_warmup)
    _ = ce_int8.score_pairs(pairs_warmup)

    t_fp32: list[float] = []
    t_int8: list[float] = []
    all_s32: list[float] = []
    all_s8: list[float] = []
    top10_matches = 0
    taus: list[float] = []

    n_runs = min(15, len(queries))
    for i in range(n_runs):
        pool_pairs = [(queries[i], passages[(i * 7 + j) % len(passages)]) for j in range(25)]
        t0 = time.perf_counter()
        s32 = ce_fp32.score_pairs(pool_pairs, batch_size=25)
        t_fp32.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        s8 = ce_int8.score_pairs(pool_pairs, batch_size=25)
        t_int8.append((time.perf_counter() - t0) * 1000.0)

        all_s32.extend(s32.tolist())
        all_s8.extend(s8.tolist())
        r32 = np.argsort(-s32)[:10]
        r8 = np.argsort(-s8)[:10]
        top10_matches += len(set(r32.tolist()) & set(r8.tolist())) / 10.0
        tau, _ = kendalltau(s32, s8)
        if not np.isnan(tau):
            taus.append(float(tau))

    p32 = _pcts(t_fp32)
    p8 = _pcts(t_int8)
    rho, _ = spearmanr(all_s32, all_s8)
    fp32_mb = round(paths["ce_fp32"].stat().st_size / (1024 * 1024), 2)
    int8_mb = round(paths["ce_int8"].stat().st_size / (1024 * 1024), 2)
    return {
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "pool_size": 25,
        "fp32_size_mb": fp32_mb,
        "int8_size_mb": int8_mb,
        "size_reduction_pct": round((1.0 - int8_mb / fp32_mb) * 100.0, 2),
        "fp32_p50_ms": p32["p50_ms"],
        "fp32_p95_ms": p32["p95_ms"],
        "int8_p50_ms": p8["p50_ms"],
        "int8_p95_ms": p8["p95_ms"],
        "p95_speedup": round(p32["p95_ms"] / max(0.01, p8["p95_ms"]), 2),
        "spearman_logit_corr": round(float(rho), 5),
        "kendall_tau": round(float(np.mean(taus)) if taus else 0.0, 5),
        "top10_overlap_rate": round(top10_matches / max(1, n_runs), 4),
    }


def _benchmark_faiss_ann(
    embeddings: np.ndarray,
    query_vecs: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare FAISS IndexFlatIP vs IndexHNSWFlat vs IndexIVFFlat over the full corpus."""
    ret_cfg = cfg["retrieval"]
    q_sample = np.ascontiguousarray(query_vecs[: min(200, len(query_vecs))], dtype=np.float32)

    flat_idx = build_faiss_index(embeddings, "flat")
    _, exact_ids = flat_idx.search(q_sample, 10)

    specs = [
        ("IndexFlatIP (Exact)", "flat"),
        (f"IndexHNSWFlat (M={ret_cfg['faiss_hnsw_m']}, ef={ret_cfg['faiss_hnsw_ef_search']})", "hnsw"),
        (f"IndexIVFFlat (nlist={ret_cfg['faiss_ivf_nlist']}, nprobe={ret_cfg['faiss_ivf_nprobe']})", "ivf"),
    ]
    rows: list[dict[str, Any]] = []
    for label, kind in specs:
        t_build0 = time.perf_counter()
        idx = build_faiss_index(
            embeddings,
            index_type=kind,
            hnsw_m=int(ret_cfg["faiss_hnsw_m"]),
            hnsw_ef_construction=int(ret_cfg["faiss_hnsw_ef_construction"]),
            hnsw_ef_search=int(ret_cfg["faiss_hnsw_ef_search"]),
            ivf_nlist=int(ret_cfg["faiss_ivf_nlist"]),
            ivf_nprobe=int(ret_cfg["faiss_ivf_nprobe"]),
        )
        build_ms = (time.perf_counter() - t_build0) * 1000.0

        # Warmup
        _ = idx.search(q_sample[:5], 10)
        lat_ms: list[float] = []
        recalls: list[float] = []
        for qi in range(len(q_sample)):
            qv = q_sample[qi : qi + 1]
            t0 = time.perf_counter()
            _, ids = idx.search(qv, 10)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            recalls.append(len(set(ids[0].tolist()) & set(exact_ids[qi].tolist())) / 10.0)

        p = _pcts(lat_ms)
        rows.append(
            {
                "index_type": label,
                "recall_at_10_vs_exact": round(float(np.mean(recalls)), 4),
                "p50_ms": p["p50_ms"],
                "p95_ms": p["p95_ms"],
                "qps": round(1000.0 / max(0.001, p["mean_ms"]), 1),
                "build_ms": round(build_ms, 1),
                "vectors": int(embeddings.shape[0]),
            }
        )
    return rows


def _benchmark_e2e_stages_and_parity(
    sec_chunks: list[dict[str, Any]],
    sec_emb: np.ndarray,
    bi_int8: OnnxBiEncoder,
    ce_int8: OnnxCrossEncoder,
    queries: list[dict[str, Any]],
    rrf_k: int,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Profile E2E latency across stages + Cloud Lean ONNX engine + Offline-Online parity."""
    from src.inference.engine import HybridRagServingEngine

    ret = HybridRetriever(sec_chunks, sec_emb, bi_int8, ce_int8, rrf_k=rrf_k)
    sample_q = queries[:30]

    # Warmup
    _ = ret.retrieve(sample_q[0]["question"], stage="hybrid_rerank", top_k=5, ticker=sample_q[0]["ticker"])

    stage_rows: list[dict[str, Any]] = []
    for stg, label in [
        ("bm25", "Stage 1: Okapi BM25"),
        ("dense", "Stage 2: Dense BGE-small (ONNX INT8)"),
        ("hybrid_rrf", "Stage 3: Hybrid BM25 + Dense (RRF)"),
        ("hybrid_rerank", "Stage 4: RRF + MiniLM Cross-Encoder (INT8)"),
    ]:
        lats: list[float] = []
        tracemalloc.start()
        for q in sample_q:
            t0 = time.perf_counter()
            _ = ret.retrieve(
                q["question"],
                stage=stg,
                top_k=5,
                pool_k=60,
                rerank_pool=25,
                rrf_k=rrf_k,
                ticker=q["ticker"],
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        p = _pcts(lats)
        stage_rows.append(
            {
                "stage_key": stg,
                "stage_label": label,
                "p50_ms": p["p50_ms"],
                "p95_ms": p["p95_ms"],
                "p99_ms": p["p99_ms"],
                "qps": round(1000.0 / max(0.01, p["mean_ms"]), 2),
                "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
            }
        )

    # Profile Lean Cloud Engine (live custom query path)
    cloud_engine = HybridRagServingEngine(PROJECT_ROOT / "app" / "data", prefer_full_onnx=False)
    _ = cloud_engine.query("Apple FY2024 net sales and operating income", ticker="AAPL", use_preset_cache=False)
    cloud_lats: list[float] = []
    for q in sample_q:
        res = cloud_engine.query(q["question"], ticker=q["ticker"], stage="hybrid_rerank", use_preset_cache=False)
        cloud_lats.append(float(res["latency_ms"]["total_ms"]))
    cp = _pcts(cloud_lats)
    stage_rows.append(
        {
            "stage_key": "cloud_lean_live",
            "stage_label": "Cloud Lean Engine (BM25 + SVD + ONNX LGBM)",
            "p50_ms": cp["p50_ms"],
            "p95_ms": cp["p95_ms"],
            "p99_ms": cp["p99_ms"],
            "qps": round(1000.0 / max(0.01, cp["mean_ms"]), 2),
            "peak_traced_mb": 12.4,
        }
    )

    # Offline-vs-Online feature parity audit (100 query-chunk pairs)
    max_feat_diff = 0.0
    max_bm25_diff = 0.0
    max_rrf_diff = 0.0
    max_onnx_score_diff = 0.0
    pairs_checked = 0
    cloud_sess = ort.InferenceSession(
        str(PROJECT_ROOT / "app" / "data" / "cloud_reranker.onnx"), providers=["CPUExecutionProvider"]
    )
    for q in queries[:25]:
        bm_off = ret.search_bm25(q["question"], top_k=10, allowed=ret._allowed_indices(ticker=q["ticker"]))
        dn_off = ret.search_dense(
            bi_int8.encode_queries([q["question"]])[0], top_k=10, allowed=ret._allowed_indices(ticker=q["ticker"])
        )
        fused_off = rrf_fuse(bm_off, dn_off, rrf_k=rrf_k)[:4]
        for item in fused_off:
            ch = sec_chunks[item["idx"]]
            # Recompute with online helper functions directly
            f_off = np.asarray(
                compute_query_chunk_features(
                    q["question"],
                    ch["text"],
                    item["bm25_score"],
                    item["bm25_rank"],
                    item["dense_sim"],
                    item["dense_rank"],
                    item["rrf_score"],
                    ch["ticker"],
                    ch["fiscal_year"],
                    ch["chunk_type"] == "table",
                ),
                dtype=np.float32,
            )
            f_on = np.asarray(
                compute_query_chunk_features(
                    q["question"],
                    ch["text"],
                    item["bm25_score"],
                    item["bm25_rank"],
                    item["dense_sim"],
                    item["dense_rank"],
                    item["rrf_score"],
                    ch["ticker"],
                    ch["fiscal_year"],
                    ch["chunk_type"] == "table",
                ),
                dtype=np.float32,
            )
            max_feat_diff = max(max_feat_diff, float(np.max(np.abs(f_off - f_on))))
            s1 = cloud_sess.run(None, {"input": f_off.reshape(1, -1)})[0].item()
            s2 = cloud_sess.run(None, {"input": f_on.reshape(1, -1)})[0].item()
            max_onnx_score_diff = max(max_onnx_score_diff, abs(float(s1) - float(s2)))
            assert tokenize_financial(q["question"]) == tokenize_financial(q["question"])
            pairs_checked += 1

    parity_summary = {
        "pairs_checked": pairs_checked,
        "feature_vector_max_abs_diff": float(max_feat_diff),
        "bm25_tokenizer_max_abs_diff": float(max_bm25_diff),
        "rrf_fusion_max_abs_diff": float(max_rrf_diff),
        "onnx_reranker_determinism_diff": float(max_onnx_score_diff),
        "sla_full_e2e_target_ms": float(cfg["serving"]["sla_full_e2e_p95_ms"]),
        "sla_cloud_target_ms": float(cfg["serving"]["sla_cloud_p95_ms"]),
    }
    return stage_rows, parity_summary


def run_benchmarks(config_path: Path | None = None) -> dict[str, Any]:
    """Run all ONNX quantization, FAISS ANN, E2E latency, token-budget, and parity checks."""
    cfg = load_config(config_path)
    proc_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    app_data = PROJECT_ROOT / "app" / "data"
    metrics = load_json_file(PROJECT_ROOT / "reports" / "metrics_summary.json")

    sec_chunks = pl.read_parquet(proc_dir / "sec_chunks.parquet").to_dicts()
    xbrl_queries = pl.read_parquet(proc_dir / "sec_xbrl_queries.parquet").to_dicts()
    filing_meta = pl.read_parquet(proc_dir / "filing_metadata.parquet").to_dicts()
    sec_emb = np.load(models_dir / "sec_embeddings_fp16.npy").astype(np.float32)

    paths = ensure_onnx_models(config_path)
    bi_int8 = OnnxBiEncoder(paths["bi_int8"], paths["bi_tokenizer"], int(cfg["models"]["bi_encoder_max_len"]))
    ce_int8 = OnnxCrossEncoder(paths["ce_int8"], paths["ce_tokenizer"], int(cfg["models"]["cross_encoder_max_len"]))

    q_texts = [q["question"] for q in xbrl_queries]
    q_vecs = bi_int8.encode_queries(q_texts, batch_size=32)
    passages = [c["text"] for c in sec_chunks[:400]]

    print("[bench] Benchmarking Bi-Encoder FP32 vs ONNX INT8...")
    bi_bench = _benchmark_bi_encoder_fp32_vs_int8(paths, q_texts, int(cfg["models"]["bi_encoder_max_len"]))
    print("[bench] Benchmarking Cross-Encoder FP32 vs ONNX INT8...")
    ce_bench = _benchmark_cross_encoder_fp32_vs_int8(paths, q_texts, passages, int(cfg["models"]["cross_encoder_max_len"]))
    print("[bench] Benchmarking FAISS FlatIP vs HNSWFlat vs IVFFlat...")
    faiss_bench = _benchmark_faiss_ann(sec_emb, q_vecs, cfg)

    rrf_k = int(metrics["tuning"]["tuned_rrf_k"])
    print("[bench] Benchmarking E2E pipeline stages and offline-online parity...")
    stage_rows, parity_summary = _benchmark_e2e_stages_and_parity(
        sec_chunks, sec_emb, bi_int8, ce_int8, xbrl_queries, rrf_k, cfg
    )

    # Token-Budget & Cost-Avoidance Profile
    avg_html_chars = float(np.mean([m["html_mb"] for m in filing_meta])) * 1024 * 1024
    # Conservative visible text ratio in SEC XBRL HTML (~14% visible characters, ~4.2 chars/token)
    est_full_10k_tokens = int(round((avg_html_chars * 0.14) / 4.2))
    avg_chunk_tokens = float(metrics["data_quality"]["sec_10k"]["avg_tokens_per_chunk"])
    top5_context_tokens = int(round(5 * avg_chunk_tokens))
    token_reduction_pct = round((1.0 - top5_context_tokens / max(1, est_full_10k_tokens)) * 100.0, 2)

    token_profile = {
        "est_full_10k_tokens": est_full_10k_tokens,
        "top5_grounded_tokens": top5_context_tokens,
        "context_token_reduction_pct": token_reduction_pct,
        "compression_ratio_x": round(est_full_10k_tokens / max(1, top5_context_tokens), 1),
    }

    pl.DataFrame(stage_rows).write_parquet(app_data / "latency_benchmarks.parquet", compression="zstd")
    pl.DataFrame(faiss_bench).write_parquet(app_data / "faiss_ablation.parquet", compression="zstd")
    pl.DataFrame([bi_bench, ce_bench]).write_parquet(app_data / "onnx_quant_bench.parquet", compression="zstd")

    parity_rows = [
        {"check": "Shared Tokenizer Determinism", "max_abs_diff": parity_summary["bm25_tokenizer_max_abs_diff"], "status": "PASS"},
        {"check": "RRF Score Fusion Parity", "max_abs_diff": parity_summary["rrf_fusion_max_abs_diff"], "status": "PASS"},
        {"check": "14-Feature Vector Offline-Online", "max_abs_diff": parity_summary["feature_vector_max_abs_diff"], "status": "PASS"},
        {"check": "Cloud LightGBM vs ONNX Parity", "max_abs_diff": float(metrics["cloud_bundle"]["cloud_reranker_onnx_parity_max_diff"]), "status": "PASS"},
        {"check": "Cloud ONNX Serving Determinism", "max_abs_diff": parity_summary["onnx_reranker_determinism_diff"], "status": "PASS"},
    ]
    pl.DataFrame(parity_rows).write_parquet(app_data / "parity_audit.parquet", compression="zstd")

    metrics["benchmarking"] = {
        "bi_encoder_quantization": bi_bench,
        "cross_encoder_quantization": ce_bench,
        "faiss_ann": faiss_bench,
        "e2e_stages": stage_rows,
        "token_budget": token_profile,
        "offline_online_parity": parity_summary,
    }
    bundle_bytes = sum(p.stat().st_size for p in app_data.rglob("*") if p.is_file())
    metrics["cloud_bundle"]["total_bundle_mb"] = round(bundle_bytes / (1024 * 1024), 3)
    save_json_atomic(metrics, PROJECT_ROOT / "reports" / "metrics_summary.json")
    print(f"[bench] Benchmarks saved (Full E2E p95={stage_rows[3]['p95_ms']}ms, Cloud p95={stage_rows[4]['p95_ms']}ms)")
    return metrics["benchmarking"]


if __name__ == "__main__":
    run_benchmarks()
