"""Full training, ONNX quantization, 4-stage evaluation, and lean cloud bundle export pipeline."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxmltools
import onnxruntime as ort
import polars as pl
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.chunking import (
    CLOUD_FEATURE_NAMES,
    compute_query_chunk_features,
    tokenize_financial,
)
from src.models.evaluator import (
    evaluate_grounding_and_faithfulness,
    evaluate_retrieval_suite,
    evaluate_stratified_finqa,
)
from src.models.grounding import synthesize_grounded_answer
from src.models.onnx_encoders import (
    OnnxBiEncoder,
    OnnxCrossEncoder,
    OnnxNliVerifier,
    ensure_onnx_models,
)
from src.models.retrieval import HybridRetriever, rrf_fuse
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic


def _encode_or_load(
    encoder: OnnxBiEncoder,
    texts: list[str],
    cache_path: Path,
    batch_size: int = 32,
) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(texts):
            return arr.astype(np.float32)
    vecs = encoder.encode(texts, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vecs.astype(np.float16))
    return vecs


def _tune_rrf_and_threshold(
    dev_retriever: HybridRetriever,
    dev_queries: list[dict[str, Any]],
    dev_vecs: np.ndarray,
    cal_probes: list[dict[str, Any]],
    cal_probe_vecs: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[int, float, list[dict[str, Any]]]:
    """Tune RRF k on FinQA dev and calibrate abstention threshold on dev + held-out probes."""
    sample_n = min(300, len(dev_queries))
    sub_q = dev_queries[:sample_n]
    sub_v = dev_vecs[:sample_n]

    best_k = int(cfg["retrieval"]["default_rrf_k"])
    best_mrr = -1.0
    for k in cfg["retrieval"]["rrf_k_candidates"]:
        res = evaluate_retrieval_suite(
            dev_retriever,
            sub_q,
            sub_v,
            stages=["hybrid_rrf"],
            rrf_k=int(k),
            scoped_by_doc=True,
        )
        mrr = res["hybrid_rrf"]["mrr_at_10"]
        if mrr > best_mrr:
            best_mrr = mrr
            best_k = int(k)

    # Collect top reranker scores for answerable dev queries vs unanswerable calibration probes
    ans_sample = min(150, len(dev_queries))
    ans_records: list[tuple[str, list[dict[str, Any]]]] = []
    for idx in range(ans_sample):
        q = dev_queries[idx]
        top = dev_retriever.retrieve(
            q["question"],
            stage="hybrid_rerank",
            top_k=5,
            rerank_pool=25,
            rrf_k=best_k,
            doc_id=q["doc_id"],
            query_vec=dev_vecs[idx],
        )
        ans_records.append((q["question"], top))

    probe_records: list[tuple[str, list[dict[str, Any]]]] = []
    for idx, p in enumerate(cal_probes):
        top = dev_retriever.retrieve(
            p["question"],
            stage="hybrid_rerank",
            top_k=5,
            rerank_pool=25,
            rrf_k=best_k,
            query_vec=cal_probe_vecs[idx],
        )
        probe_records.append((p["question"], top))

    sweep_rows: list[dict[str, Any]] = []
    best_tau = float(cfg["grounding"]["default_abstention_threshold"])
    best_f1 = -1.0
    for tau in cfg["grounding"]["abstention_threshold_candidates"]:
        tau_f = float(tau)
        fp = sum(
            1
            for q_txt, chs in ans_records
            if synthesize_grounded_answer(q_txt, chs, abstention_threshold=tau_f)["abstained"]
        )
        tp = sum(
            1
            for q_txt, chs in probe_records
            if synthesize_grounded_answer(q_txt, chs, abstention_threshold=tau_f)["abstained"]
        )
        fn = len(probe_records) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        sweep_rows.append(
            {
                "threshold": tau_f,
                "abstention_precision": round(prec, 4),
                "abstention_recall": round(rec, 4),
                "abstention_f1": round(f1, 4),
                "false_abstention_rate": round(fp / max(1, len(ans_records)), 4),
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_tau = tau_f

    return best_k, best_tau, sweep_rows


def _build_lean_cloud_bundle(
    cfg: dict[str, Any],
    sec_chunks: list[dict[str, Any]],
    finqa_test_chunks: list[dict[str, Any]],
    sec_xbrl_queries: list[dict[str, Any]],
    finqa_test_queries: list[dict[str, Any]],
    holdout_probes: list[dict[str, Any]],
    sec_retriever: HybridRetriever,
    finqa_dev_retriever: HybridRetriever,
    finqa_dev_queries: list[dict[str, Any]],
    finqa_dev_vecs: np.ndarray,
    bi_encoder: OnnxBiEncoder,
    cross_encoder: OnnxCrossEncoder,
    rrf_k: int,
    abstention_tau: float,
) -> dict[str, Any]:
    """Build <= 8 MB lean Streamlit Cloud serving bundle with distilled ONNX reranker and presets."""
    app_data = PROJECT_ROOT / "app" / "data"
    app_data.mkdir(parents=True, exist_ok=True)
    serving_cfg = cfg["serving"]

    # 1. Train distilled LightGBM cloud reranker on FinQA dev pairs mimicking MiniLM Cross-Encoder
    x_train_rows: list[list[float]] = []
    y_train_rows: list[float] = []
    for idx in range(min(220, len(finqa_dev_queries))):
        q = finqa_dev_queries[idx]
        bm = finqa_dev_retriever.search_bm25(q["question"], top_k=25, allowed=finqa_dev_retriever._allowed_indices(doc_id=q["doc_id"]))
        dn = finqa_dev_retriever.search_dense(finqa_dev_vecs[idx], top_k=25, allowed=finqa_dev_retriever._allowed_indices(doc_id=q["doc_id"]))
        fused = rrf_fuse(bm, dn, rrf_k=rrf_k)[:14]
        if not fused:
            continue
        pairs = [(q["question"], finqa_dev_retriever.chunks[it["idx"]]["text"]) for it in fused]
        ce_logits = cross_encoder.score_pairs(pairs, batch_size=32)
        for it, ce_sc in zip(fused, ce_logits, strict=True):
            ch = finqa_dev_retriever.chunks[it["idx"]]
            feats = compute_query_chunk_features(
                query=q["question"],
                chunk_text=ch["text"],
                bm25_score=it["bm25_score"],
                bm25_rank=it["bm25_rank"],
                dense_sim=it["dense_sim"],
                dense_rank=it["dense_rank"],
                rrf_score=it["rrf_score"],
                chunk_ticker=ch["ticker"],
                chunk_fy=ch["fiscal_year"],
                is_table_chunk=(ch["chunk_type"] == "table"),
            )
            x_train_rows.append(feats)
            y_train_rows.append(float(ce_sc))

    x_train = np.asarray(x_train_rows, dtype=np.float32)
    y_train = np.asarray(y_train_rows, dtype=np.float32)
    lgb_reranker = lgb.LGBMRegressor(
        n_estimators=120,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.06,
        subsample_for_bin=20000,
        random_state=42,
        verbose=-1,
    )
    lgb_reranker.fit(x_train, y_train)
    onnx_model = onnxmltools.convert_lightgbm(
        lgb_reranker,
        initial_types=[("input", FloatTensorType([None, len(CLOUD_FEATURE_NAMES)]))],
        target_opset=15,
    )
    cloud_onnx_path = app_data / "cloud_reranker.onnx"
    onnxmltools.utils.save_model(onnx_model, str(cloud_onnx_path))

    # Verify ONNX numerical parity against LightGBM
    sess = ort.InferenceSession(str(cloud_onnx_path), providers=["CPUExecutionProvider"])
    lgb_preds = lgb_reranker.predict(x_train[:256]).astype(np.float32)
    ort_preds = sess.run(None, {"input": x_train[:256]})[0].reshape(-1).astype(np.float32)
    cloud_onnx_max_diff = float(np.max(np.abs(lgb_preds - ort_preds)))

    # 2. Select preset queries (60 SEC XBRL + 12 FinQA + 8 Abstention Probes = 80 total)
    preset_sec = []
    seen_tkr_metric: set[tuple[str, str]] = set()
    for q in sec_xbrl_queries:
        key = (q["ticker"], q["metric"])
        if key not in seen_tkr_metric and len(preset_sec) < 60:
            seen_tkr_metric.add(key)
            preset_sec.append(q)
    preset_finqa = finqa_test_queries[:12]
    preset_probes = holdout_probes[:8]

    # Collect required chunk IDs so every preset query's retrieved chunks are inside the cloud slice
    required_cids: set[str] = set()
    preset_rows: list[dict[str, Any]] = []

    finqa_test_retriever = HybridRetriever(
        finqa_test_chunks,
        np.load(PROJECT_ROOT / "models" / "finqa_test_embeddings_fp16.npy").astype(np.float32),
        bi_encoder=bi_encoder,
        cross_encoder=cross_encoder,
        rrf_k=rrf_k,
    )

    def _run_preset(
        preset_id: str,
        source_tag: str,
        question: str,
        retriever: HybridRetriever,
        ticker: str | None,
        fiscal_year: int | None,
        doc_id: str | None,
        gold_cids: list[str],
        gold_display: str,
        expected_abstain: bool,
    ) -> None:
        stage_payload: dict[str, Any] = {}
        for stg in ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]:
            hits = retriever.retrieve(
                query=question,
                stage=stg,
                top_k=5,
                pool_k=60,
                rerank_pool=25,
                rrf_k=rrf_k,
                ticker=ticker if stg != "bm25" or ticker else ticker,
                fiscal_year=fiscal_year,
                doc_id=doc_id,
            )
            for h in hits:
                required_cids.add(h["chunk_id"])
            synth = synthesize_grounded_answer(
                question=question,
                chunks=hits,
                abstention_threshold=abstention_tau if stg == "hybrid_rerank" else -99.0,
                explicit_ticker=ticker,
                allow_abstention=(stg == "hybrid_rerank"),
            )
            stage_payload[stg] = {
                "answer": synth["answer"],
                "abstained": synth["abstained"],
                "confidence": synth["confidence"],
                "computed_display": synth["computed_display"],
                "citation_precision": synth["citation_precision"],
                "span_grounding_rate": synth["span_grounding_rate"],
                "numeric_verified": synth["numeric_verified"],
                "citations": synth["citations"],
                "top_chunks": [
                    {
                        "chunk_id": h["chunk_id"],
                        "doc_id": h["doc_id"],
                        "ticker": h["ticker"],
                        "fiscal_year": int(h["fiscal_year"]),
                        "section": h["section"],
                        "chunk_type": h["chunk_type"],
                        "score": round(float(h.get("rerank_score", h.get("score", 0.0))), 4),
                        "bm25_rank": int(h.get("bm25_rank", 999)),
                        "dense_rank": int(h.get("dense_rank", 999)),
                        "rrf_score": round(float(h.get("rrf_score", 0.0)), 5),
                        "text": h["text"][:650],
                    }
                    for h in hits
                ],
            }
        preset_rows.append(
            {
                "preset_id": preset_id,
                "source": source_tag,
                "ticker": ticker or "",
                "fiscal_year": int(fiscal_year or 0),
                "question": question,
                "gold_display": gold_display,
                "gold_chunk_ids_json": json.dumps(gold_cids),
                "expected_abstain": expected_abstain,
                "stages_json": json.dumps(stage_payload),
            }
        )

    for idx, q in enumerate(preset_sec):
        fy_filter = q["fiscal_year"] if q["query_type"] != "cross_filing_yoy" else None
        _run_preset(
            f"SEC_{idx:02d}",
            f"SEC 10-K ({q['ticker']})",
            q["question"],
            sec_retriever,
            q["ticker"],
            fy_filter,
            None,
            q["gold_chunk_ids"],
            q["gold_answer_display"],
            False,
        )

    for idx, q in enumerate(preset_finqa):
        _run_preset(
            f"FINQA_{idx:02d}",
            f"FinQA ({q['ticker']})",
            q["question"],
            finqa_test_retriever,
            None,
            None,
            q["doc_id"],
            q["gold_chunk_ids"],
            str(q["answer_raw"] or q["exe_ans"]),
            False,
        )

    for idx, p in enumerate(preset_probes):
        _run_preset(
            f"PROBE_{idx:02d}",
            "Abstention Probe",
            p["question"],
            sec_retriever,
            None,
            None,
            None,
            [],
            "Abstain (Out-of-Scope)",
            True,
        )

    # 3. Build compact cloud chunk slice (~1,500 high-signal SEC + FinQA chunks)
    sec_by_id = {c["chunk_id"]: c for c in sec_chunks}
    fin_by_id = {c["chunk_id"]: c for c in finqa_test_chunks}
    slice_map: dict[str, dict[str, Any]] = {}
    for cid in required_cids:
        if cid in sec_by_id:
            slice_map[cid] = sec_by_id[cid]
        elif cid in fin_by_id:
            slice_map[cid] = fin_by_id[cid]

    # Top up to cloud_slice_chunks evenly across all 30 tickers (table + Item 7/8 chunks)
    target_n = int(serving_cfg["cloud_slice_chunks"])
    for c in sec_chunks:
        if len(slice_map) >= target_n:
            break
        if c["chunk_id"] not in slice_map and (c["chunk_type"] == "table" or "Item 7" in c["section"] or "Item 8" in c["section"]):
            slice_map[c["chunk_id"]] = c

    cloud_chunks = list(slice_map.values())
    cloud_df = pl.DataFrame(
        [
            {
                "chunk_id": c["chunk_id"],
                "corpus": c["corpus"],
                "doc_id": c["doc_id"],
                "ticker": c["ticker"],
                "sector": c["sector"],
                "fiscal_year": int(c["fiscal_year"]),
                "section": c["section"],
                "chunk_type": c["chunk_type"],
                "unit_scale": c["unit_scale"],
                "text": c["text"][:1400],
            }
            for c in cloud_chunks
        ]
    )
    cloud_df.write_parquet(app_data / "cloud_chunks.parquet", compression="zstd")
    pl.DataFrame(preset_rows).write_parquet(app_data / "preset_queries.parquet", compression="zstd")

    # 4. Build pure-NumPy TF-IDF + 128-d SVD dense bundle (zero sklearn required on Cloud)
    texts = [c["text"][:1400] for c in cloud_chunks]
    vec = TfidfVectorizer(
        tokenizer=tokenize_financial,
        lowercase=False,
        token_pattern=None,
        max_features=4500,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_mat = vec.fit_transform(texts)
    n_comp = min(int(serving_cfg["cloud_svd_dim"]), tfidf_mat.shape[1] - 1, tfidf_mat.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    doc_emb = svd.fit_transform(tfidf_mat).astype(np.float32)
    doc_norms = np.linalg.norm(doc_emb, axis=1, keepdims=True)
    doc_emb /= np.maximum(doc_norms, 1e-12)

    # Sort vocabulary terms aligned to column indices
    vocab_items = sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])
    vocab_terms = np.asarray([k for k, _ in vocab_items], dtype=object)
    idf_weights = vec.idf_.astype(np.float32)
    svd_components = svd.components_.T.astype(np.float16)  # (vocab_size, n_comp)

    np.savez_compressed(
        app_data / "cloud_dense_bundle.npz",
        vocab_terms=vocab_terms,
        idf_weights=idf_weights,
        svd_components=svd_components,
        doc_embeddings=doc_emb.astype(np.float16),
    )

    del finqa_test_retriever
    gc.collect()
    return {
        "cloud_slice_chunks": len(cloud_chunks),
        "preset_queries_count": len(preset_rows),
        "cloud_reranker_onnx_mb": round(cloud_onnx_path.stat().st_size / (1024 * 1024), 4),
        "cloud_reranker_onnx_parity_max_diff": round(cloud_onnx_max_diff, 7),
        "cloud_reranker_train_samples": int(len(y_train)),
    }


def run_training_and_evaluation(config_path: Path | None = None) -> dict[str, Any]:
    """Execute end-to-end indexing, dev tuning, unseen holdout evaluation, and cloud export."""
    cfg = load_config(config_path)
    proc_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    app_data = PROJECT_ROOT / "app" / "data"
    app_data.mkdir(parents=True, exist_ok=True)

    paths = ensure_onnx_models(config_path)
    bi_encoder = OnnxBiEncoder(
        paths["bi_int8"],
        paths["bi_tokenizer"],
        max_length=int(cfg["models"]["bi_encoder_max_len"]),
    )
    cross_encoder = OnnxCrossEncoder(
        paths["ce_int8"],
        paths["ce_tokenizer"],
        max_length=int(cfg["models"]["cross_encoder_max_len"]),
    )
    nli_verifier = OnnxNliVerifier(
        paths["nli_onnx"],
        paths["nli_tokenizer"],
        max_length=int(cfg["models"]["nli_max_len"]),
    )

    sec_chunks = pl.read_parquet(proc_dir / "sec_chunks.parquet").to_dicts()
    finqa_chunks = pl.read_parquet(proc_dir / "finqa_chunks.parquet").to_dicts()
    finqa_queries = pl.read_parquet(proc_dir / "finqa_queries.parquet").to_dicts()
    sec_xbrl_queries = pl.read_parquet(proc_dir / "sec_xbrl_queries.parquet").to_dicts()
    abstention_probes = pl.read_parquet(proc_dir / "abstention_probes.parquet").to_dicts()
    audit = load_json_file(PROJECT_ROOT / "reports" / "data_quality_audit.json")

    finqa_dev_chunks = [c for c in finqa_chunks if c["split"] == "dev"]
    finqa_test_chunks = [c for c in finqa_chunks if c["split"] == "test"]
    finqa_dev_queries = [q for q in finqa_queries if q["split"] == "dev"]
    finqa_test_queries = [q for q in finqa_queries if q["split"] == "test"]

    cal_probes = abstention_probes[:20]
    holdout_probes = abstention_probes[20:]

    print("[train] Encoding corpus chunks with BGE-small ONNX INT8...")
    batch_sz = int(cfg["models"]["encode_batch_size"])
    sec_emb = _encode_or_load(
        bi_encoder, [c["text"] for c in sec_chunks], models_dir / "sec_embeddings_fp16.npy", batch_sz
    )
    fin_dev_emb = _encode_or_load(
        bi_encoder, [c["text"] for c in finqa_dev_chunks], models_dir / "finqa_dev_embeddings_fp16.npy", batch_sz
    )
    fin_test_emb = _encode_or_load(
        bi_encoder, [c["text"] for c in finqa_test_chunks], models_dir / "finqa_test_embeddings_fp16.npy", batch_sz
    )

    print("[train] Encoding query suites...")
    fin_dev_q_vecs = bi_encoder.encode_queries([q["question"] for q in finqa_dev_queries], batch_size=batch_sz)
    fin_test_q_vecs = bi_encoder.encode_queries([q["question"] for q in finqa_test_queries], batch_size=batch_sz)
    xbrl_q_vecs = bi_encoder.encode_queries([q["question"] for q in sec_xbrl_queries], batch_size=batch_sz)
    cal_probe_vecs = bi_encoder.encode_queries([q["question"] for q in cal_probes], batch_size=batch_sz)
    hold_probe_vecs = bi_encoder.encode_queries([q["question"] for q in holdout_probes], batch_size=batch_sz)

    finqa_dev_ret = HybridRetriever(finqa_dev_chunks, fin_dev_emb, bi_encoder, cross_encoder)
    best_rrf_k, best_tau, tau_sweep = _tune_rrf_and_threshold(
        finqa_dev_ret, finqa_dev_queries, fin_dev_q_vecs, cal_probes, cal_probe_vecs, cfg
    )
    print(f"[train] Tuned on dev: rrf_k={best_rrf_k}, abstention_threshold={best_tau}")

    # Evaluate FinQA Holdout Test (1,147 queries)
    rerank_pool = int(cfg["retrieval"]["rerank_pool_size"])
    finqa_test_ret = HybridRetriever(finqa_test_chunks, fin_test_emb, bi_encoder, cross_encoder, rrf_k=best_rrf_k)
    stages = ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
    print("[train] Evaluating FinQA test (1,140 queries) page-scoped + corpus-wide...")
    finqa_page_ablation = evaluate_retrieval_suite(
        finqa_test_ret, finqa_test_queries, fin_test_q_vecs, stages, rrf_k=best_rrf_k, rerank_pool=rerank_pool, scoped_by_doc=True
    )
    finqa_corpus_ablation = evaluate_retrieval_suite(
        finqa_test_ret, finqa_test_queries, fin_test_q_vecs, stages, rrf_k=best_rrf_k, rerank_pool=rerank_pool, scoped_by_doc=False
    )
    finqa_stratified = evaluate_stratified_finqa(
        finqa_test_ret, finqa_test_queries, fin_test_q_vecs, rrf_k=best_rrf_k, rerank_pool=rerank_pool
    )
    del finqa_test_ret
    gc.collect()

    # Evaluate SEC EDGAR XBRL Cross-Filing QA + Grounding + Local NLI Faithfulness
    sec_ret = HybridRetriever(sec_chunks, sec_emb, bi_encoder, cross_encoder, rrf_k=best_rrf_k)
    print("[train] Evaluating SEC XBRL QA (ticker-routed & global)...")
    sec_routed_ablation = evaluate_retrieval_suite(
        sec_ret, sec_xbrl_queries, xbrl_q_vecs, stages, rrf_k=best_rrf_k, rerank_pool=rerank_pool, scoped_by_ticker=True
    )
    sec_global_ablation = evaluate_retrieval_suite(
        sec_ret, sec_xbrl_queries, xbrl_q_vecs, stages, rrf_k=best_rrf_k, rerank_pool=rerank_pool, scoped_by_ticker=False
    )
    grounding_eval = evaluate_grounding_and_faithfulness(
        retriever=sec_ret,
        xbrl_queries=sec_xbrl_queries,
        xbrl_vecs=xbrl_q_vecs,
        abstention_probes=holdout_probes,
        probe_vecs=hold_probe_vecs,
        nli_verifier=nli_verifier,
        abstention_threshold=best_tau,
        rrf_k=best_rrf_k,
        rerank_pool=rerank_pool,
    )

    cloud_info = _build_lean_cloud_bundle(
        cfg=cfg,
        sec_chunks=sec_chunks,
        finqa_test_chunks=finqa_test_chunks,
        sec_xbrl_queries=sec_xbrl_queries,
        finqa_test_queries=finqa_test_queries,
        holdout_probes=holdout_probes,
        sec_retriever=sec_ret,
        finqa_dev_retriever=finqa_dev_ret,
        finqa_dev_queries=finqa_dev_queries,
        finqa_dev_vecs=fin_dev_q_vecs,
        bi_encoder=bi_encoder,
        cross_encoder=cross_encoder,
        rrf_k=best_rrf_k,
        abstention_tau=best_tau,
    )

    # Save compact summary tables for Streamlit
    stage_labels = {
        "bm25": "1. Okapi BM25",
        "dense": "2. Dense BGE-small (ONNX INT8)",
        "hybrid_rrf": "3. Hybrid BM25 + Dense (RRF)",
        "hybrid_rerank": "4. Champion: RRF + MiniLM Reranker",
    }
    ablation_rows = []
    for stg in stages:
        fp = finqa_page_ablation[stg]
        fc = finqa_corpus_ablation[stg]
        sr = sec_routed_ablation[stg]
        sg = sec_global_ablation[stg]
        ablation_rows.append(
            {
                "stage_key": stg,
                "stage_label": stage_labels[stg],
                "finqa_page_recall_10": fp["recall_at_10"],
                "finqa_page_mrr_10": fp["mrr_at_10"],
                "finqa_page_ndcg_10": fp["ndcg_at_10"],
                "finqa_corpus_recall_10": fc["recall_at_10"],
                "finqa_corpus_mrr_10": fc["mrr_at_10"],
                "sec_routed_recall_10": sr["recall_at_10"],
                "sec_routed_mrr_10": sr["mrr_at_10"],
                "sec_global_recall_10": sg["recall_at_10"],
                "sec_global_mrr_10": sg["mrr_at_10"],
            }
        )
    pl.DataFrame(ablation_rows).write_parquet(app_data / "ablation_summary.parquet", compression="zstd")
    pl.DataFrame(finqa_stratified).write_parquet(app_data / "finqa_stratified.parquet", compression="zstd")
    pl.DataFrame(tau_sweep).write_parquet(app_data / "abstention_sweep.parquet", compression="zstd")
    pl.DataFrame(audit["sectors"]).write_parquet(app_data / "sector_coverage.parquet", compression="zstd")

    bundle_bytes = sum(p.stat().st_size for p in app_data.rglob("*") if p.is_file())
    bundle_mb = round(bundle_bytes / (1024 * 1024), 3)
    max_mb = float(cfg["serving"]["max_cloud_bundle_mb"])
    assert bundle_mb <= max_mb, f"Cloud bundle {bundle_mb} MB exceeds {max_mb} MB limit!"

    metrics_summary: dict[str, Any] = {
        "data_quality": audit,
        "tuning": {
            "tuned_rrf_k": best_rrf_k,
            "tuned_abstention_threshold": best_tau,
            "abstention_sweep": tau_sweep,
        },
        "retrieval_ablation": {
            "stages": ablation_rows,
            "finqa_page_scoped": finqa_page_ablation,
            "finqa_corpus_wide": finqa_corpus_ablation,
            "finqa_stratified_evidence": finqa_stratified,
            "sec_xbrl_routed": sec_routed_ablation,
            "sec_xbrl_global": sec_global_ablation,
        },
        "grounding_and_faithfulness": grounding_eval,
        "cloud_bundle": {
            **cloud_info,
            "total_bundle_mb": bundle_mb,
            "max_bundle_mb": max_mb,
        },
    }
    save_json_atomic(metrics_summary, PROJECT_ROOT / "reports" / "metrics_summary.json")
    print(f"[train] Finished evaluation & saved metrics_summary.json (cloud bundle: {bundle_mb} MB)")
    return metrics_summary


if __name__ == "__main__":
    run_training_and_evaluation()
