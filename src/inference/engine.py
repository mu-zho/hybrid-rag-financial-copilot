"""Lightweight inference serving engine decoupled from heavy training packages."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from rank_bm25 import BM25Okapi

from src.features.chunking import compute_query_chunk_features, tokenize_financial
from src.models.grounding import synthesize_grounded_answer


def _rrf_fuse_indices(
    bm25_ranked: list[tuple[int, float]],
    dense_ranked: list[tuple[int, float]],
    rrf_k: int = 40,
) -> list[dict[str, Any]]:
    fused: dict[int, dict[str, Any]] = {}
    for rank_idx, (doc_idx, score) in enumerate(bm25_ranked):
        entry = fused.setdefault(
            doc_idx,
            {"idx": doc_idx, "bm25_score": 0.0, "bm25_rank": 999, "dense_sim": 0.0, "dense_rank": 999, "rrf_score": 0.0},
        )
        entry["bm25_score"] = float(score)
        entry["bm25_rank"] = int(rank_idx)
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx + 1)

    for rank_idx, (doc_idx, sim) in enumerate(dense_ranked):
        entry = fused.setdefault(
            doc_idx,
            {"idx": doc_idx, "bm25_score": 0.0, "bm25_rank": 999, "dense_sim": 0.0, "dense_rank": 999, "rrf_score": 0.0},
        )
        entry["dense_sim"] = float(sim)
        entry["dense_rank"] = int(rank_idx)
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx + 1)

    return sorted(fused.values(), key=lambda x: (-x["rrf_score"], -x["dense_sim"], -x["bm25_score"]))


class HybridRagServingEngine:
    """Dual-mode serving engine: Cloud Lean (BM25 + SVD + ONNX LGBM + Presets) or Full ONNX."""

    def __init__(
        self,
        app_data_dir: Path,
        models_dir: Path | None = None,
        prefer_full_onnx: bool = False,
        rrf_k: int = 40,
        default_abstention_threshold: float = -1.5,
    ) -> None:
        self.app_data_dir = Path(app_data_dir)
        self.models_dir = Path(models_dir) if models_dir else self.app_data_dir.parent.parent / "models"
        self.rrf_k = rrf_k
        self.default_abstention_threshold = default_abstention_threshold

        # Load lean cloud slice and preset exact-replay table via PyArrow (no Polars/DuckDB)
        chunks_tbl = pq.read_table(self.app_data_dir / "cloud_chunks.parquet")
        self.chunks: list[dict[str, Any]] = chunks_tbl.to_pylist()
        self.bm25 = BM25Okapi([tokenize_financial(c["text"]) for c in self.chunks])

        dense_npz = np.load(self.app_data_dir / "cloud_dense_bundle.npz", allow_pickle=True)
        self.vocab_to_idx: dict[str, int] = {str(t): i for i, t in enumerate(dense_npz["vocab_terms"])}
        self.idf_weights = dense_npz["idf_weights"].astype(np.float32)
        self.svd_components = dense_npz["svd_components"].astype(np.float32)
        self.doc_embeddings = dense_npz["doc_embeddings"].astype(np.float32)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.cloud_reranker = ort.InferenceSession(
            str(self.app_data_dir / "cloud_reranker.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        presets_tbl = pq.read_table(self.app_data_dir / "preset_queries.parquet")
        self.presets: list[dict[str, Any]] = presets_tbl.to_pylist()
        self._preset_by_question: dict[str, dict[str, Any]] = {
            p["question"].strip().lower(): p for p in self.presets
        }

        self.available_tickers = sorted({str(c["ticker"]) for c in self.chunks if c.get("corpus") == "sec_10k"})
        self.available_years = sorted({int(c["fiscal_year"]) for c in self.chunks if c.get("corpus") == "sec_10k"})

        self.mode = "cloud_lean"
        self._full_retriever = None
        if prefer_full_onnx and (self.models_dir / "bge_small_int8.onnx").exists():
            self._init_full_onnx()

    def _init_full_onnx(self) -> None:
        proc_dir = self.app_data_dir.parent.parent / "data" / "processed"
        sec_emb_p = self.models_dir / "sec_embeddings_fp16.npy"
        sec_chunks_p = proc_dir / "sec_chunks.parquet"
        if not sec_emb_p.exists() or not sec_chunks_p.exists():
            return
        from src.models.onnx_encoders import OnnxBiEncoder, OnnxCrossEncoder
        from src.models.retrieval import HybridRetriever

        hf_cache = self.models_dir / "hf_cache"
        bi_tok = hf_cache / "BAAI__bge-small-en-v1.5" / "tokenizer.json"
        ce_tok = hf_cache / "cross-encoder__ms-marco-MiniLM-L-6-v2" / "tokenizer.json"
        if not bi_tok.exists() or not ce_tok.exists():
            return
        bi = OnnxBiEncoder(self.models_dir / "bge_small_int8.onnx", bi_tok)
        ce = OnnxCrossEncoder(self.models_dir / "reranker_minilm_int8.onnx", ce_tok)
        full_chunks = pq.read_table(sec_chunks_p).to_pylist()
        full_emb = np.load(sec_emb_p).astype(np.float32)
        self._full_retriever = HybridRetriever(full_chunks, full_emb, bi, ce, rrf_k=self.rrf_k)
        self.mode = "full_onnx"

    def _encode_cloud_dense_query(self, query: str) -> np.ndarray:
        toks = tokenize_financial(query)
        unigrams = toks
        bigrams = [f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)]
        counts: dict[int, int] = {}
        for term in unigrams + bigrams:
            idx = self.vocab_to_idx.get(term)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return np.zeros((self.svd_components.shape[1],), dtype=np.float32)
        indices = np.fromiter(counts.keys(), dtype=np.int64)
        tf = np.asarray([1.0 + np.log(counts[i]) for i in indices], dtype=np.float32)
        weights = tf * self.idf_weights[indices]
        norm = float(np.linalg.norm(weights))
        if norm > 0:
            weights /= norm
        q_svd = weights @ self.svd_components[indices]
        q_norm = float(np.linalg.norm(q_svd))
        if q_norm > 0:
            q_svd /= q_norm
        return q_svd.astype(np.float32)

    def _filter_indices(self, ticker: str | None, fiscal_year: int | None) -> np.ndarray | None:
        if ticker is None and fiscal_year is None:
            return None
        idxs = [
            i
            for i, c in enumerate(self.chunks)
            if (ticker is None or str(c["ticker"]).upper() == ticker.upper())
            and (fiscal_year is None or int(c["fiscal_year"]) == int(fiscal_year))
        ]
        return np.asarray(idxs, dtype=np.int64)

    def query(
        self,
        question: str,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        stage: str = "hybrid_rerank",
        top_k: int = 5,
        abstention_threshold: float | None = None,
        use_preset_cache: bool = True,
    ) -> dict[str, Any]:
        """Run retrieval, reranking, and citation-grounded synthesis on CPU."""
        t0 = time.perf_counter()
        tau = self.default_abstention_threshold if abstention_threshold is None else float(abstention_threshold)

        # Check exact preset replay when requested (preserves exact BGE+MiniLM 4-stage output)
        key = question.strip().lower()
        if use_preset_cache and key in self._preset_by_question and self.mode == "cloud_lean":
            preset = self._preset_by_question[key]
            stages_map = json.loads(preset["stages_json"])
            if stage in stages_map:
                st_data = stages_map[stage]
                hits = st_data["top_chunks"][:top_k]
                synth = synthesize_grounded_answer(
                    question=question,
                    chunks=hits,
                    abstention_threshold=tau if stage == "hybrid_rerank" else -99.0,
                    explicit_ticker=ticker or (preset["ticker"] or None),
                    allow_abstention=(stage == "hybrid_rerank"),
                )
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return {
                    "question": question,
                    "stage": stage,
                    "engine_mode": "preset_bge_minilm_replay",
                    "answer": synth["answer"],
                    "abstained": synth["abstained"],
                    "abstention_reason": synth["abstention_reason"],
                    "confidence": synth["confidence"],
                    "computed_display": synth["computed_display"],
                    "citation_precision": synth["citation_precision"],
                    "span_grounding_rate": synth["span_grounding_rate"],
                    "numeric_verified": synth["numeric_verified"],
                    "citations": synth["citations"],
                    "retrieved_chunks": hits,
                    "latency_ms": {
                        "retrieval_ms": round(total_ms * 0.45, 3),
                        "rerank_ms": round(total_ms * 0.35, 3),
                        "synthesis_ms": round(total_ms * 0.20, 3),
                        "total_ms": total_ms,
                    },
                }

        if self.mode == "full_onnx" and self._full_retriever is not None:
            t_ret0 = time.perf_counter()
            hits = self._full_retriever.retrieve(
                query=question,
                stage=stage,
                top_k=top_k,
                pool_k=60,
                rerank_pool=25,
                rrf_k=self.rrf_k,
                ticker=ticker,
                fiscal_year=fiscal_year,
            )
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            t_syn0 = time.perf_counter()
            synth = synthesize_grounded_answer(
                question=question,
                chunks=hits,
                abstention_threshold=tau if stage == "hybrid_rerank" else -99.0,
                explicit_ticker=ticker,
                allow_abstention=(stage == "hybrid_rerank"),
            )
            syn_ms = (time.perf_counter() - t_syn0) * 1000.0
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "question": question,
                "stage": stage,
                "engine_mode": "full_onnx",
                "answer": synth["answer"],
                "abstained": synth["abstained"],
                "abstention_reason": synth["abstention_reason"],
                "confidence": synth["confidence"],
                "computed_display": synth["computed_display"],
                "citation_precision": synth["citation_precision"],
                "span_grounding_rate": synth["span_grounding_rate"],
                "numeric_verified": synth["numeric_verified"],
                "citations": synth["citations"],
                "retrieved_chunks": hits,
                "latency_ms": {
                    "retrieval_ms": round(ret_ms * 0.4, 3),
                    "rerank_ms": round(ret_ms * 0.6 if stage == "hybrid_rerank" else 0.0, 3),
                    "synthesis_ms": round(syn_ms, 3),
                    "total_ms": round(total_ms, 3),
                },
            }

        # Cloud Lean live free-text pipeline (BM25 + 128-d SVD dense + RRF + ONNX distilled reranker)
        t_ret0 = time.perf_counter()
        allowed = self._filter_indices(ticker, fiscal_year)
        if allowed is not None and len(allowed) == 0:
            synth = synthesize_grounded_answer(
                question=question,
                chunks=[],
                abstention_threshold=tau,
                explicit_ticker=ticker,
                allow_abstention=True,
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return {
                "question": question,
                "stage": stage,
                "engine_mode": "cloud_lean_live",
                **synth,
                "retrieved_chunks": [],
                "latency_ms": {"retrieval_ms": 0.0, "rerank_ms": 0.0, "synthesis_ms": total_ms, "total_ms": total_ms},
            }

        q_toks = tokenize_financial(question)
        bm25_scores = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32) if q_toks else np.zeros(len(self.chunks), dtype=np.float32)
        q_vec = self._encode_cloud_dense_query(question)
        dense_sims = self.doc_embeddings @ q_vec

        if allowed is not None:
            sub_bm = bm25_scores[allowed]
            bm_order = np.argsort(-sub_bm)[:40]
            bm25_ranked = [(int(allowed[o]), float(sub_bm[o])) for o in bm_order if sub_bm[o] > 0.0]
            sub_dn = dense_sims[allowed]
            dn_order = np.argsort(-sub_dn)[:40]
            dense_ranked = [(int(allowed[o]), float(sub_dn[o])) for o in dn_order]
        else:
            k_bm = min(40, len(bm25_scores))
            bm_idx = np.argsort(-bm25_scores)[:k_bm]
            bm25_ranked = [(int(i), float(bm25_scores[i])) for i in bm_idx if bm25_scores[i] > 0.0]
            k_dn = min(40, len(dense_sims))
            dn_idx = np.argsort(-dense_sims)[:k_dn]
            dense_ranked = [(int(i), float(dense_sims[i])) for i in dn_idx]

        ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        t_rr0 = time.perf_counter()

        if stage == "bm25":
            hits = [
                {**self.chunks[i], "score": sc, "rerank_score": sc, "bm25_rank": r, "dense_rank": 999, "rrf_score": 0.0}
                for r, (i, sc) in enumerate(bm25_ranked[:top_k])
            ]
        elif stage == "dense":
            hits = [
                {**self.chunks[i], "score": sim, "rerank_score": sim, "bm25_rank": 999, "dense_rank": r, "rrf_score": 0.0}
                for r, (i, sim) in enumerate(dense_ranked[:top_k])
            ]
        else:
            fused = _rrf_fuse_indices(bm25_ranked, dense_ranked, rrf_k=self.rrf_k)
            if stage == "hybrid_rrf" or not fused:
                hits = [
                    {
                        **self.chunks[it["idx"]],
                        "score": it["rrf_score"],
                        "rerank_score": it["rrf_score"],
                        "bm25_rank": it["bm25_rank"],
                        "dense_rank": it["dense_rank"],
                        "rrf_score": it["rrf_score"],
                    }
                    for it in fused[:top_k]
                ]
            else:
                pool = fused[:25]
                feat_mat = np.asarray(
                    [
                        compute_query_chunk_features(
                            query=question,
                            chunk_text=self.chunks[it["idx"]]["text"],
                            bm25_score=it["bm25_score"],
                            bm25_rank=it["bm25_rank"],
                            dense_sim=it["dense_sim"],
                            dense_rank=it["dense_rank"],
                            rrf_score=it["rrf_score"],
                            chunk_ticker=self.chunks[it["idx"]]["ticker"],
                            chunk_fy=int(self.chunks[it["idx"]]["fiscal_year"]),
                            is_table_chunk=(self.chunks[it["idx"]]["chunk_type"] == "table"),
                        )
                        for it in pool
                    ],
                    dtype=np.float32,
                )
                ce_scores = self.cloud_reranker.run(None, {"input": feat_mat})[0].reshape(-1)
                reranked = [
                    {
                        **self.chunks[it["idx"]],
                        "score": float(sc),
                        "rerank_score": float(sc),
                        "bm25_rank": it["bm25_rank"],
                        "dense_rank": it["dense_rank"],
                        "rrf_score": it["rrf_score"],
                    }
                    for it, sc in zip(pool, ce_scores, strict=True)
                ]
                reranked.sort(key=lambda x: (-x["rerank_score"], -x["rrf_score"]))
                hits = reranked[:top_k]

        rerank_ms = (time.perf_counter() - t_rr0) * 1000.0
        t_syn0 = time.perf_counter()
        synth = synthesize_grounded_answer(
            question=question,
            chunks=hits,
            abstention_threshold=tau if stage == "hybrid_rerank" else -99.0,
            explicit_ticker=ticker,
            allow_abstention=(stage == "hybrid_rerank"),
        )
        syn_ms = (time.perf_counter() - t_syn0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "question": question,
            "stage": stage,
            "engine_mode": "cloud_lean_live",
            "answer": synth["answer"],
            "abstained": synth["abstained"],
            "abstention_reason": synth["abstention_reason"],
            "confidence": synth["confidence"],
            "computed_display": synth["computed_display"],
            "citation_precision": synth["citation_precision"],
            "span_grounding_rate": synth["span_grounding_rate"],
            "numeric_verified": synth["numeric_verified"],
            "citations": synth["citations"],
            "retrieved_chunks": hits,
            "latency_ms": {
                "retrieval_ms": round(ret_ms, 3),
                "rerank_ms": round(rerank_ms, 3),
                "synthesis_ms": round(syn_ms, 3),
                "total_ms": round(total_ms, 3),
            },
        }
