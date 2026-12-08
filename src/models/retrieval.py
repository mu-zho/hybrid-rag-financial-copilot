"""Shared hybrid retrieval (BM25 + FAISS dense + RRF) and cross-encoder reranking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.features.chunking import tokenize_financial


class BiEncoderProtocol(Protocol):
    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


class CrossEncoderProtocol(Protocol):
    def score_pairs(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray: ...


def rrf_fuse(
    bm25_ranked: list[tuple[int, float]],
    dense_ranked: list[tuple[int, float]],
    rrf_k: int = 40,
) -> list[dict[str, Any]]:
    """Fuse BM25 and dense ranked index lists using Reciprocal Rank Fusion."""
    fused: dict[int, dict[str, Any]] = {}

    for rank_idx, (doc_idx, score) in enumerate(bm25_ranked):
        entry = fused.setdefault(
            doc_idx,
            {
                "idx": doc_idx,
                "bm25_score": 0.0,
                "bm25_rank": 999,
                "dense_sim": 0.0,
                "dense_rank": 999,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_score"] = float(score)
        entry["bm25_rank"] = int(rank_idx)
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx + 1)

    for rank_idx, (doc_idx, sim) in enumerate(dense_ranked):
        entry = fused.setdefault(
            doc_idx,
            {
                "idx": doc_idx,
                "bm25_score": 0.0,
                "bm25_rank": 999,
                "dense_sim": 0.0,
                "dense_rank": 999,
                "rrf_score": 0.0,
            },
        )
        entry["dense_sim"] = float(sim)
        entry["dense_rank"] = int(rank_idx)
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx + 1)

    ordered = sorted(fused.values(), key=lambda x: (-x["rrf_score"], -x["dense_sim"], -x["bm25_score"]))
    return ordered


def build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = "flat",
    hnsw_m: int = 32,
    hnsw_ef_construction: int = 80,
    hnsw_ef_search: int = 64,
    ivf_nlist: int = 64,
    ivf_nprobe: int = 12,
) -> faiss.Index:
    """Build an L2-normalized inner-product FAISS index (FlatIP, HNSWFlat, or IVFFlat)."""
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    dim = emb.shape[1]
    if index_type == "flat":
        idx = faiss.IndexFlatIP(dim)
        idx.add(emb)
        return idx
    if index_type == "hnsw":
        idx = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = hnsw_ef_construction
        idx.hnsw.efSearch = hnsw_ef_search
        idx.add(emb)
        return idx
    if index_type == "ivf":
        nlist = min(ivf_nlist, max(4, emb.shape[0] // 8))
        quantizer = faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        idx.train(emb)
        idx.add(emb)
        idx.nprobe = min(ivf_nprobe, nlist)
        return idx
    raise ValueError(f"Unsupported FAISS index_type: {index_type}")


class HybridRetriever:
    """Four-stage retrieval and reranking engine over normalized corpus chunks."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
        bi_encoder: BiEncoderProtocol | None = None,
        cross_encoder: CrossEncoderProtocol | None = None,
        rrf_k: int = 40,
        faiss_index: faiss.Index | None = None,
    ) -> None:
        self.chunks = chunks
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.bi_encoder = bi_encoder
        self.cross_encoder = cross_encoder
        self.rrf_k = rrf_k
        self.faiss_index = faiss_index or build_faiss_index(self.embeddings, index_type="flat")

        tokenized = [tokenize_financial(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        # Pre-index metadata masks for zero-overhead filtered retrieval
        self._by_ticker: dict[str, list[int]] = {}
        self._by_doc_id: dict[str, list[int]] = {}
        for i, ch in enumerate(chunks):
            tkr = str(ch.get("ticker", "")).upper()
            did = str(ch.get("doc_id", ""))
            self._by_ticker.setdefault(tkr, []).append(i)
            self._by_doc_id.setdefault(did, []).append(i)

    def _allowed_indices(
        self,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        doc_id: str | None = None,
    ) -> np.ndarray | None:
        if doc_id is not None:
            idxs = self._by_doc_id.get(doc_id, [])
            return np.asarray(idxs, dtype=np.int64)
        if ticker is None and fiscal_year is None:
            return None
        if ticker is not None:
            cand = self._by_ticker.get(ticker.upper(), [])
            if fiscal_year is not None:
                cand = [i for i in cand if int(self.chunks[i].get("fiscal_year", 0)) == int(fiscal_year)]
            return np.asarray(cand, dtype=np.int64)
        cand = [i for i, ch in enumerate(self.chunks) if int(ch.get("fiscal_year", 0)) == int(fiscal_year)]
        return np.asarray(cand, dtype=np.int64)

    def search_bm25(
        self,
        query: str,
        top_k: int = 60,
        allowed: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        q_toks = tokenize_financial(query)
        if not q_toks:
            return []
        scores = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)
        if allowed is not None:
            if len(allowed) == 0:
                return []
            sub_scores = scores[allowed]
            order = np.argsort(-sub_scores)[:top_k]
            return [(int(allowed[o]), float(sub_scores[o])) for o in order if sub_scores[o] > 0.0]
        k = min(top_k, len(scores))
        if k == 0:
            return []
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx if scores[i] > 0.0]

    def search_dense(
        self,
        query_vec: np.ndarray,
        top_k: int = 60,
        allowed: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        if allowed is not None:
            if len(allowed) == 0:
                return []
            sims = (self.embeddings[allowed] @ q.T).ravel()
            order = np.argsort(-sims)[:top_k]
            return [(int(allowed[o]), float(sims[o])) for o in order]
        k = min(top_k, len(self.chunks))
        if k == 0:
            return []
        sims, idxs = self.faiss_index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0], strict=True) if i >= 0]

    def retrieve(
        self,
        query: str,
        stage: str = "hybrid_rerank",
        top_k: int = 10,
        pool_k: int = 60,
        rerank_pool: int = 25,
        rrf_k: int | None = None,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        doc_id: str | None = None,
        query_vec: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Execute one of: 'bm25', 'dense', 'hybrid_rrf', or 'hybrid_rerank'."""
        allowed = self._allowed_indices(ticker=ticker, fiscal_year=fiscal_year, doc_id=doc_id)
        if allowed is not None and len(allowed) == 0:
            return []

        bm25_res: list[tuple[int, float]] = []
        dense_res: list[tuple[int, float]] = []

        if stage in {"bm25", "hybrid_rrf", "hybrid_rerank"}:
            bm25_res = self.search_bm25(query, top_k=pool_k, allowed=allowed)

        if stage in {"dense", "hybrid_rrf", "hybrid_rerank"}:
            if query_vec is None:
                if self.bi_encoder is None:
                    raise ValueError("bi_encoder is required when query_vec is not precomputed")
                query_vec = self.bi_encoder.encode_queries([query])[0]
            dense_res = self.search_dense(query_vec, top_k=pool_k, allowed=allowed)

        if stage == "bm25":
            results = []
            for r_idx, (doc_idx, sc) in enumerate(bm25_res[:top_k]):
                row = dict(self.chunks[doc_idx])
                row.update({"score": sc, "rerank_score": sc, "bm25_rank": r_idx, "dense_rank": 999, "rrf_score": 0.0})
                results.append(row)
            return results

        if stage == "dense":
            results = []
            for r_idx, (doc_idx, sim) in enumerate(dense_res[:top_k]):
                row = dict(self.chunks[doc_idx])
                row.update({"score": sim, "rerank_score": sim, "bm25_rank": 999, "dense_rank": r_idx, "rrf_score": 0.0})
                results.append(row)
            return results

        fused = rrf_fuse(bm25_res, dense_res, rrf_k=rrf_k or self.rrf_k)
        if stage == "hybrid_rrf" or self.cross_encoder is None:
            results = []
            for item in fused[:top_k]:
                row = dict(self.chunks[item["idx"]])
                row.update(
                    {
                        "score": item["rrf_score"],
                        "rerank_score": item["rrf_score"],
                        "bm25_score": item["bm25_score"],
                        "bm25_rank": item["bm25_rank"],
                        "dense_sim": item["dense_sim"],
                        "dense_rank": item["dense_rank"],
                        "rrf_score": item["rrf_score"],
                    }
                )
                results.append(row)
            return results

        # Stage 4: Cross-Encoder Reranker over top-N RRF pool
        pool = fused[:rerank_pool]
        if not pool:
            return []
        pairs = [(query, self.chunks[item["idx"]]["text"]) for item in pool]
        ce_scores = self.cross_encoder.score_pairs(pairs)
        reranked: list[dict[str, Any]] = []
        for item, ce_sc in zip(pool, ce_scores, strict=True):
            row = dict(self.chunks[item["idx"]])
            row.update(
                {
                    "score": float(ce_sc),
                    "rerank_score": float(ce_sc),
                    "bm25_score": item["bm25_score"],
                    "bm25_rank": item["bm25_rank"],
                    "dense_sim": item["dense_sim"],
                    "dense_rank": item["dense_rank"],
                    "rrf_score": item["rrf_score"],
                }
            )
            reranked.append(row)
        reranked.sort(key=lambda x: (-x["rerank_score"], -x["rrf_score"]))
        return reranked[:top_k]
