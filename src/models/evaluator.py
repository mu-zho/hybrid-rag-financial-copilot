"""Retrieval, citation grounding, numeric accuracy, NLI faithfulness, and abstention evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.models.grounding import synthesize_grounded_answer
from src.models.onnx_encoders import OnnxNliVerifier
from src.models.retrieval import HybridRetriever


def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & gold_ids)
    return hits / len(gold_ids)


def hit_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    return 1.0 if (set(retrieved_ids[:k]) & gold_ids) else 0.0


def mrr_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int = 10) -> float:
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in gold_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int = 10) -> float:
    if not gold_ids:
        return 0.0
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in gold_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval_suite(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    query_vecs: np.ndarray,
    stages: list[str],
    rrf_k: int = 40,
    rerank_pool: int = 25,
    scoped_by_doc: bool = False,
    scoped_by_ticker: bool = False,
) -> dict[str, dict[str, float]]:
    """Evaluate Recall@5, Recall@10, Hit@10, MRR@10, and NDCG@10 across ablation stages."""
    out: dict[str, dict[str, float]] = {}
    for stage in stages:
        r5_list, r10_list, h10_list, mrr_list, ndcg_list = [], [], [], [], []
        for idx, q in enumerate(queries):
            gold = set(q["gold_chunk_ids"])
            res = retriever.retrieve(
                query=q["question"],
                stage=stage,
                top_k=10,
                pool_k=60,
                rerank_pool=rerank_pool,
                rrf_k=rrf_k,
                ticker=q.get("ticker") if scoped_by_ticker else None,
                fiscal_year=q.get("fiscal_year") if scoped_by_ticker and q.get("query_type") != "cross_filing_yoy" else None,
                doc_id=q.get("doc_id") if scoped_by_doc else None,
                query_vec=query_vecs[idx],
            )
            cids = [r["chunk_id"] for r in res]
            r5_list.append(recall_at_k(cids, gold, 5))
            r10_list.append(recall_at_k(cids, gold, 10))
            h10_list.append(hit_at_k(cids, gold, 10))
            mrr_list.append(mrr_at_k(cids, gold, 10))
            ndcg_list.append(ndcg_at_k(cids, gold, 10))

        out[stage] = {
            "n_queries": len(queries),
            "recall_at_5": round(float(np.mean(r5_list)), 4),
            "recall_at_10": round(float(np.mean(r10_list)), 4),
            "hit_at_10": round(float(np.mean(h10_list)), 4),
            "mrr_at_10": round(float(np.mean(mrr_list)), 4),
            "ndcg_at_10": round(float(np.mean(ndcg_list)), 4),
        }
    return out


def evaluate_stratified_finqa(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    query_vecs: np.ndarray,
    rrf_k: int = 40,
    rerank_pool: int = 25,
) -> list[dict[str, Any]]:
    """Stratify FinQA page-scoped retrieval across table_only, text_only, and hybrid evidence."""
    groups: dict[str, list[int]] = {}
    for i, q in enumerate(queries):
        groups.setdefault(str(q.get("evidence_type", "unknown")), []).append(i)

    rows: list[dict[str, Any]] = []
    for ev_type, idxs in sorted(groups.items()):
        sub_q = [queries[i] for i in idxs]
        sub_v = query_vecs[idxs]
        res = evaluate_retrieval_suite(
            retriever,
            sub_q,
            sub_v,
            stages=["bm25", "dense", "hybrid_rrf", "hybrid_rerank"],
            rrf_k=rrf_k,
            rerank_pool=rerank_pool,
            scoped_by_doc=True,
        )
        rows.append(
            {
                "evidence_type": ev_type,
                "queries": len(sub_q),
                "bm25_recall_10": res["bm25"]["recall_at_10"],
                "dense_recall_10": res["dense"]["recall_at_10"],
                "rrf_recall_10": res["hybrid_rrf"]["recall_at_10"],
                "rerank_recall_10": res["hybrid_rerank"]["recall_at_10"],
                "rerank_mrr_10": res["hybrid_rerank"]["mrr_at_10"],
            }
        )
    return rows


def evaluate_grounding_and_faithfulness(
    retriever: HybridRetriever,
    xbrl_queries: list[dict[str, Any]],
    xbrl_vecs: np.ndarray,
    abstention_probes: list[dict[str, Any]],
    probe_vecs: np.ndarray,
    nli_verifier: OnnxNliVerifier,
    abstention_threshold: float = -1.5,
    rrf_k: int = 40,
    rerank_pool: int = 25,
) -> dict[str, Any]:
    """Evaluate Citation Grounding, Numeric Verification, NLI Faithfulness, and Abstention F1."""
    nli_pairs: list[tuple[str, str]] = []
    cite_precisions: list[float] = []
    cite_recalls: list[float] = []
    span_rates: list[float] = []
    numeric_verified_flags: list[bool] = []
    xbrl_exact_hits: list[float] = []
    answered_count = 0
    false_abstentions = 0

    for idx, q in enumerate(xbrl_queries):
        top_chunks = retriever.retrieve(
            query=q["question"],
            stage="hybrid_rerank",
            top_k=5,
            pool_k=60,
            rerank_pool=rerank_pool,
            rrf_k=rrf_k,
            ticker=q["ticker"],
            fiscal_year=q["fiscal_year"] if q["query_type"] != "cross_filing_yoy" else None,
            query_vec=xbrl_vecs[idx],
        )
        synth = synthesize_grounded_answer(
            question=q["question"],
            chunks=top_chunks,
            abstention_threshold=abstention_threshold,
            explicit_ticker=q["ticker"],
            allow_abstention=True,
        )
        if synth["abstained"]:
            false_abstentions += 1
            continue
        answered_count += 1
        cite_precisions.append(float(synth["citation_precision"]))
        span_rates.append(float(synth["span_grounding_rate"]))
        numeric_verified_flags.append(bool(synth["numeric_verified"]))

        cited_ids = {c["chunk_id"] for c in synth["citations"]}
        gold_ids = set(q["gold_chunk_ids"])
        cite_recalls.append(1.0 if (cited_ids & gold_ids) else 0.0)

        # Check XBRL numeric agreement when calculator extracted a value
        pred_val = synth.get("computed_value")
        gold_m = float(q["gold_answer_millions"])
        if pred_val is not None:
            tol = max(1.5, abs(gold_m) * 0.02)
            xbrl_exact_hits.append(1.0 if abs(float(pred_val) - gold_m) <= tol else 0.0)

        import re

        raw_premise = " ".join(c["snippet"] for c in synth["citations"][:2])
        premise = re.sub(r"\s+", " ", raw_premise.replace("|", " ")).strip()[:420]
        raw_hyp = re.sub(r"\[[A-Za-z0-9_./:-]+\]", "", synth["answer"])
        raw_hyp = raw_hyp.replace("Supporting evidence:", "").replace("|", " ")
        hypothesis = re.sub(r"\s+", " ", raw_hyp).strip()[:420]
        if premise and hypothesis:
            nli_pairs.append((premise, hypothesis))

    nli_scores = nli_verifier.verify_pairs(nli_pairs, batch_size=16) if nli_pairs else []
    nli_faithful = float(np.mean([s["faithful_prob"] for s in nli_scores])) if nli_scores else 0.0
    nli_entail_rate = (
        float(np.mean([1.0 if s["entailment"] >= s["contradiction"] else 0.0 for s in nli_scores]))
        if nli_scores
        else 0.0
    )
    contradiction_rate = (
        float(np.mean([1.0 if s["contradiction"] > 0.5 else 0.0 for s in nli_scores]))
        if nli_scores
        else 0.0
    )

    # Abstention evaluation: Positive class = should_abstain (probes), Negative = answerable XBRL
    tp_abstain = 0
    for idx, p in enumerate(abstention_probes):
        top_chunks = retriever.retrieve(
            query=p["question"],
            stage="hybrid_rerank",
            top_k=5,
            pool_k=60,
            rerank_pool=rerank_pool,
            rrf_k=rrf_k,
            query_vec=probe_vecs[idx],
        )
        synth = synthesize_grounded_answer(
            question=p["question"],
            chunks=top_chunks,
            abstention_threshold=abstention_threshold,
            allow_abstention=True,
        )
        if synth["abstained"]:
            tp_abstain += 1

    fn_abstain = len(abstention_probes) - tp_abstain
    fp_abstain = false_abstentions
    abstain_prec = tp_abstain / max(1, tp_abstain + fp_abstain)
    abstain_rec = tp_abstain / max(1, tp_abstain + fn_abstain)
    abstain_f1 = (
        (2 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec))
        if (abstain_prec + abstain_rec) > 0
        else 0.0
    )

    return {
        "answerable_evaluated": len(xbrl_queries),
        "answered_count": answered_count,
        "false_abstention_rate": round(false_abstentions / max(1, len(xbrl_queries)), 4),
        "citation_precision": round(float(np.mean(cite_precisions)) if cite_precisions else 0.0, 4),
        "citation_recall_gold": round(float(np.mean(cite_recalls)) if cite_recalls else 0.0, 4),
        "span_grounding_rate": round(float(np.mean(span_rates)) if span_rates else 0.0, 4),
        "numeric_verification_rate": round(float(np.mean(numeric_verified_flags)) if numeric_verified_flags else 0.0, 4),
        "xbrl_numeric_match_rate": round(float(np.mean(xbrl_exact_hits)) if xbrl_exact_hits else 0.0, 4),
        "nli_faithful_prob_mean": round(nli_faithful, 4),
        "nli_non_contradiction_rate": round(nli_entail_rate, 4),
        "nli_contradiction_rate": round(contradiction_rate, 4),
        "abstention_probes_total": len(abstention_probes),
        "abstention_true_positives": tp_abstain,
        "abstention_precision": round(abstain_prec, 4),
        "abstention_recall": round(abstain_rec, 4),
        "abstention_f1": round(abstain_f1, 4),
    }
