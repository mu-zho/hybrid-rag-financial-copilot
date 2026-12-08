"""Temporal FY prior-to-latest corpus, embedding, vocabulary, and retrieval drift audit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from src.features.chunking import extract_numbers_from_text, tokenize_financial
from src.models.onnx_encoders import OnnxBiEncoder, OnnxCrossEncoder, ensure_onnx_models
from src.models.retrieval import HybridRetriever
from src.utils.config import PROJECT_ROOT, load_config, load_json_file, save_json_atomic


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.maximum(exp_counts / max(1, len(expected)), 1e-5)
    act_pct = np.maximum(act_counts / max(1, len(actual)), 1e-5)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 5)


def run_drift_audit(config_path: Path | None = None) -> dict[str, Any]:
    """Compare prior-FY vs latest-FY SEC 10-K filings across telemetry, vocab, embeddings, and Recall@10."""
    cfg = load_config(config_path)
    proc_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    app_data = PROJECT_ROOT / "app" / "data"
    metrics = load_json_file(PROJECT_ROOT / "reports" / "metrics_summary.json")

    sec_chunks = pl.read_parquet(proc_dir / "sec_chunks.parquet").to_dicts()
    xbrl_queries = pl.read_parquet(proc_dir / "sec_xbrl_queries.parquet").to_dicts()
    sec_emb = np.load(models_dir / "sec_embeddings_fp16.npy").astype(np.float32)

    prior_idx = [i for i, c in enumerate(sec_chunks) if c.get("fy_slot") == "prior_fy"]
    latest_idx = [i for i, c in enumerate(sec_chunks) if c.get("fy_slot") == "latest_fy"]

    def _extract_telemetry(indices: list[int]) -> dict[str, np.ndarray]:
        toks_len, chars_len, num_dens, is_tbl, curr_cnt, pct_cnt, uniq_rat, avg_sent = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for i in indices:
            ch = sec_chunks[i]
            txt = ch["text"]
            toks = tokenize_financial(txt)
            n_tok = max(1, len(toks))
            nums = extract_numbers_from_text(txt)
            sents = [s for s in txt.split(". ") if s.strip()]
            toks_len.append(float(ch["token_count"]))
            chars_len.append(float(ch["char_count"]))
            num_dens.append(len(nums) / n_tok)
            is_tbl.append(1.0 if ch["chunk_type"] == "table" else 0.0)
            curr_cnt.append(float(txt.count("$")))
            pct_cnt.append(float(txt.count("%")))
            uniq_rat.append(len(set(toks)) / n_tok)
            avg_sent.append(n_tok / max(1, len(sents)))
        return {
            "token_count": np.asarray(toks_len, dtype=np.float64),
            "char_count": np.asarray(chars_len, dtype=np.float64),
            "numeric_density": np.asarray(num_dens, dtype=np.float64),
            "table_chunk_indicator": np.asarray(is_tbl, dtype=np.float64),
            "currency_mentions": np.asarray(curr_cnt, dtype=np.float64),
            "percent_mentions": np.asarray(pct_cnt, dtype=np.float64),
            "lexical_diversity": np.asarray(uniq_rat, dtype=np.float64),
            "avg_sentence_tokens": np.asarray(avg_sent, dtype=np.float64),
        }

    tel_prior = _extract_telemetry(prior_idx)
    tel_latest = _extract_telemetry(latest_idx)

    psi_rows: list[dict[str, Any]] = []
    alerts = 0
    for feat in tel_prior:
        psi = _compute_psi(tel_prior[feat], tel_latest[feat])
        ks_stat, ks_p = ks_2samp(tel_prior[feat], tel_latest[feat])
        status = "ALERT" if psi >= 0.25 else ("MONITOR" if psi >= 0.10 else "STABLE")
        if status == "ALERT":
            alerts += 1
        psi_rows.append(
            {
                "feature": feat,
                "prior_mean": round(float(np.mean(tel_prior[feat])), 4),
                "latest_mean": round(float(np.mean(tel_latest[feat])), 4),
                "psi": psi,
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 4),
                "status": status,
            }
        )

    # Top-500 vocabulary Jaccard turnover
    prior_vocab = Counter(t for i in prior_idx for t in tokenize_financial(sec_chunks[i]["text"]) if len(t) > 2)
    latest_vocab = Counter(t for i in latest_idx for t in tokenize_financial(sec_chunks[i]["text"]) if len(t) > 2)
    top_p = {w for w, _ in prior_vocab.most_common(500)}
    top_l = {w for w, _ in latest_vocab.most_common(500)}
    vocab_jaccard = round(len(top_p & top_l) / max(1, len(top_p | top_l)), 4)
    vocab_turnover_pct = round((1.0 - len(top_p & top_l) / 500.0) * 100.0, 2)

    # Sector-level BGE-small embedding centroid cosine drift (prior FY -> latest FY)
    sector_drift_rows: list[dict[str, Any]] = []
    sectors = sorted({c["sector"] for c in sec_chunks})
    for sec in sectors:
        p_ids = [i for i in prior_idx if sec_chunks[i]["sector"] == sec]
        l_ids = [i for i in latest_idx if sec_chunks[i]["sector"] == sec]
        c_p = np.mean(sec_emb[p_ids], axis=0)
        c_l = np.mean(sec_emb[l_ids], axis=0)
        c_p /= max(1e-12, float(np.linalg.norm(c_p)))
        c_l /= max(1e-12, float(np.linalg.norm(c_l)))
        cos_sim = float(np.dot(c_p, c_l))
        sector_drift_rows.append(
            {
                "sector": sec,
                "prior_chunks": len(p_ids),
                "latest_chunks": len(l_ids),
                "centroid_cosine_sim": round(cos_sim, 5),
                "centroid_cosine_dist": round(1.0 - cos_sim, 5),
            }
        )

    # Retrieval Recall@10 stability between prior_fy vs latest_fy SEC XBRL queries
    paths = ensure_onnx_models(config_path)
    bi_int8 = OnnxBiEncoder(paths["bi_int8"], paths["bi_tokenizer"], int(cfg["models"]["bi_encoder_max_len"]))
    ce_int8 = OnnxCrossEncoder(paths["ce_int8"], paths["ce_tokenizer"], int(cfg["models"]["cross_encoder_max_len"]))
    rrf_k = int(metrics["tuning"]["tuned_rrf_k"])
    ret = HybridRetriever(sec_chunks, sec_emb, bi_int8, ce_int8, rrf_k=rrf_k)

    fy_recall: dict[str, float] = {}
    for slot in ["prior_fy", "latest_fy"]:
        sub_q = [q for q in xbrl_queries if q.get("fy_slot") == slot and q.get("query_type") != "cross_filing_yoy"]
        q_vecs = bi_int8.encode_queries([q["question"] for q in sub_q], batch_size=32)
        hits = []
        for idx, q in enumerate(sub_q):
            res = ret.retrieve(
                q["question"],
                stage="hybrid_rerank",
                top_k=10,
                rerank_pool=25,
                rrf_k=rrf_k,
                ticker=q["ticker"],
                fiscal_year=q["fiscal_year"],
                query_vec=q_vecs[idx],
            )
            cids = {r["chunk_id"] for r in res}
            gold = set(q["gold_chunk_ids"])
            hits.append(len(cids & gold) / max(1, len(gold)))
        fy_recall[slot] = round(float(np.mean(hits)) if hits else 0.0, 4)

    pl.DataFrame(psi_rows).write_parquet(app_data / "drift_summary.parquet", compression="zstd")
    pl.DataFrame(sector_drift_rows).write_parquet(app_data / "sector_drift.parquet", compression="zstd")

    drift_out = {
        "prior_chunks": len(prior_idx),
        "latest_chunks": len(latest_idx),
        "psi_alerts": alerts,
        "max_psi": round(max(r["psi"] for r in psi_rows), 5),
        "top500_vocab_jaccard": vocab_jaccard,
        "top500_vocab_turnover_pct": vocab_turnover_pct,
        "prior_fy_recall_10": fy_recall["prior_fy"],
        "latest_fy_recall_10": fy_recall["latest_fy"],
        "feature_psi": psi_rows,
        "sector_embedding_drift": sector_drift_rows,
    }
    metrics["drift_audit"] = drift_out
    bundle_bytes = sum(p.stat().st_size for p in app_data.rglob("*") if p.is_file())
    metrics["cloud_bundle"]["total_bundle_mb"] = round(bundle_bytes / (1024 * 1024), 3)
    save_json_atomic(metrics, PROJECT_ROOT / "reports" / "metrics_summary.json")
    print(f"[drift] Drift audit saved (alerts={alerts}/8, max PSI={drift_out['max_psi']}, vocab turnover={vocab_turnover_pct}%)")
    return drift_out


if __name__ == "__main__":
    run_drift_audit()
