"""Publication-grade Matplotlib figures driven 100% by reports/metrics_summary.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from src.utils.config import PROJECT_ROOT, load_json_file

matplotlib.use("Agg")

C_BLUE = "#0969DA"
C_GREEN = "#1A7F37"
C_ORANGE = "#D97706"
C_RED = "#CF222E"
C_SLATE = "#57606A"
C_DARK = "#1F2328"
C_GRID = "#EAECEF"
C_BORDER = "#D0D7DE"


def _fmt_k(x: float, _pos: int | None = None) -> str:
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        val = x / 1_000.0
        return f"{val:.0f}k" if abs(val - round(val)) < 1e-6 else f"{val:.1f}k"
    return f"{x:.0f}"


def _fmt_pct(x: float, _pos: int | None = None) -> str:
    return f"{x * 100:.0f}%" if x <= 1.05 else f"{x:.0f}%"


def _fmt_ms(x: float, _pos: int | None = None) -> str:
    return f"{x:.0f}ms" if x >= 10 or x == 0 else f"{x:.1f}ms"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_BORDER)
    ax.spines["bottom"].set_color(C_BORDER)
    ax.tick_params(colors=C_DARK, labelsize=9.5)
    ax.grid(axis="y", color=C_GRID, linestyle="-", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def _build_ablation_pareto(metrics: dict[str, Any], out_dir: Path) -> Path:
    stages = metrics["retrieval_ablation"]["stages"]
    e2e = {r["stage_key"]: r for r in metrics["benchmarking"]["e2e_stages"]}
    cloud_sla = float(metrics["benchmarking"]["offline_online_parity"]["sla_cloud_target_ms"])
    cloud_row = e2e["cloud_lean_live"]

    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax)
    ax.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.8, alpha=0.9)
    ax.set_xscale("log")

    short_names = {
        "bm25": "1. Okapi BM25",
        "dense": "2. Dense BGE-small",
        "hybrid_rrf": "3. Hybrid RRF",
        "hybrid_rerank": "4. RRF + MiniLM INT8",
    }
    colors = [C_SLATE, C_ORANGE, C_BLUE, C_GREEN]
    offsets = [
        (1.18, -1.6),   # bm25
        (0.56, 1.3),    # dense (left of 25ms SLA line)
        (1.18, 0.8),    # hybrid_rrf
        (0.28, -2.5),   # hybrid_rerank (left of point)
    ]

    xs = [float(e2e[s["stage_key"]]["p95_ms"]) for s in stages]
    ys = [float(s["finqa_corpus_mrr_10"]) * 100.0 for s in stages]

    ax.plot(xs, ys, color=C_BORDER, linewidth=1.6, linestyle="--", zorder=1)
    for x, y, stg, col, (mx, dy) in zip(xs, ys, stages, colors, offsets, strict=True):
        sz = 180 if stg["stage_key"] == "hybrid_rerank" else 115
        ax.scatter(x, y, s=sz, color=col, edgecolor="#FFFFFF", linewidth=1.4, zorder=3)
        ax.annotate(
            f"{short_names[stg['stage_key']]}\n({y:.1f}% MRR, {x:.0f}ms)",
            xy=(x, y),
            xytext=(x * mx, y + dy),
            fontsize=8.8,
            fontweight="bold" if stg["stage_key"] == "hybrid_rerank" else "normal",
            color=col,
        )

    ax.axvline(cloud_sla, color=C_RED, linestyle=":", linewidth=1.4, label=f"Cloud SLA Cap ({cloud_sla:.0f} ms)")
    ax.scatter(
        [float(cloud_row["p95_ms"])],
        [float(ys[2])],
        s=140,
        marker="D",
        color=C_BLUE,
        edgecolor="#FFFFFF",
        linewidth=1.2,
        zorder=4,
        label=f"Cloud Lean ONNX ({cloud_row['p95_ms']:.1f} ms)",
    )

    ax.set_xlim(5.2, 2600)
    ax.set_ylim(max(35.0, min(ys) - 4.0), min(60.0, max(ys) + 4.5))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_ms))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("CPU p95 Latency (ms, log scale)", fontsize=10.5, color=C_DARK, labelpad=6)
    ax.set_ylabel("FinQA Corpus-Wide MRR@10 (%)", fontsize=10.5, color=C_DARK, labelpad=6)
    ax.set_title("Retrieval Quality vs CPU Latency Pareto Frontier", fontsize=12.0, fontweight="bold", color=C_DARK, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=8.8)

    out = out_dir / "ablation_quality_pareto.png"
    fig.tight_layout()
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def _build_grounding_funnel(metrics: dict[str, Any], out_dir: Path) -> Path:
    gf = metrics["grounding_and_faithfulness"]
    items = [
        ("Citation Precision", float(gf["citation_precision"]) * 100.0, C_GREEN),
        ("Span Grounding Rate", float(gf["span_grounding_rate"]) * 100.0, C_GREEN),
        ("Numeric Verification", float(gf["numeric_verification_rate"]) * 100.0, C_BLUE),
        ("NLI Non-Contradiction", float(gf["nli_non_contradiction_rate"]) * 100.0, C_BLUE),
        ("NLI Mean Faithful Prob", float(gf["nli_faithful_prob_mean"]) * 100.0, C_BLUE),
        ("Abstention Gate F1", float(gf["abstention_f1"]) * 100.0, C_ORANGE),
        ("Gold Citation Recall", float(gf["citation_recall_gold"]) * 100.0, C_SLATE),
    ]
    items.reverse()

    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax)
    ax.grid(axis="x", color=C_GRID, linestyle="-", linewidth=0.8)
    ax.grid(axis="y", visible=False)

    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    y_pos = np.arange(len(labels))

    bars = ax.barh(y_pos, vals, height=0.56, color=cols, alpha=0.9)
    for bar, v in zip(bars, vals, strict=True):
        ax.text(v + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold", color=C_DARK)

    ax.set_yticks(y_pos, labels=labels, fontsize=9.8)
    ax.set_xlim(0, 114)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Verified Rate on SEC XBRL & Abstention Holdout (%)", fontsize=10.5, color=C_DARK, labelpad=6)
    ax.set_title("Citation Grounding, NLI Faithfulness & Abstention Gate", fontsize=12.0, fontweight="bold", color=C_DARK, pad=10)

    out = out_dir / "grounding_faithfulness_funnel.png"
    fig.tight_layout()
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def _build_corpus_coverage(metrics: dict[str, Any], out_dir: Path) -> Path:
    dq = metrics["data_quality"]
    sectors = dq["sectors"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax1)
    _style_ax(ax2)

    sec_names = [s["sector"].replace("_", " / ") for s in sectors]
    sec_chunks = [int(s["chunks"]) for s in sectors]
    sec_mb = [float(s["raw_html_mb"]) for s in sectors]
    y_pos = np.arange(len(sec_names))

    ax1.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax1.grid(axis="y", visible=False)
    bars = ax1.barh(y_pos, sec_chunks, height=0.56, color=C_BLUE, alpha=0.88)
    for b, ch, mb in zip(bars, sec_chunks, sec_mb, strict=True):
        ax1.text(ch + 70, b.get_y() + b.get_height() / 2.0, f"{ch:,} ({mb:.1f} MB)", va="center", fontsize=9.5, color=C_DARK)
    ax1.set_yticks(y_pos, labels=sec_names, fontsize=9.8)
    ax1.set_xlim(0, max(sec_chunks) * 1.32)
    ax1.xaxis.set_major_formatter(FuncFormatter(_fmt_k))
    ax1.set_xlabel("Indexed SEC 10-K Chunks (10 Filings / Sector)", fontsize=10.2, color=C_DARK)
    ax1.set_title("S&P 500 SEC 10-K Coverage Across 6 Sectors (60 Filings)", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)

    # Right panel: Corpus & Benchmark Query Breakdown
    categories = ["SEC Table\nChunks", "SEC Text\nChunks", "FinQA Dev\nChunks", "FinQA Test\nChunks", "FinQA Test\nQueries", "SEC XBRL\nQA + Probes"]
    counts = [
        int(dq["sec_10k"]["table_chunks"]),
        int(dq["sec_10k"]["text_chunks"]),
        int(dq["finqa"]["total_chunks"] * (dq["finqa"]["dev_queries"] / max(1, dq["finqa"]["dev_queries"] + dq["finqa"]["test_queries"]))),
        int(dq["finqa"]["total_chunks"] * (dq["finqa"]["test_queries"] / max(1, dq["finqa"]["dev_queries"] + dq["finqa"]["test_queries"]))),
        int(dq["finqa"]["test_queries"]),
        int(dq["sec_xbrl_qa"]["total_queries"] + dq["abstention_probes"]["total_queries"]),
    ]
    bar_cols = [C_BLUE, C_BLUE, C_SLATE, C_SLATE, C_GREEN, C_ORANGE]
    x_pos = np.arange(len(categories))
    b2 = ax2.bar(x_pos, counts, width=0.56, color=bar_cols, alpha=0.9)
    for b, cnt in zip(b2, counts, strict=True):
        lbl = f"{cnt / 1000:.1f}k" if cnt >= 1000 else f"{cnt}"
        ax2.text(b.get_x() + b.get_width() / 2.0, cnt + max(counts) * 0.02, lbl, ha="center", fontsize=9.5, fontweight="bold", color=C_DARK)
    ax2.set_xticks(x_pos, labels=categories, fontsize=9.5)
    ax2.set_ylim(0, max(counts) * 1.16)
    ax2.yaxis.set_major_formatter(FuncFormatter(_fmt_k))
    ax2.set_ylabel("Count (Chunks / Verified Queries)", fontsize=10.2, color=C_DARK)
    ax2.set_title("Dual-Corpus Chunks & Unseen Evaluation Suite Scale", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)

    out = out_dir / "corpus_sec_finqa_coverage.png"
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def _build_retrieval_faiss(metrics: dict[str, Any], out_dir: Path) -> Path:
    stages = metrics["retrieval_ablation"]["stages"]
    faiss_rows = metrics["benchmarking"]["faiss_ann"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax1)
    _style_ax(ax2)

    short_labels = ["BM25", "Dense BGE", "Hybrid RRF", "RRF + Rerank"]
    x = np.arange(len(stages))
    w = 0.25
    r_page = [s["finqa_page_recall_10"] * 100.0 for s in stages]
    r_corp = [s["finqa_corpus_recall_10"] * 100.0 for s in stages]
    r_sec = [s["sec_global_recall_10"] * 100.0 for s in stages]

    b1 = ax1.bar(x - w, r_page, width=w, color=C_GREEN, label="FinQA Page-Scoped")
    b2 = ax1.bar(x, r_corp, width=w, color=C_BLUE, label="FinQA Corpus-Wide")
    b3 = ax1.bar(x + w, r_sec, width=w, color=C_ORANGE, label="SEC Global (60 Filings)")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.0f}%", ha="center", fontsize=8.5, color=C_DARK)

    ax1.set_xticks(x, labels=short_labels, fontsize=9.8)
    ax1.set_ylim(0, 114)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.set_ylabel("Recall@10 (%)", fontsize=10.2, color=C_DARK)
    ax1.set_title("4-Stage Retrieval Ablation Across Benchmarks", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=9.0)

    # Right panel: FAISS ANN Index Recall@10 vs p95 Latency
    f_labels = [r["index_type"].split(" (")[0] for r in faiss_rows]
    f_rec = [float(r["recall_at_10_vs_exact"]) * 100.0 for r in faiss_rows]
    f_p95 = [float(r["p95_ms"]) for r in faiss_rows]
    f_qps = [float(r["qps"]) for r in faiss_rows]

    xf = np.arange(len(f_labels))
    bars_f = ax2.bar(xf, f_rec, width=0.45, color=[C_SLATE, C_BLUE, C_GREEN], alpha=0.88, label="Recall@10 vs Exact (%)")
    for b, rec, p95, qps in zip(bars_f, f_rec, f_p95, f_qps, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            rec + 1.5,
            f"{rec:.1f}%\n({p95:.2f}ms | {qps:,.0f} QPS)",
            ha="center",
            fontsize=9.2,
            fontweight="bold",
            color=C_DARK,
        )
    ax2.set_xticks(xf, labels=f_labels, fontsize=9.8)
    ax2.set_ylim(0, 116)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax2.set_ylabel("Exact Top-10 Recall Preservation (%)", fontsize=10.2, color=C_DARK)
    ax2.set_title(f"FAISS Vector Index Recall & Latency Trade-Off ({faiss_rows[0]['vectors']:,} Vectors)", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)

    out = out_dir / "retrieval_faiss_ann_benchmark.png"
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def _build_reranker_abstention(metrics: dict[str, Any], out_dir: Path) -> Path:
    strat = metrics["retrieval_ablation"]["finqa_stratified_evidence"]
    sweep = metrics["tuning"]["abstention_sweep"]
    best_tau = float(metrics["tuning"]["tuned_abstention_threshold"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax1)
    _style_ax(ax2)

    ev_names = [r["evidence_type"].replace("_", " ").title() for r in strat]
    x = np.arange(len(ev_names))
    w = 0.25
    b_bm = ax1.bar(x - w, [r["bm25_recall_10"] * 100 for r in strat], width=w, color=C_SLATE, label="BM25")
    b_dn = ax1.bar(x, [r["dense_recall_10"] * 100 for r in strat], width=w, color=C_ORANGE, label="Dense BGE")
    b_rr = ax1.bar(x + w, [r["rerank_recall_10"] * 100 for r in strat], width=w, color=C_GREEN, label="RRF + MiniLM")
    for bars in (b_bm, b_dn, b_rr):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.0f}%", ha="center", fontsize=8.8, color=C_DARK)
    ax1.set_xticks(x, labels=ev_names, fontsize=9.8)
    ax1.set_ylim(0, 112)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax1.set_ylabel("FinQA Page-Scoped Recall@10 (%)", fontsize=10.2, color=C_DARK)
    ax1.set_title("Retrieval Recall by FinQA Evidence Modality", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=9.0)

    # Right panel: Abstention threshold sensitivity
    taus = [float(r["threshold"]) for r in sweep]
    f1s = [float(r["abstention_f1"]) * 100.0 for r in sweep]
    recs = [float(r["abstention_recall"]) * 100.0 for r in sweep]
    fps = [float(r["false_abstention_rate"]) * 100.0 for r in sweep]

    ax2.plot(taus, f1s, marker="o", linewidth=2.2, color=C_GREEN, label="Abstention F1")
    ax2.plot(taus, recs, marker="s", linewidth=1.8, linestyle="--", color=C_BLUE, label="Abstention Recall")
    ax2.plot(taus, fps, marker="^", linewidth=1.8, linestyle=":", color=C_RED, label="False Abstention Rate")
    ax2.axvline(best_tau, color=C_DARK, linestyle="-.", linewidth=1.2, label=f"Selected Gate ({best_tau:+.1f})")
    ax2.set_ylim(-3, 108)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax2.set_xlabel("Cross-Encoder Logit Abstention Threshold", fontsize=10.2, color=C_DARK)
    ax2.set_ylabel("Rate / Score (%)", fontsize=10.2, color=C_DARK)
    ax2.set_title("Confidence-Gated Abstention Calibration Curve (Dev + Probes)", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)
    ax2.legend(loc="center left", bbox_to_anchor=(0.05, 0.36), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=8.5)

    out = out_dir / "reranker_grounding_abstention.png"
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def _build_onnx_latency_and_drift(metrics: dict[str, Any], out_dir: Path) -> Path:
    bi = metrics["benchmarking"]["bi_encoder_quantization"]
    ce = metrics["benchmarking"]["cross_encoder_quantization"]
    drift = metrics["drift_audit"]
    psi_rows = drift["feature_psi"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), dpi=240, facecolor="#FFFFFF")
    _style_ax(ax1)
    _style_ax(ax2)

    # Left: FP32 vs ONNX INT8 p95 latency & model footprint
    models = ["BGE-small\nBi-Encoder\n(1 query)", "MiniLM-L6\nCross-Encoder\n(25 pairs)"]
    x = np.arange(len(models))
    w = 0.34
    fp32_lats = [float(bi["fp32_p95_ms"]), float(ce["fp32_p95_ms"])]
    int8_lats = [float(bi["int8_p95_ms"]), float(ce["int8_p95_ms"])]
    fp32_mbs = [float(bi["fp32_size_mb"]), float(ce["fp32_size_mb"])]
    int8_mbs = [float(bi["int8_size_mb"]), float(ce["int8_size_mb"])]

    b1 = ax1.bar(x - w / 2, fp32_lats, width=w, color=C_SLATE, label="ONNX FP32 p95 (ms)")
    b2 = ax1.bar(x + w / 2, int8_lats, width=w, color=C_GREEN, label="ONNX INT8 p95 (ms)")
    for b, mb in zip(b1, fp32_mbs, strict=True):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + max(fp32_lats) * 0.02, f"{h:.0f}ms\n({mb:.0f}MB)", ha="center", fontsize=8.6, color=C_DARK)
    for b, mb, spd in zip(b2, int8_mbs, [bi["p95_speedup"], ce["p95_speedup"]], strict=True):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + max(fp32_lats) * 0.02, f"{h:.0f}ms\n{spd:.2f}x ({mb:.1f}MB)", ha="center", fontsize=8.6, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(x, labels=models, fontsize=9.8)
    ax1.set_ylim(0, max(fp32_lats) * 1.25)
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt_ms))
    ax1.set_ylabel("CPU p95 Inference Latency (ms)", fontsize=10.2, color=C_DARK)
    ax1.set_title("ONNX FP32 vs Dynamic INT8 CPU Latency & Size", fontsize=11.8, fontweight="bold", color=C_DARK, pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=9.0)

    # Right: Temporal FY Prior-to-Latest PSI Drift
    feat_names = [r["feature"].replace("_", " ").title() for r in psi_rows]
    psi_vals = [float(r["psi"]) for r in psi_rows]
    yf = np.arange(len(feat_names))
    ax2.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax2.grid(axis="y", visible=False)
    bar_cols = [C_RED if v >= 0.25 else (C_ORANGE if v >= 0.10 else C_BLUE) for v in psi_vals]
    bars_d = ax2.barh(yf, psi_vals, height=0.55, color=bar_cols, alpha=0.9)
    for b, v in zip(bars_d, psi_vals, strict=True):
        ax2.text(v + 0.004, b.get_y() + b.get_height() / 2.0, f"{v:.4f}", va="center", fontsize=9.0, color=C_DARK)
    ax2.axvline(0.10, color=C_ORANGE, linestyle="--", linewidth=1.2, label="Monitor (0.10)")
    ax2.axvline(0.25, color=C_RED, linestyle=":", linewidth=1.3, label="Alert (0.25)")
    ax2.set_yticks(yf, labels=feat_names, fontsize=9.2)
    ax2.set_xlim(0, max(0.28, max(psi_vals) * 1.35))
    ax2.set_xlabel("Population Stability Index (Prior FY -> Latest FY)", fontsize=10.2, color=C_DARK)
    ax2.set_title(
        f"Temporal 10-K Drift Audit ({drift['psi_alerts']}/8 Alerts, Vocab Shift {drift['top500_vocab_turnover_pct']:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
        color=C_DARK,
        pad=10,
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=C_BORDER, fontsize=9.0)

    out = out_dir / "onnx_latency_and_drift.png"
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def build_all_figures() -> list[Path]:
    """Generate all 6 static figures under reports/figures/ from metrics_summary.json."""
    metrics = load_json_file(PROJECT_ROOT / "reports" / "metrics_summary.json")
    out_dir = PROJECT_ROOT / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        _build_ablation_pareto(metrics, out_dir),
        _build_grounding_funnel(metrics, out_dir),
        _build_corpus_coverage(metrics, out_dir),
        _build_retrieval_faiss(metrics, out_dir),
        _build_reranker_abstention(metrics, out_dir),
        _build_onnx_latency_and_drift(metrics, out_dir),
    ]
    print(f"[figures] Built {len(outputs)} static charts in {out_dir}")
    return outputs


if __name__ == "__main__":
    build_all_figures()
