"""Interactive 4-tab Streamlit 1.57+ workbench for Hybrid RAG Financial Copilot."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.inference.engine as _engine_mod  # noqa: E402
import src.models.grounding as _grounding_mod  # noqa: E402
import src.utils.config as _cfg_mod  # noqa: E402

if not hasattr(_engine_mod, "HybridRagServingEngine"):
    _engine_mod = importlib.reload(_engine_mod)
if not hasattr(_grounding_mod, "format_chunk_excerpt"):
    _grounding_mod = importlib.reload(_grounding_mod)
if not hasattr(_cfg_mod, "load_json_file"):
    _cfg_mod = importlib.reload(_cfg_mod)

HybridRagServingEngine = _engine_mod.HybridRagServingEngine
format_chunk_excerpt = _grounding_mod.format_chunk_excerpt
load_json_file = _cfg_mod.load_json_file

st.set_page_config(
    page_title="Hybrid RAG Financial Copilot",
    page_icon=":material/account_balance:",
    layout="wide",
)

METRICS_PATH = ROOT_DIR / "reports" / "metrics_summary.json"
AUDIT_PATH = ROOT_DIR / "reports" / "data_quality_audit.json"
APP_DATA_DIR = ROOT_DIR / "app" / "data"
CLOUD_ONNX_PATH = APP_DATA_DIR / "cloud_reranker.onnx"

STAGE_LABELS = {
    "hybrid_rerank": "RRF + Cross-Encoder",
    "hybrid_rrf": "Hybrid RRF",
    "dense": "Dense Bi-Encoder",
    "bm25": "Okapi BM25",
}


def _bundle_mtime_ns() -> int:
    targets = [
        METRICS_PATH,
        AUDIT_PATH,
        CLOUD_ONNX_PATH,
        APP_DATA_DIR / "ablation_summary.parquet",
        APP_DATA_DIR / "latency_benchmarks.parquet",
        APP_DATA_DIR / "preset_queries.parquet",
    ]
    return max((p.stat().st_mtime_ns for p in targets if p.exists()), default=0)


@st.cache_data(show_spinner=False)
def load_workbench_data(_mtime_ns: int) -> dict[str, Any]:
    """Load compact precomputed evaluation tables and single-source-of-truth JSON files."""
    return {
        "metrics": load_json_file(METRICS_PATH),
        "audit": load_json_file(AUDIT_PATH),
        "ablation": pd.read_parquet(APP_DATA_DIR / "ablation_summary.parquet"),
        "finqa_stratified": pd.read_parquet(APP_DATA_DIR / "finqa_stratified.parquet"),
        "abstention_sweep": pd.read_parquet(APP_DATA_DIR / "abstention_sweep.parquet"),
        "sector_coverage": pd.read_parquet(APP_DATA_DIR / "sector_coverage.parquet"),
        "latency_bench": pd.read_parquet(APP_DATA_DIR / "latency_benchmarks.parquet"),
        "faiss_ablation": pd.read_parquet(APP_DATA_DIR / "faiss_ablation.parquet"),
        "onnx_quant": pd.read_parquet(APP_DATA_DIR / "onnx_quant_bench.parquet"),
        "drift_summary": pd.read_parquet(APP_DATA_DIR / "drift_summary.parquet"),
        "sector_drift": pd.read_parquet(APP_DATA_DIR / "sector_drift.parquet"),
        "parity_audit": pd.read_parquet(APP_DATA_DIR / "parity_audit.parquet"),
    }


@st.cache_resource(show_spinner=False)
def load_serving_engine(_mtime_ns: int) -> HybridRagServingEngine:
    """Load lightweight cloud ONNX + BM25 + quantized dense serving engine."""
    return HybridRagServingEngine(APP_DATA_DIR, prefer_full_onnx=False)


def _render_header(metrics: dict[str, Any]) -> None:
    dq = metrics["data_quality"]
    gf = metrics["grounding_and_faithfulness"]
    bench = metrics["benchmarking"]
    cloud_p95 = next(r["p95_ms"] for r in bench["e2e_stages"] if r["stage_key"] == "cloud_lean_live")
    st.title(":material/account_balance: Hybrid RAG Financial Copilot")
    st.caption(
        "Hybrid Okapi BM25, BGE-small FAISS dense retrieval, Reciprocal Rank Fusion, and ONNX INT8 "
        "cross-encoder reranking evaluated across 60 SEC EDGAR 10-K filings and FinQA."
    )
    with st.container(horizontal=True):
        st.badge(
            f"{dq['sec_10k']['total_filings']} SEC 10-K Filings | {dq['finqa']['test_queries']:,} FinQA Holdout Queries",
            icon=":material/database:",
            color="blue",
        )
        st.badge(
            f"Citation Precision: {gf['citation_precision'] * 100:.1f}% | NLI Non-Contradiction: {gf['nli_non_contradiction_rate'] * 100:.1f}%",
            icon=":material/verified:",
            color="green",
        )
        st.badge(
            f"Cloud Live p95: {cloud_p95:.1f} ms | Bundle: {metrics['cloud_bundle']['total_bundle_mb']:.2f} MB",
            icon=":material/speed:",
            color="green",
        )
        st.badge(
            f"Context Token Cut: {bench['token_budget']['context_token_reduction_pct']:.1f}%",
            icon=":material/compress:",
            color="blue",
        )


def _render_tab_ablation(data: dict[str, Any]) -> None:
    metrics = data["metrics"]
    abl_df = data["ablation"].copy()
    gf = metrics["grounding_and_faithfulness"]
    lat_map = {r["stage_key"]: r["p95_ms"] for r in metrics["benchmarking"]["e2e_stages"]}
    abl_df["e2e_p95_ms"] = abl_df["stage_key"].map(lat_map)
    champ = abl_df.iloc[-1]
    base = abl_df.iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "FinQA Page Recall@10",
            f"{champ['finqa_page_recall_10'] * 100:.1f}%",
            f"+{(champ['finqa_page_recall_10'] - base['finqa_page_recall_10']) * 100:.1f} pts vs BM25",
            border=True,
            height="stretch",
        )
        st.metric(
            "FinQA Page MRR@10",
            f"{champ['finqa_page_mrr_10'] * 100:.1f}%",
            f"+{(champ['finqa_page_mrr_10'] - base['finqa_page_mrr_10']) * 100:.1f} pts vs BM25",
            border=True,
            height="stretch",
        )
        st.metric(
            "SEC Routed Recall@10",
            f"{champ['sec_routed_recall_10'] * 100:.1f}%",
            f"{gf['answered_count']}/{gf['answerable_evaluated']} XBRL answered",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Abstention Gate F1",
            f"{gf['abstention_f1'] * 100:.1f}%",
            f"{gf['abstention_true_positives']}/{gf['abstention_probes_total']} probes caught",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Retrieval ablation across benchmarks")
            chart_df = pd.DataFrame(
                {
                    "Stage": ["BM25", "Dense BGE", "Hybrid RRF", "RRF + Rerank"],
                    "FinQA Page MRR@10": abl_df["finqa_page_mrr_10"].round(4),
                    "FinQA Corpus Recall@10": abl_df["finqa_corpus_recall_10"].round(4),
                    "SEC Global Recall@10": abl_df["sec_global_recall_10"].round(4),
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "max": 1.0, "axisLabel": {"formatter": "percent"}},
                    "series": [
                        {"type": "bar", "name": "FinQA Page MRR@10", "encode": {"x": "Stage", "y": "FinQA Page MRR@10"}},
                        {"type": "bar", "name": "FinQA Corpus Recall@10", "encode": {"x": "Stage", "y": "FinQA Corpus Recall@10"}},
                        {"type": "bar", "name": "SEC Global Recall@10", "encode": {"x": "Stage", "y": "SEC Global Recall@10"}},
                    ],
                },
                height=340,
                alt="Hybrid RRF plus cross-encoder reranking leads across FinQA and SEC benchmarks",
            )

    with col2:
        with st.container(border=True):
            st.subheader("Evidence modality and abstention calibration")
            strat_df = data["finqa_stratified"].copy()
            strat_df["Modality"] = strat_df["evidence_type"].str.replace("_", " ").str.title()
            strat_plot = pd.DataFrame(
                {
                    "Modality": strat_df["Modality"],
                    "BM25 Recall@10": strat_df["bm25_recall_10"].round(4),
                    "Dense Recall@10": strat_df["dense_recall_10"].round(4),
                    "RRF + Rerank Recall@10": strat_df["rerank_recall_10"].round(4),
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": strat_plot},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "max": 1.0, "axisLabel": {"formatter": "percent"}},
                    "series": [
                        {"type": "bar", "name": "BM25 Recall@10", "encode": {"x": "Modality", "y": "BM25 Recall@10"}},
                        {"type": "bar", "name": "Dense Recall@10", "encode": {"x": "Modality", "y": "Dense Recall@10"}},
                        {"type": "bar", "name": "RRF + Rerank Recall@10", "encode": {"x": "Modality", "y": "RRF + Rerank Recall@10"}},
                    ],
                },
                height=340,
                alt="Cross-encoder reranking boosts Recall@10 across table, text, and hybrid FinQA questions",
            )

    with st.container(border=True):
        st.subheader("Full holdout ablation summary")
        disp = pd.DataFrame(
            {
                "Pipeline Stage": abl_df["stage_label"],
                "FinQA Page R@10": (abl_df["finqa_page_recall_10"] * 100).round(2),
                "FinQA Page MRR@10": (abl_df["finqa_page_mrr_10"] * 100).round(2),
                "FinQA Corpus R@10": (abl_df["finqa_corpus_recall_10"] * 100).round(2),
                "SEC Routed R@10": (abl_df["sec_routed_recall_10"] * 100).round(2),
                "SEC Global R@10": (abl_df["sec_global_recall_10"] * 100).round(2),
                "Full E2E p95 (ms)": abl_df["e2e_p95_ms"].round(2),
            }
        )
        st.dataframe(
            disp,
            hide_index=True,
            alt="Four-stage retrieval ablation metrics across FinQA holdout and SEC XBRL benchmarks",
        )


@st.fragment
def _render_tab_playground(engine: HybridRagServingEngine, default_tau: float) -> None:
    with st.container(border=True):
        c_mode, c_stage = st.columns([1.2, 1.8])
        with c_mode:
            query_mode = st.segmented_control(
                "Query input mode",
                ["Curated exact replay", "Live custom query"],
                default="Curated exact replay",
                required=True,
                key="playground_mode",
            )
        with c_stage:
            stage_choice = st.segmented_control(
                "Pipeline stage",
                list(STAGE_LABELS.keys()),
                format_func=lambda k: STAGE_LABELS[k],
                default="hybrid_rerank",
                required=True,
                key="playground_stage",
            )

        c1, c2, c3, c4 = st.columns([2.2, 1.0, 0.9, 1.1])
        if query_mode == "Curated exact replay":
            preset_options = {
                f"[{p['source']}] {p['question']}": p
                for p in engine.presets
            }
            with c1:
                selected_lbl = st.selectbox(
                    "Select verified benchmark query",
                    list(preset_options.keys()),
                    key="preset_select",
                )
            selected_preset = preset_options[selected_lbl]
            question = selected_preset["question"]
            default_ticker = selected_preset["ticker"] if selected_preset["ticker"] else "All tickers"
            gold_note = selected_preset["gold_display"]
            use_cache = True
        else:
            with c1:
                question = st.text_input(
                    "Ask a financial question across indexed 10-K filings",
                    value="What was Apple AAPL total net sales and operating income in FY2025?",
                    placeholder="Enter a SEC 10-K question or out-of-scope probe...",
                    key="custom_question_input",
                )
            default_ticker = "All tickers"
            gold_note = None
            use_cache = False

        ticker_opts = ["All tickers", *engine.available_tickers]
        with c2:
            ticker_sel = st.selectbox(
                "Issuer filter",
                ticker_opts,
                index=ticker_opts.index(default_ticker) if default_ticker in ticker_opts else 0,
                key="ticker_filter",
            )
        with c3:
            fy_opts = ["All FYs", *[str(y) for y in engine.available_years]]
            fy_sel = st.selectbox("Fiscal year", fy_opts, index=0, key="fy_filter")
        with c4:
            top_k = st.slider("Top-K evidence", min_value=3, max_value=8, value=5, key="top_k_slider")

        tau_val = st.slider(
            "Abstention logit threshold (Stage 4 confidence gate)",
            min_value=-4.0,
            max_value=2.0,
            value=float(default_tau),
            step=0.25,
            key="tau_slider",
        )

    clean_q = question.strip()
    if len(clean_q) < 3:
        st.info("Enter at least 3 characters to run hybrid retrieval and citation grounding.", title="Query required")
        return

    tkr_arg = None if ticker_sel == "All tickers" else ticker_sel
    fy_arg = None if fy_sel == "All FYs" else int(fy_sel)

    res = engine.query(
        question=clean_q,
        ticker=tkr_arg,
        fiscal_year=fy_arg,
        stage=stage_choice,
        top_k=top_k,
        abstention_threshold=tau_val,
        use_preset_cache=use_cache,
    )

    with st.container(horizontal=True):
        st.metric(
            "Grounding Confidence",
            f"{res['confidence'] * 100:.1f}%",
            "Abstained" if res["abstained"] else "Grounded",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Citation Precision",
            f"{res['citation_precision'] * 100:.0f}%",
            f"{len(res['citations'])} verified spans",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Numeric Verification",
            "Verified" if res["numeric_verified"] else "Check",
            res["computed_display"] or (gold_note or "Textual evidence"),
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Total Latency",
            f"{res['latency_ms']['total_ms']:.2f} ms",
            res["engine_mode"],
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    if res["abstained"]:
        st.warning(res["answer"], title="Confidence-gated abstention triggered", icon=":material/gpp_maybe:")
    else:
        with st.container(border=True):
            st.markdown("**Synthesized grounded response**")
            if res["computed_display"]:
                st.markdown(f"**Grounded metric:** `{res['computed_display']}`")
            for cit in res["citations"][:3]:
                st.markdown(
                    f"- **[{cit['ticker']} FY{cit['fiscal_year']} | {cit['section']} | `{cit['chunk_id']}`]** {cit['snippet']}"
                )
            if gold_note:
                st.caption(f"Reference benchmark answer: {gold_note}")

    if not res["retrieved_chunks"]:
        st.info("No indexed chunks matched the active ticker or fiscal-year filter.", title="Empty retrieval set")
        return

    with st.container(border=True):
        st.subheader("Retrieved evidence chunks and stage scores")
        ev_rows = [
            {
                "Rank": i + 1,
                "Chunk ID": ch["chunk_id"],
                "Ticker": ch["ticker"],
                "FY": int(ch["fiscal_year"]),
                "Type": ch["chunk_type"],
                "Section": ch["section"],
                "Score": round(float(ch.get("rerank_score", ch.get("score", 0.0))), 4),
                "Excerpt": format_chunk_excerpt(ch["text"], max_chars=200),
            }
            for i, ch in enumerate(res["retrieved_chunks"])
        ]
        st.dataframe(
            pd.DataFrame(ev_rows),
            hide_index=True,
            alt="Top retrieved SEC 10-K and FinQA chunks with stage scores",
        )


def _render_tab_profiler(data: dict[str, Any]) -> None:
    bench = data["metrics"]["benchmarking"]
    bi = bench["bi_encoder_quantization"]
    ce = bench["cross_encoder_quantization"]
    tb = bench["token_budget"]
    cloud_row = next(r for r in bench["e2e_stages"] if r["stage_key"] == "cloud_lean_live")

    with st.container(horizontal=True):
        st.metric(
            "BGE-small ONNX INT8",
            f"{bi['int8_p95_ms']:.1f} ms",
            f"{bi['p95_speedup']:.2f}x faster ({bi['int8_size_mb']:.1f} MB)",
            border=True,
            height="stretch",
        )
        st.metric(
            "MiniLM Reranker INT8",
            f"{ce['int8_p95_ms']:.1f} ms",
            f"{ce['p95_speedup']:.2f}x faster ({ce['int8_size_mb']:.1f} MB)",
            border=True,
            height="stretch",
        )
        st.metric(
            "Cloud Lean Engine p95",
            f"{cloud_row['p95_ms']:.2f} ms",
            f"{cloud_row['qps']:.0f} req/sec CPU",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Context Token Reduction",
            f"{tb['context_token_reduction_pct']:.2f}%",
            f"{tb['top5_grounded_tokens']:,} vs {tb['est_full_10k_tokens']:,} tokens",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("ONNX FP32 vs Dynamic INT8 latency")
            q_df = pd.DataFrame(
                {
                    "Model": ["BGE-small Bi-Encoder", "MiniLM Cross-Encoder"],
                    "FP32 p95 (ms)": [bi["fp32_p95_ms"], ce["fp32_p95_ms"]],
                    "INT8 p95 (ms)": [bi["int8_p95_ms"], ce["int8_p95_ms"]],
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.1f ms"},
                    "dataset": {"source": q_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "axisLabel": {"formatter": "%.0f ms"}},
                    "series": [
                        {"type": "bar", "name": "FP32 p95 (ms)", "encode": {"x": "Model", "y": "FP32 p95 (ms)"}},
                        {"type": "bar", "name": "INT8 p95 (ms)", "encode": {"x": "Model", "y": "INT8 p95 (ms)"}},
                    ],
                },
                height=320,
                alt="ONNX dynamic INT8 quantization reduces CPU p95 inference latency across both encoders",
            )

    with c2:
        with st.container(border=True):
            st.subheader("FAISS index recall and latency frontier")
            f_df = data["faiss_ablation"].copy()
            f_df["Index"] = f_df["index_type"].str.split(" \\(").str[0]
            f_plot = pd.DataFrame(
                {
                    "Index": f_df["Index"],
                    "Recall@10 vs Exact": f_df["recall_at_10_vs_exact"].round(4),
                    "p95 (ms)": f_df["p95_ms"].round(3),
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": f_plot},
                    "xAxis": {"type": "category"},
                    "yAxis": [
                        {"type": "value", "name": "Recall", "max": 1.0, "axisLabel": {"formatter": "percent"}},
                        {"type": "value", "name": "ms", "axisLabel": {"formatter": "%.2f"}},
                    ],
                    "series": [
                        {"type": "bar", "name": "Recall@10 vs Exact", "yAxisIndex": 0, "encode": {"x": "Index", "y": "Recall@10 vs Exact"}},
                        {"type": "line", "name": "p95 (ms)", "yAxisIndex": 1, "encode": {"x": "Index", "y": "p95 (ms)"}},
                    ],
                },
                height=320,
                alt="FAISS HNSWFlat and IVFFlat preserve high top-10 recall at sub-millisecond vector search latency",
            )

    with st.container(border=True):
        st.subheader("Stage-by-stage serving latency and memory footprint")
        st.dataframe(
            data["latency_bench"],
            hide_index=True,
            alt="CPU p50, p95, p99 latency, throughput, and peak traced memory across pipeline stages",
        )


def _render_tab_audit(data: dict[str, Any]) -> None:
    drift = data["metrics"]["drift_audit"]
    parity = data["metrics"]["benchmarking"]["offline_online_parity"]

    with st.container(horizontal=True):
        st.metric(
            "Telemetry PSI Alerts",
            f"{drift['psi_alerts']} / 8",
            f"Max PSI: {drift['max_psi']:.4f}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Top-500 Vocab Turnover",
            f"{drift['top500_vocab_turnover_pct']:.1f}%",
            f"Jaccard: {drift['top500_vocab_jaccard']:.3f}",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Prior vs Latest FY R@10",
            f"{drift['latest_fy_recall_10'] * 100:.1f}%",
            f"Prior FY: {drift['prior_fy_recall_10'] * 100:.1f}%",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Offline-Online Feature Diff",
            f"{parity['feature_vector_max_abs_diff']:.1e}",
            f"{parity['pairs_checked']} pairs audited",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Prior-FY to Latest-FY telemetry PSI drift")
            d_df = data["drift_summary"].copy()
            d_plot = pd.DataFrame(
                {
                    "Feature": d_df["feature"].str.replace("_", " ").str.title(),
                    "PSI": d_df["psi"].round(4),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                    "dataset": {"source": d_plot},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 25}},
                    "yAxis": {"type": "value"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "PSI",
                            "encode": {"x": "Feature", "y": "PSI"},
                            "markLine": {"data": [{"yAxis": 0.10, "name": "Monitor"}, {"yAxis": 0.25, "name": "Alert"}]},
                        }
                    ],
                },
                height=330,
                alt="All eight 10-K telemetry distributions remain below the 0.25 PSI alert threshold",
            )

    with c2:
        with st.container(border=True):
            st.subheader("Offline-online parity and ONNX checks")
            st.dataframe(
                data["parity_audit"],
                hide_index=True,
                alt="Offline versus online feature, tokenizer, RRF, and ONNX parity verification results",
            )
            st.subheader("S&P 500 sector coverage audit")
            st.dataframe(
                data["sector_coverage"],
                hide_index=True,
                alt="SEC 10-K filing, chunk, and raw HTML coverage across six market sectors",
            )


mtime_ns = _bundle_mtime_ns()
data = load_workbench_data(mtime_ns)
engine = load_serving_engine(mtime_ns)
default_tau = float(data["metrics"]["tuning"]["tuned_abstention_threshold"])

_render_header(data["metrics"])

tab_abl, tab_play, tab_prof, tab_audit = st.tabs(
    [
        "Ablation & Faithfulness",
        "Copilot Playground",
        "Latency & ONNX Profiler",
        "Drift, Parity & Schema Audit",
    ],
    on_change="rerun",
)

with tab_abl:
    if tab_abl.open:
        _render_tab_ablation(data)

with tab_play:
    if tab_play.open:
        _render_tab_playground(engine, default_tau)

with tab_prof:
    if tab_prof.open:
        _render_tab_profiler(data)

with tab_audit:
    if tab_audit.open:
        _render_tab_audit(data)
