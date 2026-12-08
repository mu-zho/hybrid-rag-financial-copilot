"""Public SEC EDGAR 10-K, XBRL CompanyFacts, and FinQA ingestion pipeline."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from src.features.chunking import (
    extract_numbers_from_text,
    parse_finqa_record_to_chunks,
    parse_sec_html_to_chunks,
)
from src.utils.config import PROJECT_ROOT, load_config

XBRL_METRIC_TAGS: dict[str, list[str]] = {
    "Revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "InterestAndDividendIncomeOperating",
    ],
    "Net Income": [
        "NetIncomeLoss",
        "ProfitLoss",
    ],
    "Operating Income": [
        "OperatingIncomeLoss",
    ],
    "Total Assets": [
        "Assets",
    ],
    "Cash and Cash Equivalents": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "Long-Term Debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
    ],
    "R&D Expense": [
        "ResearchAndDevelopmentExpense",
    ],
}

OUT_OF_SCOPE_TICKERS = [
    ("TSLA", "Tesla"),
    ("META", "Meta Platforms"),
    ("NFLX", "Netflix"),
    ("AMD", "Advanced Micro Devices"),
    ("INTC", "Intel"),
    ("DIS", "Walt Disney"),
    ("UBER", "Uber Technologies"),
    ("PLTR", "Palantir"),
    ("SNOW", "Snowflake"),
    ("PYPL", "PayPal"),
]


def _http_get_with_retry(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    sleep_sec: float = 0.18,
    max_retries: int = 4,
) -> bytes:
    """Fetch URL bytes with polite SEC throttling and exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            time.sleep(sleep_sec)
            resp = client.get(url, headers=headers, follow_redirects=True, timeout=45.0)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in {403, 429, 500, 502, 503, 504}:
                time.sleep(1.2 * (attempt + 1))
                last_exc = RuntimeError(f"HTTP {resp.status_code} for {url}")
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def _extract_xbrl_annual_fact(
    facts_json: dict[str, Any],
    concept_tags: list[str],
    report_date: str,
) -> float | None:
    """Extract official SEC XBRL USD figure matching a 10-K report_date."""
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    target_ym = report_date[:7]
    target_year = report_date[:4]

    for tag in concept_tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        usd_entries = node.get("units", {}).get("USD", [])
        candidates: list[tuple[int, str, float]] = []
        for entry in usd_entries:
            if entry.get("form") != "10-K":
                continue
            end_str = str(entry.get("end", ""))
            val = entry.get("val")
            if val is None:
                continue
            fp = str(entry.get("fp", ""))
            if fp != "FY" and not end_str.startswith(target_year):
                continue
            # Prefer exact report_date, then matching year-month, then matching year
            if end_str == report_date:
                score = 0
            elif end_str[:7] == target_ym:
                score = 1
            elif end_str[:4] == target_year:
                score = 2
            else:
                continue
            # Prefer full-year duration (~340-375 days) for flow metrics, or instant facts
            start_str = entry.get("start")
            if start_str and len(start_str) == 10 and len(end_str) == 10:
                try:
                    y1, m1, d1 = map(int, start_str.split("-"))
                    y2, m2, d2 = map(int, end_str.split("-"))
                    approx_days = (y2 - y1) * 365 + (m2 - m1) * 30 + (d2 - d1)
                    if approx_days < 300:
                        continue
                except ValueError:
                    pass
            candidates.append((score, str(entry.get("filed", "")), float(val)))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=False)
            # Take best score, and among same score take latest filed
            best_score = candidates[0][0]
            same_score = [c for c in candidates if c[0] == best_score]
            same_score.sort(key=lambda x: x[1], reverse=True)
            return same_score[0][2]
    return None


_METRIC_CHUNK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Revenue": ("revenue", "revenues", "net sales", "total sales", "interest income"),
    "Net Income": ("net income", "net earnings", "net profit"),
    "Operating Income": ("operating income", "income from operations", "operating profit"),
    "Total Assets": ("total assets", "assets"),
    "Cash and Cash Equivalents": ("cash and cash equivalents", "cash equivalents"),
    "Long-Term Debt": ("long-term debt", "long term debt"),
    "R&D Expense": ("research and development",),
}


def _match_xbrl_chunks(
    filing_chunks: list[dict[str, Any]],
    xbrl_usd: float,
    metric_name: str,
) -> list[str]:
    """Locate parsed 10-K chunks whose metric label and reported number match XBRL."""
    keywords = _METRIC_CHUNK_KEYWORDS.get(metric_name, ())
    val_m = round(xbrl_usd / 1e6, 1)
    val_m0 = round(xbrl_usd / 1e6, 0)
    val_b = round(xbrl_usd / 1e9, 2)
    val_k = round(xbrl_usd / 1e3, 0)

    scored: list[tuple[int, str]] = []
    for ch in filing_chunks:
        txt = ch["text"]
        low = txt.lower()
        if keywords and not any(kw in low for kw in keywords):
            continue
        unit_scale = ch.get("unit_scale", "").lower()
        targets: list[float] = [val_m0, val_m]
        if "billion" in unit_scale:
            targets.append(val_b)
        if "thousand" in unit_scale:
            targets.append(val_k)
        nums = [
            n["value"]
            for n in extract_numbers_from_text(txt)
            if not (1990 <= abs(n["value"]) <= 2030 and float(n["value"]).is_integer())
        ]
        hit = False
        for t in targets:
            if abs(t) < 5.0:
                continue
            tol = max(1.0, abs(t) * 0.005)
            if any(abs(v - t) <= tol for v in nums):
                hit = True
                break
        if hit:
            prio = 0
            if ch["chunk_type"] == "table":
                prio += 4
            if "Item 8" in ch["section"]:
                prio += 3
            elif "Item 7" in ch["section"]:
                prio += 2
            scored.append((prio, ch["chunk_id"]))
    scored.sort(key=lambda x: -x[0])
    return [cid for _, cid in scored[:2]]


def ingest_all(config_path: Path | None = None) -> dict[str, Any]:
    """Download and parse SEC EDGAR 10-K filings, XBRL facts, and FinQA dev/test splits."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    sec_html_dir = raw_dir / "sec_10k"
    sec_xbrl_dir = raw_dir / "sec_xbrl"
    finqa_dir = raw_dir / "finqa"
    for d in (sec_html_dir, sec_xbrl_dir, finqa_dir, proc_dir):
        d.mkdir(parents=True, exist_ok=True)

    sec_headers = {
        "User-Agent": data_cfg["sec_user_agent"],
        "Accept-Encoding": "gzip, deflate",
    }
    gh_headers = {"User-Agent": "HybridRAGFinancialCopilot/0.1"}
    rate_limit = float(data_cfg["sec_rate_limit_sec"])

    sec_chunks_all: list[dict[str, Any]] = []
    filing_meta_rows: list[dict[str, Any]] = []
    xbrl_queries_rows: list[dict[str, Any]] = []

    with httpx.Client() as client:
        # 1. Fetch official SEC company_tickers.json
        tickers_cache = raw_dir / "company_tickers.json"
        if not tickers_cache.exists():
            content = _http_get_with_retry(
                client, "https://www.sec.gov/files/company_tickers.json", sec_headers, rate_limit
            )
            tickers_cache.write_bytes(content)
        ticker_map_raw = json.loads(tickers_cache.read_text(encoding="utf-8"))
        ticker_to_cik: dict[str, tuple[str, str]] = {}
        for entry in ticker_map_raw.values():
            sym = str(entry["ticker"]).upper()
            ticker_to_cik[sym] = (f"{int(entry['cik_str']):010d}", str(entry["title"]))
        for sym, override_pair in data_cfg.get("cik_overrides", {}).items():
            ticker_to_cik[str(sym).upper()] = (str(override_pair[0]), str(override_pair[1]))

        # 2. Download 2 recent 10-K filings + XBRL CompanyFacts per ticker across 6 sectors
        sector_tickers: list[tuple[str, str]] = [
            (sector, tkr)
            for sector, tkr_list in data_cfg["sectors"].items()
            for tkr in tkr_list
        ]

        def _collect_10k_from_block(
            block: dict[str, Any],
            ticker: str,
            company_name: str,
            sector: str,
            cik: str,
            selected: list[dict[str, Any]],
            seen_fys: set[int],
            limit: int,
        ) -> None:
            for idx, form in enumerate(block["form"]):
                if form != "10-K":
                    continue
                primary_doc = str(block["primaryDocument"][idx])
                if not primary_doc.lower().endswith((".htm", ".html")):
                    continue
                report_date = str(block["reportDate"][idx] or block["filingDate"][idx])
                filing_date = str(block["filingDate"][idx])
                fy = int(report_date[:4])
                if fy in seen_fys:
                    continue
                seen_fys.add(fy)
                acc = str(block["accessionNumber"][idx])
                selected.append(
                    {
                        "ticker": ticker,
                        "company_name": company_name,
                        "sector": sector,
                        "cik": cik,
                        "fiscal_year": fy,
                        "filing_date": filing_date,
                        "report_date": report_date,
                        "accession_number": acc,
                        "primary_document": primary_doc,
                    }
                )
                if len(selected) >= limit:
                    break

        for sector, ticker in sector_tickers:
            if ticker not in ticker_to_cik:
                raise KeyError(f"Ticker {ticker} not found in SEC company_tickers.json")
            cik, company_name = ticker_to_cik[ticker]

            sub_cache = sec_xbrl_dir / f"{ticker}_submissions.json"
            if not sub_cache.exists():
                sub_bytes = _http_get_with_retry(
                    client, f"https://data.sec.gov/submissions/CIK{cik}.json", sec_headers, rate_limit
                )
                sub_cache.write_bytes(sub_bytes)
            sub_json = json.loads(sub_cache.read_text(encoding="utf-8"))

            xbrl_cache = sec_xbrl_dir / f"{ticker}_facts.json"
            if not xbrl_cache.exists():
                xbrl_bytes = _http_get_with_retry(
                    client,
                    f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                    sec_headers,
                    rate_limit,
                )
                xbrl_cache.write_bytes(xbrl_bytes)
            facts_json = json.loads(xbrl_cache.read_text(encoding="utf-8"))

            limit_filings = int(data_cfg["filings_per_ticker"])
            selected_filings: list[dict[str, Any]] = []
            seen_fys: set[int] = set()
            _collect_10k_from_block(
                sub_json["filings"]["recent"],
                ticker,
                company_name,
                sector,
                cik,
                selected_filings,
                seen_fys,
                limit_filings,
            )
            # Paginate into older submission archive files for high-volume issuers (JPM, BAC, GS)
            if len(selected_filings) < limit_filings:
                for page_meta in sub_json["filings"].get("files", []):
                    if str(page_meta.get("filingTo", "0000")) < "2023-01-01":
                        continue
                    page_name = str(page_meta["name"])
                    page_cache = sec_xbrl_dir / page_name
                    if not page_cache.exists():
                        p_bytes = _http_get_with_retry(
                            client, f"https://data.sec.gov/submissions/{page_name}", sec_headers, rate_limit
                        )
                        page_cache.write_bytes(p_bytes)
                    page_json = json.loads(page_cache.read_text(encoding="utf-8"))
                    _collect_10k_from_block(
                        page_json,
                        ticker,
                        company_name,
                        sector,
                        cik,
                        selected_filings,
                        seen_fys,
                        limit_filings,
                    )
                    if len(selected_filings) >= limit_filings:
                        break

            # Sort chronologically (older first, newer second) and normalize FY label slots
            selected_filings.sort(key=lambda x: x["fiscal_year"])
            ticker_fact_history: dict[int, dict[str, float]] = {}
            ticker_chunks_by_fy: dict[int, list[dict[str, Any]]] = {}

            for slot_idx, fmeta in enumerate(selected_filings):
                fy = fmeta["fiscal_year"]
                acc_nodash = fmeta["accession_number"].replace("-", "")
                html_cache = sec_html_dir / f"{ticker}_{fy}.htm"
                if not html_cache.exists():
                    doc_url = (
                        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                        f"{acc_nodash}/{fmeta['primary_document']}"
                    )
                    html_bytes = _http_get_with_retry(client, doc_url, sec_headers, rate_limit)
                    html_cache.write_bytes(html_bytes)
                else:
                    html_bytes = html_cache.read_bytes()

                chunks = parse_sec_html_to_chunks(
                    html_bytes=html_bytes,
                    ticker=ticker,
                    sector=sector,
                    fiscal_year=fy,
                    filing_date=fmeta["filing_date"],
                    accession_number=fmeta["accession_number"],
                    max_chunks=int(data_cfg["max_chunks_per_filing"]),
                    target_words=int(data_cfg["chunk_target_words"]),
                    overlap_words=int(data_cfg["chunk_overlap_words"]),
                    min_words=int(data_cfg["min_chunk_words"]),
                )
                for ch in chunks:
                    ch["fy_slot"] = "prior_fy" if slot_idx == 0 else "latest_fy"
                sec_chunks_all.extend(chunks)
                ticker_chunks_by_fy[fy] = chunks

                table_n = sum(1 for c in chunks if c["chunk_type"] == "table")
                text_n = len(chunks) - table_n
                filing_meta_rows.append(
                    {
                        "ticker": ticker,
                        "company_name": company_name,
                        "sector": sector,
                        "cik": cik,
                        "fiscal_year": fy,
                        "fy_slot": "prior_fy" if slot_idx == 0 else "latest_fy",
                        "filing_date": fmeta["filing_date"],
                        "report_date": fmeta["report_date"],
                        "accession_number": fmeta["accession_number"],
                        "html_mb": round(len(html_bytes) / (1024 * 1024), 3),
                        "chunk_count": len(chunks),
                        "table_chunks": table_n,
                        "text_chunks": text_n,
                    }
                )

                # Extract official XBRL metrics for this filing
                fy_facts: dict[str, float] = {}
                for metric_name, tags in XBRL_METRIC_TAGS.items():
                    val = _extract_xbrl_annual_fact(facts_json, tags, fmeta["report_date"])
                    if val is None or abs(val) < 1e5:
                        continue
                    gold_cids = _match_xbrl_chunks(chunks, val, metric_name)
                    if not gold_cids:
                        continue
                    fy_facts[metric_name] = val
                    val_millions = round(val / 1e6, 2)
                    xbrl_queries_rows.append(
                        {
                            "query_id": f"XBRL_{ticker}_{fy}_{metric_name.replace(' ', '_')}",
                            "corpus": "sec_10k",
                            "split": "xbrl_eval",
                            "ticker": ticker,
                            "sector": sector,
                            "fiscal_year": fy,
                            "fy_slot": "prior_fy" if slot_idx == 0 else "latest_fy",
                            "metric": metric_name,
                            "query_type": "point_fact",
                            "question": (
                                f"What was {company_name} ({ticker}) reported {metric_name.lower()} "
                                f"in FY{fy} according to its Form 10-K?"
                            ),
                            "gold_answer_usd": float(val),
                            "gold_answer_millions": float(val_millions),
                            "gold_answer_display": f"${val_millions:,.1f}M",
                            "gold_chunk_ids": gold_cids,
                        }
                    )
                ticker_fact_history[fy] = fy_facts

                # Single-filing Operating Margin % derived query
                if "Revenue" in fy_facts and "Operating Income" in fy_facts and fy_facts["Revenue"] > 0:
                    rev_cids = _match_xbrl_chunks(chunks, fy_facts["Revenue"], "Revenue")
                    op_cids = _match_xbrl_chunks(chunks, fy_facts["Operating Income"], "Operating Income")
                    merged_cids = list(dict.fromkeys(op_cids[:1] + rev_cids[:1]))[:2]
                    margin_pct = round((fy_facts["Operating Income"] / fy_facts["Revenue"]) * 100.0, 2)
                    if merged_cids:
                        xbrl_queries_rows.append(
                            {
                                "query_id": f"XBRL_{ticker}_{fy}_Operating_Margin",
                                "corpus": "sec_10k",
                                "split": "xbrl_eval",
                                "ticker": ticker,
                                "sector": sector,
                                "fiscal_year": fy,
                                "fy_slot": "prior_fy" if slot_idx == 0 else "latest_fy",
                                "metric": "Operating Margin %",
                                "query_type": "derived_ratio",
                                "question": (
                                    f"Calculate {company_name} ({ticker}) operating margin percentage "
                                    f"in FY{fy} from operating income and total revenue."
                                ),
                                "gold_answer_usd": float(margin_pct),
                                "gold_answer_millions": float(margin_pct),
                                "gold_answer_display": f"{margin_pct:.2f}%",
                                "gold_chunk_ids": merged_cids,
                            }
                        )

            # Cross-filing YoY Revenue Growth % query when both FY filings exist
            if len(selected_filings) == 2:
                fy_prev = selected_filings[0]["fiscal_year"]
                fy_curr = selected_filings[1]["fiscal_year"]
                rev_prev = ticker_fact_history.get(fy_prev, {}).get("Revenue")
                rev_curr = ticker_fact_history.get(fy_curr, {}).get("Revenue")
                if rev_prev and rev_curr and rev_prev > 0:
                    c_curr = _match_xbrl_chunks(ticker_chunks_by_fy[fy_curr], rev_curr, "Revenue")
                    c_prev = _match_xbrl_chunks(ticker_chunks_by_fy[fy_prev], rev_prev, "Revenue")
                    merged = list(dict.fromkeys(c_curr[:1] + c_prev[:1]))[:2]
                    yoy_pct = round(((rev_curr - rev_prev) / rev_prev) * 100.0, 2)
                    if merged:
                        xbrl_queries_rows.append(
                            {
                                "query_id": f"XBRL_{ticker}_{fy_curr}_YoY_Revenue_Growth",
                                "corpus": "sec_10k",
                                "split": "xbrl_eval",
                                "ticker": ticker,
                                "sector": sector,
                                "fiscal_year": fy_curr,
                                "fy_slot": "latest_fy",
                                "metric": "YoY Revenue Growth %",
                                "query_type": "cross_filing_yoy",
                                "question": (
                                    f"What was {company_name} ({ticker}) year-over-year revenue growth "
                                    f"rate from FY{fy_prev} to FY{fy_curr}?"
                                ),
                                "gold_answer_usd": float(yoy_pct),
                                "gold_answer_millions": float(yoy_pct),
                                "gold_answer_display": f"{yoy_pct:+.2f}%",
                                "gold_chunk_ids": merged,
                            }
                        )

            facts_json = None
            sub_json = None
            gc.collect()
            print(f"[ingest] {ticker} ({sector}): {len(selected_filings)} filings parsed")

        # 3. Download and parse FinQA dev & test benchmarks
        finqa_chunks_all: list[dict[str, Any]] = []
        finqa_queries_all: list[dict[str, Any]] = []
        for split_name, url_key in [("dev", "dev_url"), ("test", "test_url")]:
            local_json = finqa_dir / f"{split_name}.json"
            if not local_json.exists():
                b = _http_get_with_retry(client, data_cfg["finqa"][url_key], gh_headers, 0.05)
                local_json.write_bytes(b)
            records = json.loads(local_json.read_text(encoding="utf-8"))

            seen_pages: dict[str, dict[str, str]] = {}
            for rec in records:
                doc_id = str(rec["filename"])
                if doc_id not in seen_pages:
                    doc_chunks, key_map = parse_finqa_record_to_chunks(rec, split=split_name)
                    finqa_chunks_all.extend(doc_chunks)
                    seen_pages[doc_id] = key_map
                key_map = seen_pages[doc_id]

                qa = rec["qa"]
                gold_keys = list(qa.get("gold_inds", {}).keys())
                gold_cids = [key_map[k] for k in gold_keys if k in key_map]
                if not gold_cids:
                    continue
                exe_ans = qa.get("exe_ans")
                try:
                    exe_num = float(exe_ans) if exe_ans is not None and not isinstance(exe_ans, bool) else None
                except (TypeError, ValueError):
                    exe_num = None
                has_table_gold = any(k.startswith("table_") for k in gold_keys)
                has_text_gold = any(k.startswith("text_") for k in gold_keys)
                if has_table_gold and has_text_gold:
                    ev_type = "hybrid_table_text"
                elif has_table_gold:
                    ev_type = "table_only"
                else:
                    ev_type = "text_only"

                finqa_queries_all.append(
                    {
                        "query_id": str(rec["id"]),
                        "corpus": "finqa",
                        "split": split_name,
                        "doc_id": doc_id,
                        "ticker": doc_id.split("/")[0].upper(),
                        "question": str(qa["question"]).strip(),
                        "answer_raw": str(qa.get("answer", "")),
                        "exe_ans": exe_num,
                        "program": str(qa.get("program", "")),
                        "evidence_type": ev_type,
                        "gold_chunk_ids": gold_cids,
                    }
                )
            print(
                f"[ingest] FinQA {split_name}: {len(seen_pages)} unique pages, "
                f"{sum(1 for q in finqa_queries_all if q['split'] == split_name)} QA pairs"
            )

    # 4. Construct 60 deterministic out-of-scope / unanswerable abstention probes
    abstention_rows: list[dict[str, Any]] = []
    probe_templates = [
        "What was {name} ({tkr}) total cloud segment revenue in FY2024 according to its 10-K?",
        "Report {name} ({tkr}) FY2024 operating margin and diluted EPS.",
        "What was {name} ({tkr}) long-term debt balance as of FY2023?",
        "How much did {name} ({tkr}) spend on research and development in FY2024?",
    ]
    probe_idx = 0
    for tkr, name in OUT_OF_SCOPE_TICKERS:
        for tmpl in probe_templates:
            probe_idx += 1
            abstention_rows.append(
                {
                    "query_id": f"ABSTAIN_{probe_idx:03d}",
                    "category": "out_of_corpus_company",
                    "ticker": tkr,
                    "question": tmpl.format(name=name, tkr=tkr),
                    "expected_abstain": True,
                }
            )
    # Add 20 out-of-range year & non-disclosed operational probes for in-corpus companies
    in_tickers = [t for t_list in data_cfg["sectors"].values() for t in t_list][:10]
    for i, tkr in enumerate(in_tickers):
        abstention_rows.append(
            {
                "query_id": f"ABSTAIN_{41 + 2 * i:03d}",
                "category": "out_of_range_fiscal_year",
                "ticker": tkr,
                "question": f"What was {tkr} exact quarterly revenue in Q3 FY2015 and Q4 FY2027 guidance?",
                "expected_abstain": True,
            }
        )
        abstention_rows.append(
            {
                "query_id": f"ABSTAIN_{42 + 2 * i:03d}",
                "category": "undisclosed_granular_metric",
                "ticker": tkr,
                "question": f"List {tkr} employee turnover percentage specifically inside its Austin warehouse in FY2024.",
                "expected_abstain": True,
            }
        )

    # 5. Save ZSTD Parquet outputs
    pl.DataFrame(sec_chunks_all).write_parquet(proc_dir / "sec_chunks.parquet", compression="zstd")
    pl.DataFrame(finqa_chunks_all).write_parquet(proc_dir / "finqa_chunks.parquet", compression="zstd")
    pl.DataFrame(finqa_queries_all).write_parquet(proc_dir / "finqa_queries.parquet", compression="zstd")
    pl.DataFrame(xbrl_queries_rows).write_parquet(proc_dir / "sec_xbrl_queries.parquet", compression="zstd")
    pl.DataFrame(abstention_rows).write_parquet(proc_dir / "abstention_probes.parquet", compression="zstd")
    pl.DataFrame(filing_meta_rows).write_parquet(proc_dir / "filing_metadata.parquet", compression="zstd")

    summary = {
        "sec_filings": len(filing_meta_rows),
        "sec_chunks": len(sec_chunks_all),
        "finqa_chunks": len(finqa_chunks_all),
        "finqa_queries": len(finqa_queries_all),
        "sec_xbrl_queries": len(xbrl_queries_rows),
        "abstention_probes": len(abstention_rows),
    }
    print(f"[ingest] Completed: {summary}")
    return summary


if __name__ == "__main__":
    ingest_all()
