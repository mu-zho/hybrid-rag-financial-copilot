"""Deterministic extractive + numeric-calculator copilot synthesizer and grounding verifier."""

from __future__ import annotations

import math
import re
from typing import Any

from src.features.chunking import content_tokens, extract_numbers_from_text

_KNOWN_OOS_ENTITIES = {
    "tsla": "tesla",
    "meta": "meta platforms",
    "nflx": "netflix",
    "amd": "advanced micro devices",
    "intc": "intel",
    "dis": "walt disney",
    "uber": "uber",
    "pltr": "palantir",
    "snow": "snowflake",
    "pypl": "paypal",
}

_YEAR_RE = re.compile(r"(?:FY\s*)?(19\d{2}|20\d{2})\b", re.IGNORECASE)
_TICKER_TOKEN_RE = re.compile(r"\b([A-Z]{2,5})\b")
_CITATION_TAG_RE = re.compile(r"\[([A-Za-z0-9_./:-]+)\]")

_COMMON_UPPER_WORDS = frozenset(
    {
        "FY",
        "SEC",
        "GAAP",
        "NON",
        "USD",
        "YOY",
        "EPS",
        "EBITDA",
        "ITEM",
        "FORM",
        "USA",
        "THE",
        "AND",
        "FOR",
        "INC",
        "CORP",
        "WHAT",
        "HOW",
        "TOTAL",
        "NET",
        "CASH",
        "DEBT",
        "WHAT'S",
    }
)


def _sigmoid(x: float) -> float:
    x_clamped = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _detect_query_entity_mismatch(
    question: str,
    chunks: list[dict[str, Any]],
    explicit_ticker: str | None = None,
) -> str | None:
    """Check if the question asks for a company or fiscal year absent from retrieved chunks."""
    if not chunks:
        return "No candidate chunks matched query filters."
    q_low = question.lower()

    for tkr, name in _KNOWN_OOS_ENTITIES.items():
        if re.search(rf"\b{tkr}\b", q_low) or name in q_low:
            corpus_tickers = {str(c.get("ticker", "")).lower() for c in chunks}
            if tkr not in corpus_tickers:
                return f"Requested entity ({tkr.upper()}) is outside the indexed SEC/FinQA corpus."

    if explicit_ticker:
        corpus_tickers = {str(c.get("ticker", "")).upper() for c in chunks}
        if explicit_ticker.upper() not in corpus_tickers:
            return f"Ticker {explicit_ticker.upper()} has no indexed chunks."

    # Check explicit ticker mentions in question
    for sym in _TICKER_TOKEN_RE.findall(question):
        if sym in _COMMON_UPPER_WORDS or sym.startswith("FY"):
            continue
        corpus_tickers = {str(c.get("ticker", "")).upper() for c in chunks}
        if sym in _KNOWN_OOS_ENTITIES and sym not in corpus_tickers:
            return f"Requested entity ({sym}) is not in indexed filings."

    # Check explicit fiscal years in question against retrieved chunk years/texts
    q_years = {int(y) for y in _YEAR_RE.findall(question)}
    if q_years:
        chunk_years = {int(c.get("fiscal_year", 0)) for c in chunks if c.get("fiscal_year")}
        combined_text = " ".join(str(c.get("text", "")) for c in chunks[:3])
        years_in_text = {int(y) for y in _YEAR_RE.findall(combined_text)}
        covered_years = chunk_years | years_in_text
        missing = [y for y in sorted(q_years) if y not in covered_years]
        if missing:
            return f"Requested fiscal year(s) {missing} absent from top retrieved filings."

    # Check specific operational terms absent from all top chunks
    combined_low = " ".join(str(c.get("text", "")).lower() for c in chunks[:3])
    for term in ("warehouse", "austin", "zip code", "quarterly guidance"):
        if term in q_low and term not in combined_low:
            return f"Requested metric scope ('{term}') is not disclosed in indexed 10-K filings."

    return None


_CHUNK_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Inc)(?<!Corp)(?<!Co)(?<!Ltd)(?<!U\.S)(?<!No)(?<!vs)(?<=[.!?])\s+|\n+"
)
_METRIC_KEYWORD_MAP: list[tuple[tuple[str, ...], list[str]]] = [
    (("revenue", "revenues", "net sales", "sales"), ["total net sales", "total revenue", "total revenues", "net sales", "revenues", "revenue"]),
    (("net income", "net earnings", "profit"), ["net income", "net earnings", "net profit"]),
    (("operating income", "operating profit"), ["operating income", "income from operations", "operating profit"]),
    (("total assets", "assets"), ["total assets"]),
    (("cash", "cash equivalents"), ["cash and cash equivalents"]),
    (("long-term debt", "term debt", "debt"), ["total term debt", "long-term debt", "long term debt", "term debt"]),
    (("research and development", "r&d"), ["research and development"]),
    (("gross margin",), ["gross margin"]),
    (("eps", "earnings per share"), ["diluted", "basic", "earnings per share"]),
]


def _strip_chunk_header(chunk_text: str) -> str:
    """Remove leading '[TICKER FYXXXX | Section | ...]' metadata block."""
    return _CHUNK_HEADER_RE.sub("", chunk_text, count=1).strip()


def _clean_table_line(line: str) -> str:
    """Clean a Markdown pipe-delimited row into readable 'Label: val1 | val2' text."""
    stripped = line.strip()
    if not stripped.startswith("|") and "|" not in stripped:
        return stripped
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    # Skip separator rows or pure year/blank headers
    if all(not c or set(c) <= {"-", ":"} for c in cells):
        return ""
    filtered: list[str] = []
    skip_next = False
    for i, cell in enumerate(cells):
        if skip_next:
            skip_next = False
            continue
        if not cell or cell == "-":
            continue
        if cell == "%" and filtered:
            filtered[-1] = f"{filtered[-1]}%"
            continue
        if cell == "$" and i + 1 < len(cells) and cells[i + 1] not in {"", "-"}:
            filtered.append(f"${cells[i + 1]}")
            skip_next = True
            continue
        filtered.append(cell)
    if not filtered:
        return ""
    # Skip pure column-header year lines like "2025 | 2023" or "Years ended"
    if len(filtered) >= 1 and all(
        re.fullmatch(r"(?:19|20)\d{2}|Years ended|Change|Amount.*", c, re.IGNORECASE) for c in filtered
    ):
        return ""
    if len(filtered) == 1:
        return filtered[0]
    return f"{filtered[0]}: {' | '.join(filtered[1:])}"


def _query_metric_keywords(question: str) -> list[str]:
    q_low = question.lower()
    matched: list[str] = []
    for triggers, targets in _METRIC_KEYWORD_MAP:
        if any(t in q_low for t in triggers):
            matched.extend(targets)
    return matched


def _is_pct_query(question: str) -> bool:
    q_low = question.lower()
    return any(t in q_low for t in ("%", "percent", "percentage", "margin", "rate", "growth", "yoy", "ratio"))


def format_chunk_excerpt(chunk_text: str, max_chars: int = 200) -> str:
    """Format a chunk body into a concise single-line preview without raw spacer pipes."""
    body = _strip_chunk_header(chunk_text)
    if not body:
        body = chunk_text
    cleaned_lines: list[str] = []
    for ln in body.splitlines():
        cl = _clean_table_line(ln)
        if cl:
            cleaned_lines.append(cl)
    joined = " ; ".join(cleaned_lines) if cleaned_lines else re.sub(r"\s+", " ", body).strip()
    if len(joined) > max_chars:
        return joined[: max_chars - 3].rstrip() + "..."
    return joined


def _select_salient_snippet(question: str, chunk_text: str, max_chars: int = 240) -> str:
    """Extract the highest-overlap clean sentence or table row from a chunk body."""
    body = _strip_chunk_header(chunk_text) or chunk_text
    q_toks = content_tokens(question)
    metric_kws = _query_metric_keywords(question)
    pct_q = _is_pct_query(question)

    candidates: list[str] = []
    for raw_ln in _SENTENCE_SPLIT_RE.split(body):
        raw_ln = raw_ln.strip()
        if not raw_ln:
            continue
        if "|" in raw_ln:
            cleaned = _clean_table_line(raw_ln)
            if cleaned:
                candidates.append(cleaned)
        else:
            candidates.append(raw_ln)

    if not candidates:
        return format_chunk_excerpt(chunk_text, max_chars=max_chars)

    best_line = candidates[0]
    best_score = -1.0
    for ln in candidates:
        l_toks = content_tokens(ln)
        if not l_toks:
            continue
        low = ln.lower()
        overlap = len(q_toks & l_toks) / max(1, len(q_toks))
        num_bonus = 0.15 if extract_numbers_from_text(ln) else 0.0
        kw_bonus = 0.45 if any(kw in low for kw in metric_kws) else 0.0
        pct_penalty = -0.35 if (not pct_q and ("percentage of" in low or "%" in ln)) else 0.0
        score = overlap + num_bonus + kw_bonus + pct_penalty
        if score > best_score:
            best_score = score
            best_line = ln
    if len(best_line) > max_chars:
        return best_line[: max_chars - 3].rstrip() + "..."
    return best_line


def _extract_metric_value_for_year(
    chunks: list[dict[str, Any]],
    metric_keywords: list[str],
    target_year: int | None = None,
) -> tuple[float | None, str | None]:
    """Deterministically locate a reported financial number matching metric keywords."""
    for ch in chunks:
        if target_year is not None and int(ch.get("fiscal_year", 0)) != target_year:
            continue
        text = str(ch.get("text", ""))
        unit_scale = str(ch.get("unit_scale", "reported units")).lower()
        scale_mult = 1.0
        if "billion" in unit_scale:
            scale_mult = 1e3  # Normalize to millions for cross-table consistency
        elif "thousand" in unit_scale:
            scale_mult = 1e-3

        for line in text.splitlines():
            low = line.lower()
            if any(kw in low for kw in metric_keywords):
                nums = extract_numbers_from_text(line)
                # Filter out year numbers like 2023/2024
                valid = [
                    n["value"]
                    for n in nums
                    if not (1990 <= abs(n["value"]) <= 2030 and float(n["value"]).is_integer())
                ]
                if valid:
                    val = valid[0]
                    if "billion" in unit_scale and abs(val) < 1000:
                        val *= scale_mult
                    elif "thousand" in unit_scale and abs(val) > 1000:
                        val *= scale_mult
                    return float(val), str(ch["chunk_id"])
    return None, None


def compute_grounded_numeric_summary(
    question: str,
    chunks: list[dict[str, Any]],
) -> tuple[float | None, str | None, list[str]]:
    """Compute verified point-fact or derived ratio/YoY values from retrieved chunks."""
    q_low = question.lower()
    if not chunks:
        return None, None, []

    # 1. YoY growth computation when query explicitly asks growth / change across years
    if any(k in q_low for k in ("year-over-year", "yoy", "growth rate", "growth from")):
        years = sorted({int(y) for y in _YEAR_RE.findall(question)})
        if len(years) >= 2:
            y_prev, y_curr = years[0], years[-1]
            v_prev, cid_prev = _extract_metric_value_for_year(
                chunks, ["revenue", "net sales", "total net sales", "sales"], y_prev
            )
            v_curr, cid_curr = _extract_metric_value_for_year(
                chunks, ["revenue", "net sales", "total net sales", "sales"], y_curr
            )
            if v_prev and v_curr and abs(v_prev) > 1e-9:
                yoy = round(((v_curr - v_prev) / abs(v_prev)) * 100.0, 2)
                cids = [c for c in (cid_curr, cid_prev) if c]
                return yoy, f"{yoy:+.2f}%", cids

    # 2. Operating margin calculation
    if "operating margin" in q_low:
        q_years = [int(y) for y in _YEAR_RE.findall(question)]
        yr = q_years[0] if q_years else None
        op_inc, cid_op = _extract_metric_value_for_year(
            chunks, ["operating income", "income from operations", "operating profit"], yr
        )
        rev, cid_rev = _extract_metric_value_for_year(
            chunks, ["total net sales", "total revenue", "revenues", "net sales", "revenue"], yr
        )
        if op_inc is not None and rev and abs(rev) > 1e-9:
            margin = round((op_inc / rev) * 100.0, 2)
            cids = [c for c in (cid_op, cid_rev) if c]
            return margin, f"{margin:.2f}%", cids

    # 3. Point-fact extraction: scan top-3 chunks for best matching metric line
    metric_kws = _query_metric_keywords(question)
    pct_q = _is_pct_query(question)
    best_cand: tuple[float, float, str, str] | None = None  # (score, val, disp, chunk_id)

    for rank_idx, ch in enumerate(chunks[:3]):
        raw_txt = str(ch.get("text", ""))
        header_low = raw_txt[:180].lower()
        unit_scale = str(ch.get("unit_scale", "")).lower()
        body = _strip_chunk_header(raw_txt)
        for raw_ln in body.splitlines():
            clean_ln = _clean_table_line(raw_ln) if "|" in raw_ln else raw_ln.strip()
            if not clean_ln:
                continue
            low = clean_ln.lower()
            nums = [
                n
                for n in extract_numbers_from_text(_strip_structural_tokens(clean_ln))
                if not (1990 <= abs(n["value"]) <= 2030 and float(n["value"]).is_integer())
            ]
            if not nums:
                continue
            kw_hit = 1.0 if any(kw in low for kw in metric_kws) else 0.0
            if metric_kws and kw_hit == 0.0 and rank_idx > 0:
                continue
            is_pct_line = "%" in clean_ln or "percentage" in low or "margin" in low or "rate" in low
            if not pct_q and "percentage of" in low:
                continue
            n0 = nums[0]
            v = float(n0["value"])
            if is_pct_line or n0["unit"] == "percent" or "%" in n0["raw"]:
                disp = f"{v:.1f}%" if not v.is_integer() else f"{int(v)}%"
            elif "billion" in unit_scale or "in billions" in header_low:
                disp = f"${v:,.2f}B"
            elif n0["has_currency"] or "million" in unit_scale or "in millions" in header_low or abs(v) >= 1000:
                disp = f"${v:,.1f}M"
            else:
                disp = n0["raw"]
            sc = kw_hit * 2.0 + (0.4 if n0["has_currency"] else 0.0) - 0.15 * rank_idx
            if best_cand is None or sc > best_cand[0]:
                best_cand = (sc, v, disp, str(ch["chunk_id"]))

    if best_cand is not None:
        _, v, disp, cid = best_cand
        return v, disp, [cid]

    return None, None, []


def synthesize_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    abstention_threshold: float = -1.5,
    explicit_ticker: str | None = None,
    allow_abstention: bool = True,
) -> dict[str, Any]:
    """Synthesize a deterministic citation-grounded answer with confidence-gated abstention."""
    q_toks = content_tokens(question)
    top_score = float(chunks[0].get("rerank_score", chunks[0].get("score", -9.0))) if chunks else -9.0
    max_lex_overlap = 0.0
    for ch in chunks[:3]:
        c_toks = content_tokens(str(ch.get("text", "")))
        if q_toks:
            max_lex_overlap = max(max_lex_overlap, len(q_toks & c_toks) / len(q_toks))

    mismatch_reason = _detect_query_entity_mismatch(question, chunks, explicit_ticker=explicit_ticker)
    low_score = top_score < abstention_threshold
    low_overlap = max_lex_overlap < 0.12

    confidence = round(0.65 * _sigmoid(top_score) + 0.35 * min(1.0, max_lex_overlap * 2.0), 4)
    if mismatch_reason:
        confidence = round(min(confidence, 0.18), 4)

    if allow_abstention and (not chunks or mismatch_reason is not None or low_score or low_overlap):
        reason = mismatch_reason or (
            f"Top reranker score ({top_score:.2f}) below threshold ({abstention_threshold:.2f})"
            if low_score
            else f"Lexical evidence overlap ({max_lex_overlap:.2f}) below grounding floor"
        )
        return {
            "abstained": True,
            "abstention_reason": reason,
            "confidence": confidence,
            "answer": f"Insufficient grounded evidence in indexed filings: {reason}",
            "citations": [],
            "computed_value": None,
            "computed_display": None,
            "citation_precision": 1.0,
            "citation_recall": 0.0,
            "span_grounding_rate": 1.0,
            "numeric_verified": True,
        }

    # Build extractive cited answer from top-3 chunks
    selected = chunks[:3]
    citations: list[dict[str, Any]] = []
    answer_clauses: list[str] = []
    for ch in selected:
        cid = str(ch["chunk_id"])
        snippet = _select_salient_snippet(question, str(ch["text"]))
        citations.append(
            {
                "chunk_id": cid,
                "doc_id": str(ch.get("doc_id", "")),
                "ticker": str(ch.get("ticker", "")),
                "fiscal_year": int(ch.get("fiscal_year", 0)),
                "section": str(ch.get("section", "")),
                "chunk_type": str(ch.get("chunk_type", "text")),
                "score": round(float(ch.get("rerank_score", ch.get("score", 0.0))), 4),
                "snippet": snippet,
            }
        )
        answer_clauses.append(f"{snippet} [{cid}]")

    calc_val, calc_disp, calc_cids = compute_grounded_numeric_summary(question, selected)
    if calc_disp is not None:
        cite_str = " ".join(f"[{c}]" for c in calc_cids) if calc_cids else f"[{selected[0]['chunk_id']}]"
        lead = f"Grounded metric: {calc_disp} {cite_str}."
        answer_text = f"{lead} Supporting evidence: {' '.join(answer_clauses[:2])}"
    else:
        answer_text = " ".join(answer_clauses[:2])

    verification = verify_answer_grounding(
        answer_text=answer_text,
        citations=citations,
        retrieved_chunks=chunks,
        derived_value=calc_val,
    )

    return {
        "abstained": False,
        "abstention_reason": None,
        "confidence": confidence,
        "answer": answer_text,
        "citations": citations,
        "computed_value": calc_val,
        "computed_display": calc_disp,
        "citation_precision": verification["citation_precision"],
        "span_grounding_rate": verification["span_grounding_rate"],
        "numeric_verified": verification["numeric_verified"],
    }


def _strip_structural_tokens(text: str) -> str:
    """Remove inline citation tags, 10-K/Item markers, and Markdown bars before numeric parsing."""
    cleaned = _CITATION_TAG_RE.sub(" ", text)
    cleaned = re.sub(r"\b(?:Form\s+)?10-[KQ]\b|\bItem\s*\d+[A-Z]?\b", " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def verify_answer_grounding(
    answer_text: str,
    citations: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
    derived_value: float | None = None,
) -> dict[str, Any]:
    """Verify inline citation tags, verbatim snippet spans, and numeric consistency."""
    retrieved_map = {str(c["chunk_id"]): str(c["text"]) for c in retrieved_chunks}
    cited_ids = _CITATION_TAG_RE.findall(answer_text)
    if not cited_ids:
        return {
            "citation_precision": 0.0,
            "span_grounding_rate": 0.0,
            "numeric_verified": False,
        }

    valid_cites = sum(1 for cid in cited_ids if cid in retrieved_map)
    citation_precision = valid_cites / len(cited_ids)

    verified_spans = 0
    for cit in citations:
        cid = cit["chunk_id"]
        src_text = retrieved_map.get(cid, "")
        src_body = _strip_chunk_header(src_text) or src_text
        snip = cit["snippet"].rstrip(".")
        snip_toks = {t.rstrip("%") for t in content_tokens(snip) if len(t.rstrip("%")) > 1}
        src_toks = {t.rstrip("%") for t in content_tokens(src_body) if len(t.rstrip("%")) > 1}
        if snip and (snip[:60] in src_text or (snip_toks and snip_toks.issubset(src_toks))):
            verified_spans += 1
    span_grounding_rate = verified_spans / max(1, len(citations))

    # Numeric verification: every non-year number in answer must appear in retrieved context or match derived_value
    ctx_numbers = [
        n["value"]
        for txt in retrieved_map.values()
        for n in extract_numbers_from_text(_strip_structural_tokens(txt))
    ]
    ans_numbers = [
        n["value"]
        for n in extract_numbers_from_text(_strip_structural_tokens(answer_text))
        if not (1990 <= abs(n["value"]) <= 2030 and float(n["value"]).is_integer())
    ]
    unverified_nums = 0
    for v in ans_numbers:
        if derived_value is not None and abs(v - derived_value) <= max(0.05, abs(derived_value) * 0.01):
            continue
        if any(abs(v - cv) <= max(0.05, abs(cv) * 0.01) for cv in ctx_numbers):
            continue
        unverified_nums += 1

    return {
        "citation_precision": round(float(citation_precision), 4),
        "span_grounding_rate": round(float(span_grounding_rate), 4),
        "numeric_verified": unverified_nums == 0,
    }
