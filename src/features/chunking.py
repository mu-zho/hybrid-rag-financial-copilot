"""Shared offline-online text normalization, table-aware SEC/FinQA chunking, and feature extraction."""

from __future__ import annotations

import math
import re
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")
_COMMA_NUMBER_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"\$?\d+(?:\.\d+)?%?|[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")
_NUMBER_EXTRACT_RE = re.compile(
    r"(?P<neg>\()?(?P<curr>\$)?(?P<val>-?\d[\d,]*(?:\.\d+)?)(?P<close>\))?\s*(?P<unit>billion|million|thousand|%|percent|bps)?",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "by",
        "at",
        "from",
        "is",
        "was",
        "are",
        "were",
        "be",
        "been",
        "as",
        "that",
        "this",
        "it",
        "its",
        "what",
        "which",
        "how",
        "much",
        "many",
        "did",
        "does",
        "do",
        "what's",
        "total",
        "reported",
    }
)

_FINANCE_TERMS = frozenset(
    {
        "revenue",
        "revenues",
        "sales",
        "income",
        "profit",
        "margin",
        "operating",
        "ebitda",
        "cash",
        "assets",
        "liabilities",
        "debt",
        "equity",
        "eps",
        "diluted",
        "dividend",
        "capex",
        "research",
        "development",
        "rd",
        "growth",
        "yoy",
        "fiscal",
        "billion",
        "million",
        "segment",
        "gross",
        "net",
        "cost",
        "expense",
        "expenses",
        "tax",
        "volume",
        "transactions",
    }
)

CLOUD_FEATURE_NAMES: list[str] = [
    "bm25_norm",
    "dense_sim",
    "rrf_score",
    "inv_bm25_rank",
    "inv_dense_rank",
    "exact_ticker_match",
    "exact_fy_match",
    "token_jaccard",
    "query_term_coverage",
    "finance_term_overlap",
    "numeric_overlap",
    "is_table_chunk",
    "has_currency_or_pct",
    "chunk_len_norm",
]


def normalize_financial_text(text: str) -> str:
    """Normalize whitespace and non-ASCII quotes/dashes without altering numeric tokens."""
    cleaned = (
        text.replace("\u00a0", " ")
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def tokenize_financial(text: str) -> list[str]:
    """Tokenize financial text while preserving decimals, percentages, tickers, and fiscal years."""
    normalized = _COMMA_NUMBER_RE.sub("", normalize_financial_text(text).lower())
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.lstrip("$")
        if cleaned:
            tokens.append(cleaned)
    return tokens


def content_tokens(text: str) -> set[str]:
    """Return non-stopword normalized financial tokens for overlap checks."""
    return {t for t in tokenize_financial(text) if t not in _STOPWORDS and len(t) > 1}


def extract_numbers_from_text(text: str) -> list[dict[str, Any]]:
    """Extract numeric mentions with normalized values and detected units."""
    results: list[dict[str, Any]] = []
    for m in _NUMBER_EXTRACT_RE.finditer(text):
        raw_val = m.group("val").replace(",", "")
        try:
            num = float(raw_val)
        except ValueError:
            continue
        if m.group("neg") and m.group("close"):
            num = -abs(num)
        unit = (m.group("unit") or "").lower()
        results.append(
            {
                "value": num,
                "unit": unit,
                "has_currency": bool(m.group("curr")),
                "raw": m.group(0).strip(),
            }
        )
    return results


def detect_sec_section(text: str) -> str:
    """Identify standard SEC Form 10-K section labels from heading or paragraph text."""
    head = normalize_financial_text(text)[:180].lower()
    if re.search(r"\bitem\s*1a\b|risk factors", head):
        return "Item 1A (Risk Factors)"
    if re.search(r"\bitem\s*7a\b|quantitative and qualitative disclosures", head):
        return "Item 7A (Market Risk)"
    if re.search(r"\bitem\s*7\b|management.{0,6}s discussion and analysis", head):
        return "Item 7 (MD&A)"
    if re.search(r"\bitem\s*8\b|financial statements and supplementary data", head):
        return "Item 8 (Financials)"
    if re.search(r"\bitem\s*1\b", head) and "1a" not in head and "10" not in head:
        return "Item 1 (Business)"
    return ""


def detect_unit_scale(context_text: str) -> tuple[str, float]:
    """Detect reporting scale cues such as 'in millions' or 'in billions'."""
    low = context_text.lower()
    if "in billions" in low or "($ in billions)" in low:
        return "in billions", 1e9
    if "in millions" in low or "($ in millions)" in low or "(millions" in low:
        return "in millions", 1e6
    if "in thousands" in low or "($ in thousands)" in low:
        return "in thousands", 1e3
    return "reported units", 1.0


def _table_to_markdown_chunks(
    rows: list[list[str]],
    ticker: str,
    fiscal_year: int,
    section: str,
    table_title: str,
    unit_label: str,
    max_words: int = 220,
) -> list[str]:
    """Format an HTML table into compact Markdown chunks preserving column headers on every split."""
    if len(rows) < 2:
        return []
    max_cols = max(len(r) for r in rows)
    if max_cols < 2:
        return []
    padded = [r + [""] * (max_cols - len(r)) for r in rows]
    # Drop spacer columns that are empty in >85% of rows (common in SEC HTML layout tables)
    keep_cols = [
        c_idx
        for c_idx in range(max_cols)
        if sum(1 for r in padded if r[c_idx].strip()) >= max(2, int(0.15 * len(padded)))
    ]
    if len(keep_cols) < 2:
        return []
    compact_rows = [[r[c_idx] for c_idx in keep_cols] for r in padded]
    # Merge standalone '$' cells into the following numeric cell
    cleaned_rows: list[list[str]] = []
    for r in compact_rows:
        merged: list[str] = []
        skip = False
        for ci, cell in enumerate(r):
            if skip:
                skip = False
                continue
            if cell.strip() == "$" and ci + 1 < len(r) and r[ci + 1].strip():
                merged.append(f"${r[ci + 1].strip()}")
                skip = True
            else:
                merged.append(cell.strip())
        if any(merged):
            cleaned_rows.append(merged)
    if len(cleaned_rows) < 2:
        return []

    max_c = max(len(r) for r in cleaned_rows)
    norm_rows = [r + [""] * (max_c - len(r)) for r in cleaned_rows]
    header_row = norm_rows[0]
    if not any(cell for cell in header_row) and len(norm_rows) > 2:
        header_row = norm_rows[1]
        data_rows = norm_rows[2:]
    else:
        data_rows = norm_rows[1:]
    if not data_rows:
        return []

    header_line = "| " + " | ".join(c if c else "-" for c in header_row) + " |"
    sep_line = "| " + " | ".join("---" for _ in header_row) + " |"
    prefix = f"[{ticker} FY{fiscal_year} | {section} | {table_title} | {unit_label}]"

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_words = len(prefix.split()) + len(header_line.split())
    for r in data_rows:
        row_str = "| " + " | ".join(c if c else "-" for c in r) + " |"
        row_words = len(row_str.split())
        if cur_lines and cur_words + row_words > max_words:
            chunks.append("\n".join([prefix, header_line, sep_line, *cur_lines]))
            cur_lines = [row_str]
            cur_words = len(prefix.split()) + len(header_line.split()) + row_words
        else:
            cur_lines.append(row_str)
            cur_words += row_words
    if cur_lines:
        chunks.append("\n".join([prefix, header_line, sep_line, *cur_lines]))
    return chunks


def _select_evenly(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Subsample a list evenly while preserving document order."""
    if len(items) <= cap:
        return items
    if cap <= 0:
        return []
    step = len(items) / cap
    return [items[int(i * step)] for i in range(cap)]


def parse_sec_html_to_chunks(
    html_bytes: bytes,
    ticker: str,
    sector: str,
    fiscal_year: int,
    filing_date: str,
    accession_number: str,
    max_chunks: int = 450,
    target_words: int = 260,
    overlap_words: int = 40,
    min_words: int = 28,
) -> list[dict[str, Any]]:
    """Parse an SEC 10-K HTML filing into section-aware text and header-preserving table chunks."""
    from lxml import html as lxml_html

    doc = lxml_html.fromstring(html_bytes)
    for elem in list(doc.iter()):
        tag = str(elem.tag).lower()
        local = tag.split("}")[-1]
        if local in {"script", "style", "noscript", "hidden", "header"} or "ix:hidden" in tag or "ix:header" in tag:
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)
            continue
        style_attr = (elem.attrib.get("style") or "").replace(" ", "").lower()
        if "display:none" in style_attr:
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)

    current_section = "General"
    recent_headings: list[str] = []
    narrative_buffer: list[str] = []
    raw_table_chunks: list[dict[str, Any]] = []
    raw_text_chunks: list[dict[str, Any]] = []

    def _flush_narrative() -> None:
        nonlocal narrative_buffer
        if not narrative_buffer:
            return
        words = " ".join(narrative_buffer).split()
        narrative_buffer = []
        if len(words) < min_words:
            return
        stride = max(60, target_words - overlap_words)
        start = 0
        while start < len(words):
            window = words[start : start + target_words]
            if len(window) < min_words and raw_text_chunks:
                break
            body = " ".join(window)
            text = f"[{ticker} FY{fiscal_year} | {current_section}] {body}"
            raw_text_chunks.append(
                {
                    "text": text,
                    "section": current_section,
                    "chunk_type": "text",
                    "has_table_header": False,
                    "unit_scale": "reported units",
                }
            )
            if start + target_words >= len(words):
                break
            start += stride

    block_tags = {"table", "p", "div", "h1", "h2", "h3", "h4", "li"}
    child_block_tags = {"table", "p", "div", "h1", "h2", "h3", "h4", "li"}
    for elem in doc.iter():
        if not isinstance(elem.tag, str):
            continue
        local = elem.tag.split("}")[-1].lower()
        if local not in block_tags:
            continue
        # Only process leaf <div> blocks so wrapper containers do not duplicate child paragraphs/tables
        if local == "div":
            has_block_child = any(
                isinstance(ch.tag, str) and ch.tag.split("}")[-1].lower() in child_block_tags
                for ch in elem
            )
            if has_block_child:
                continue
        # Skip nested paragraphs/headers inside tables (tables are handled holistically)
        if local != "table":
            in_table = False
            anc = elem.getparent()
            while anc is not None:
                if isinstance(anc.tag, str) and anc.tag.split("}")[-1].lower() == "table":
                    in_table = True
                    break
                anc = anc.getparent()
            if in_table:
                continue

        if local == "table":
            _flush_narrative()
            rows: list[list[str]] = []
            for tr in elem.xpath(".//tr"):
                cells = [
                    normalize_financial_text(" ".join(cell.itertext()))
                    for cell in tr.xpath("./th|./td")
                ]
                non_empty = [c for c in cells if c]
                if non_empty:
                    rows.append([c for c in cells if c != "" or len(cells) <= 12])
            flat_text = " ".join(" ".join(r) for r in rows)
            if len(rows) < 2 or len(flat_text.split()) < 14:
                continue
            heading_ctx = " | ".join(recent_headings[-2:]) if recent_headings else "Financial Table"
            unit_label, _ = detect_unit_scale(heading_ctx + " " + flat_text[:280])
            md_chunks = _table_to_markdown_chunks(
                rows=rows,
                ticker=ticker,
                fiscal_year=fiscal_year,
                section=current_section,
                table_title=heading_ctx[:100],
                unit_label=unit_label,
            )
            for md in md_chunks:
                raw_table_chunks.append(
                    {
                        "text": md,
                        "section": current_section,
                        "chunk_type": "table",
                        "has_table_header": True,
                        "unit_scale": unit_label,
                    }
                )
            continue

        txt = normalize_financial_text(" ".join(elem.itertext()))
        if not txt or len(txt) < 4:
            continue
        sec_hit = detect_sec_section(txt)
        if sec_hit and len(txt.split()) <= 20:
            _flush_narrative()
            current_section = sec_hit
        if local in {"h1", "h2", "h3", "h4"} or (len(txt.split()) <= 16 and not txt.endswith(".")):
            recent_headings.append(txt[:90])
            if len(recent_headings) > 3:
                recent_headings = recent_headings[-3:]
        narrative_buffer.append(txt)
        if sum(len(x.split()) for x in narrative_buffer) >= target_words * 3:
            _flush_narrative()

    _flush_narrative()

    # Keep all financial/MD&A tables up to 60% of budget, and fill remainder evenly with text chunks
    table_budget = min(len(raw_table_chunks), int(max_chunks * 0.60))
    selected_tables = _select_evenly(raw_table_chunks, table_budget)
    text_budget = max_chunks - len(selected_tables)
    selected_texts = _select_evenly(raw_text_chunks, text_budget)
    combined = selected_tables + selected_texts

    final_chunks: list[dict[str, Any]] = []
    for idx, ch in enumerate(combined):
        toks = tokenize_financial(ch["text"])
        nums = extract_numbers_from_text(ch["text"])
        final_chunks.append(
            {
                "chunk_id": f"SEC_{ticker}_{fiscal_year}_{idx:04d}",
                "corpus": "sec_10k",
                "split": "corpus",
                "doc_id": f"{ticker}_FY{fiscal_year}",
                "ticker": ticker,
                "sector": sector,
                "fiscal_year": int(fiscal_year),
                "filing_date": filing_date,
                "accession_number": accession_number,
                "section": ch["section"],
                "chunk_type": ch["chunk_type"],
                "has_table_header": bool(ch["has_table_header"]),
                "unit_scale": ch["unit_scale"],
                "gold_key": f"sec_{idx:04d}",
                "text": ch["text"],
                "token_count": len(toks),
                "char_count": len(ch["text"]),
                "numeric_count": len(nums),
            }
        )
    return final_chunks


def parse_finqa_record_to_chunks(
    record: dict[str, Any],
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Parse a FinQA document page into sentence and header-preserving table-row chunks."""
    filename = str(record["filename"])
    parts = filename.split("/")
    ticker = parts[0].upper() if parts else "UNK"
    try:
        fiscal_year = int(parts[1]) if len(parts) > 1 else 2020
    except ValueError:
        fiscal_year = 2020

    chunks: list[dict[str, Any]] = []
    gold_key_to_chunk_id: dict[str, str] = {}

    all_texts = list(record.get("pre_text", [])) + list(record.get("post_text", []))
    for idx, raw_sent in enumerate(all_texts):
        cleaned = normalize_financial_text(str(raw_sent))
        if not cleaned:
            continue
        gold_key = f"text_{idx}"
        chunk_id = f"FINQA_{split}_{filename.replace('/', '_')}_{gold_key}"
        text = f"[{ticker} FY{fiscal_year} | Page {filename} | Text] {cleaned}"
        toks = tokenize_financial(text)
        nums = extract_numbers_from_text(text)
        chunks.append(
            {
                "chunk_id": chunk_id,
                "corpus": "finqa",
                "split": split,
                "doc_id": filename,
                "ticker": ticker,
                "sector": "FinQA_Corporate",
                "fiscal_year": fiscal_year,
                "filing_date": f"{fiscal_year}-12-31",
                "accession_number": filename,
                "section": "FinQA Narrative",
                "chunk_type": "text",
                "has_table_header": False,
                "unit_scale": detect_unit_scale(cleaned)[0],
                "gold_key": gold_key,
                "text": text,
                "token_count": len(toks),
                "char_count": len(text),
                "numeric_count": len(nums),
            }
        )
        gold_key_to_chunk_id[gold_key] = chunk_id

    table = record.get("table", [])
    if table:
        headers = [normalize_financial_text(str(h)) or f"col_{i}" for i, h in enumerate(table[0])]
        header_line = " | ".join(headers)
        unit_label, _ = detect_unit_scale(header_line + " " + " ".join(str(x) for x in all_texts[:5]))
        for r_idx, row in enumerate(table[1:], start=1):
            cells = [normalize_financial_text(str(c)) for c in row]
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i}'}: {val}"
                for i, val in enumerate(cells)
                if val
            ]
            if not pairs:
                continue
            gold_key = f"table_{r_idx}"
            chunk_id = f"FINQA_{split}_{filename.replace('/', '_')}_{gold_key}"
            text = (
                f"[{ticker} FY{fiscal_year} | Page {filename} | Table ({unit_label})] "
                f"Columns: {header_line} || " + "; ".join(pairs)
            )
            toks = tokenize_financial(text)
            nums = extract_numbers_from_text(text)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "corpus": "finqa",
                    "split": split,
                    "doc_id": filename,
                    "ticker": ticker,
                    "sector": "FinQA_Corporate",
                    "fiscal_year": fiscal_year,
                    "filing_date": f"{fiscal_year}-12-31",
                    "accession_number": filename,
                    "section": "FinQA Table",
                    "chunk_type": "table",
                    "has_table_header": True,
                    "unit_scale": unit_label,
                    "gold_key": gold_key,
                    "text": text,
                    "token_count": len(toks),
                    "char_count": len(text),
                    "numeric_count": len(nums),
                }
            )
            gold_key_to_chunk_id[gold_key] = chunk_id

    return chunks, gold_key_to_chunk_id


def compute_query_chunk_features(
    query: str,
    chunk_text: str,
    bm25_score: float,
    bm25_rank: int,
    dense_sim: float,
    dense_rank: int,
    rrf_score: float,
    chunk_ticker: str = "",
    chunk_fy: int = 0,
    is_table_chunk: bool = False,
) -> list[float]:
    """Compute the 14 deterministic offline-online reranker features in exact order."""
    q_toks = content_tokens(query)
    c_toks = content_tokens(chunk_text)
    union_len = len(q_toks | c_toks)
    inter = q_toks & c_toks
    jaccard = len(inter) / union_len if union_len > 0 else 0.0
    q_cov = len(inter) / len(q_toks) if q_toks else 0.0
    fin_overlap = len(inter & _FINANCE_TERMS) / max(1, len(q_toks & _FINANCE_TERMS))

    q_nums = {round(n["value"], 2) for n in extract_numbers_from_text(query)}
    c_nums = {round(n["value"], 2) for n in extract_numbers_from_text(chunk_text)}
    num_overlap = len(q_nums & c_nums) / max(1, len(q_nums)) if q_nums else 0.0

    q_low = query.lower()
    ticker_hit = 1.0 if chunk_ticker and re.search(rf"\b{re.escape(chunk_ticker.lower())}\b", q_low) else 0.0
    fy_hit = 1.0 if chunk_fy and str(chunk_fy) in q_low else 0.0
    has_curr_pct = 1.0 if ("$" in chunk_text or "%" in chunk_text) else 0.0
    c_len_norm = min(1.0, len(chunk_text.split()) / 300.0)

    return [
        float(math.log1p(max(0.0, bm25_score))),
        float(dense_sim),
        float(rrf_score),
        float(1.0 / (1.0 + max(0, bm25_rank))),
        float(1.0 / (1.0 + max(0, dense_rank))),
        float(ticker_hit),
        float(fy_hit),
        float(jaccard),
        float(q_cov),
        float(fin_overlap),
        float(num_overlap),
        1.0 if is_table_chunk else 0.0,
        float(has_curr_pct),
        float(c_len_norm),
    ]
