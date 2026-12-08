"""Data quality, Pandera audit, and cloud slice contract tests."""

from __future__ import annotations

import pyarrow.parquet as pq

from src.features.chunking import (
    CLOUD_FEATURE_NAMES,
    _table_to_markdown_chunks,
    detect_sec_section,
    detect_unit_scale,
    extract_numbers_from_text,
    parse_finqa_record_to_chunks,
    tokenize_financial,
)
from src.utils.config import PROJECT_ROOT, load_json_file


def test_data_quality_audit_contracts() -> None:
    audit = load_json_file(PROJECT_ROOT / "reports" / "data_quality_audit.json")
    assert audit["pandera_schemas_passed"] == 3
    assert audit["sec_10k"]["total_filings"] == 60
    assert audit["sec_10k"]["unique_tickers"] == 30
    assert audit["sec_10k"]["missing_table_headers"] == 0
    assert audit["sec_10k"]["text_chunks"] > 1000
    assert audit["sec_10k"]["table_chunks"] > 1000
    assert audit["finqa"]["missing_table_headers"] == 0
    assert audit["finqa"]["orphan_gold_queries"] == 0
    assert audit["sec_xbrl_qa"]["orphan_gold_queries"] == 0
    assert len(audit["sectors"]) == 6


def test_cloud_chunks_schema_and_uniqueness() -> None:
    tbl = pq.read_table(PROJECT_ROOT / "app" / "data" / "cloud_chunks.parquet")
    rows = tbl.to_pylist()
    assert len(rows) >= 1000
    cids = [r["chunk_id"] for r in rows]
    assert len(cids) == len(set(cids))
    assert all(isinstance(r["text"], str) and len(r["text"]) > 10 for r in rows)
    assert all(r["chunk_type"] in {"text", "table"} for r in rows)


def test_financial_tokenizer_and_parsers() -> None:
    toks = tokenize_financial("AAPL FY2024 total net sales reached $391,035 million (+2.0%).")
    assert "aapl" in toks
    assert "fy2024" in toks
    assert "391035" in toks
    assert "2.0%" in toks

    nums = extract_numbers_from_text("Operating margin rose 15.4% to $123,216 million vs (0.3).")
    vals = [n["value"] for n in nums]
    assert 15.4 in vals
    assert 123216.0 in vals
    assert -0.3 in vals

    assert detect_sec_section("Item 1A. Risk Factors") == "Item 1A (Risk Factors)"
    assert detect_sec_section("Item 7. Management's Discussion and Analysis") == "Item 7 (MD&A)"
    unit_lbl, scale = detect_unit_scale("Consolidated Statements of Income (in millions)")
    assert unit_lbl == "in millions"
    assert scale == 1e6
    assert len(CLOUD_FEATURE_NAMES) == 14


def test_table_compaction_and_finqa_chunk_mapping() -> None:
    rows = [
        ["Metric", "", "$", "2024", "", "$", "2023"],
        ["Revenue", "", "$", "120,000", "", "$", "100,000"],
        ["Net Income", "", "$", "25,000", "", "$", "20,000"],
    ]
    md = _table_to_markdown_chunks(
        rows=rows,
        ticker="TEST",
        fiscal_year=2024,
        section="Item 8 (Financials)",
        table_title="Income Statement",
        unit_label="in millions",
    )
    assert len(md) == 1
    assert "$120,000" in md[0]
    assert "| Metric |" in md[0]

    rec = {
        "filename": "AAPL/2024/page_10.pdf",
        "pre_text": ["Net sales grew in fiscal 2024."],
        "post_text": ["Services reached a record high."],
        "table": [["Segment", "2024"], ["Products", "$294,866"]],
    }
    chunks, key_map = parse_finqa_record_to_chunks(rec, split="test")
    assert "text_0" in key_map and "text_1" in key_map and "table_1" in key_map
    tbl_chunk = next(c for c in chunks if c["gold_key"] == "table_1")
    assert tbl_chunk["has_table_header"] is True
    assert "Columns: Segment | 2024" in tbl_chunk["text"]
