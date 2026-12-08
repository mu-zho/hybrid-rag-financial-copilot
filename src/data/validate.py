"""DuckDB and Pandera data quality, table-header integrity, and split-isolation audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandera.polars as pa
import polars as pl

from src.utils.config import PROJECT_ROOT, load_config, save_json_atomic

CHUNK_SCHEMA = pa.DataFrameSchema(
    {
        "chunk_id": pa.Column(str, unique=True, nullable=False),
        "corpus": pa.Column(str, pa.Check.isin(["sec_10k", "finqa"]), nullable=False),
        "doc_id": pa.Column(str, nullable=False),
        "ticker": pa.Column(str, nullable=False),
        "fiscal_year": pa.Column(int, pa.Check.ge(1995), nullable=False),
        "chunk_type": pa.Column(str, pa.Check.isin(["text", "table"]), nullable=False),
        "has_table_header": pa.Column(bool, nullable=False),
        "text": pa.Column(str, pa.Check.str_length(min_value=5), nullable=False),
        "token_count": pa.Column(int, pa.Check.gt(0), nullable=False),
    },
    coerce=False,
)

FILING_SCHEMA = pa.DataFrameSchema(
    {
        "ticker": pa.Column(str, nullable=False),
        "sector": pa.Column(str, nullable=False),
        "fiscal_year": pa.Column(int, pa.Check.ge(2020), nullable=False),
        "fy_slot": pa.Column(str, pa.Check.isin(["prior_fy", "latest_fy"]), nullable=False),
        "chunk_count": pa.Column(int, pa.Check.gt(10), nullable=False),
    },
    coerce=False,
)


def validate_corpus(config_path: Path | None = None) -> dict[str, Any]:
    """Run DuckDB and Pandera audits across processed SEC 10-K, XBRL, and FinQA tables."""
    load_config(config_path)
    proc_dir = PROJECT_ROOT / "data" / "processed"

    sec_chunks = pl.read_parquet(proc_dir / "sec_chunks.parquet")
    finqa_chunks = pl.read_parquet(proc_dir / "finqa_chunks.parquet")
    finqa_queries = pl.read_parquet(proc_dir / "finqa_queries.parquet")
    xbrl_queries = pl.read_parquet(proc_dir / "sec_xbrl_queries.parquet")
    abstention_probes = pl.read_parquet(proc_dir / "abstention_probes.parquet")
    filing_meta = pl.read_parquet(proc_dir / "filing_metadata.parquet")

    CHUNK_SCHEMA.validate(sec_chunks)
    CHUNK_SCHEMA.validate(finqa_chunks)
    FILING_SCHEMA.validate(filing_meta)

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'")
    sec_p = str((proc_dir / "sec_chunks.parquet").as_posix())
    fin_p = str((proc_dir / "finqa_chunks.parquet").as_posix())
    fq_p = str((proc_dir / "finqa_queries.parquet").as_posix())
    xq_p = str((proc_dir / "sec_xbrl_queries.parquet").as_posix())
    fm_p = str((proc_dir / "filing_metadata.parquet").as_posix())

    sec_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_chunks,
            SUM(CASE WHEN chunk_type = 'table' THEN 1 ELSE 0 END) AS table_chunks,
            SUM(CASE WHEN chunk_type = 'table' AND NOT has_table_header THEN 1 ELSE 0 END) AS missing_table_headers,
            SUM(token_count) AS total_tokens,
            ROUND(AVG(token_count), 2) AS avg_tokens,
            COUNT(DISTINCT ticker) AS tickers,
            COUNT(DISTINCT doc_id) AS filings
        FROM read_parquet('{sec_p}')
        """
    ).fetchone()

    fin_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_chunks,
            SUM(CASE WHEN chunk_type = 'table' THEN 1 ELSE 0 END) AS table_chunks,
            SUM(CASE WHEN chunk_type = 'table' AND NOT has_table_header THEN 1 ELSE 0 END) AS missing_table_headers,
            COUNT(DISTINCT doc_id) AS unique_pages,
            SUM(token_count) AS total_tokens
        FROM read_parquet('{fin_p}')
        """
    ).fetchone()

    split_overlap = con.execute(
        f"""
        WITH dev_q AS (SELECT query_id, doc_id FROM read_parquet('{fq_p}') WHERE split = 'dev'),
             test_q AS (SELECT query_id, doc_id FROM read_parquet('{fq_p}') WHERE split = 'test')
        SELECT
            (SELECT COUNT(*) FROM dev_q) AS dev_queries,
            (SELECT COUNT(*) FROM test_q) AS test_queries,
            (SELECT COUNT(*) FROM dev_q INNER JOIN test_q USING (query_id)) AS overlapping_query_ids,
            (SELECT COUNT(DISTINCT dev_q.doc_id) FROM dev_q INNER JOIN test_q USING (doc_id)) AS overlapping_doc_ids
        """
    ).fetchone()

    sector_counts = con.execute(
        f"""
        SELECT sector, COUNT(DISTINCT ticker) AS companies, COUNT(*) AS filings, SUM(chunk_count) AS chunks,
               ROUND(SUM(html_mb), 2) AS raw_html_mb
        FROM read_parquet('{fm_p}')
        GROUP BY sector
        ORDER BY sector
        """
    ).fetchall()

    xbrl_breakdown = con.execute(
        f"""
        SELECT query_type, COUNT(*) AS query_count
        FROM read_parquet('{xq_p}')
        GROUP BY query_type
        ORDER BY query_count DESC
        """
    ).fetchall()

    # Verify 100% referential integrity of gold_chunk_ids
    sec_cid_set = set(sec_chunks["chunk_id"].to_list())
    fin_cid_set = set(finqa_chunks["chunk_id"].to_list())
    orphan_finqa = sum(
        1
        for gids in finqa_queries["gold_chunk_ids"].to_list()
        if not gids or any(gid not in fin_cid_set for gid in gids)
    )
    orphan_xbrl = sum(
        1
        for gids in xbrl_queries["gold_chunk_ids"].to_list()
        if not gids or any(gid not in sec_cid_set for gid in gids)
    )

    assert sec_stats[2] == 0, "SEC table chunks missing preserved headers"
    assert fin_stats[2] == 0, "FinQA table chunks missing preserved headers"
    assert split_overlap[2] == 0, "FinQA dev/test query_id leakage detected"
    assert orphan_finqa == 0, f"Found {orphan_finqa} FinQA queries with orphan gold chunks"
    assert orphan_xbrl == 0, f"Found {orphan_xbrl} XBRL queries with orphan gold chunks"

    audit: dict[str, Any] = {
        "pandera_schemas_passed": 3,
        "sec_10k": {
            "total_filings": int(sec_stats[6]),
            "unique_tickers": int(sec_stats[5]),
            "total_chunks": int(sec_stats[0]),
            "table_chunks": int(sec_stats[1]),
            "text_chunks": int(sec_stats[0] - sec_stats[1]),
            "missing_table_headers": int(sec_stats[2]),
            "total_tokens": int(sec_stats[3]),
            "avg_tokens_per_chunk": float(sec_stats[4]),
            "total_raw_html_mb": round(float(filing_meta["html_mb"].sum()), 2),
        },
        "finqa": {
            "total_chunks": int(fin_stats[0]),
            "table_chunks": int(fin_stats[1]),
            "text_chunks": int(fin_stats[0] - fin_stats[1]),
            "missing_table_headers": int(fin_stats[2]),
            "unique_pages": int(fin_stats[3]),
            "total_tokens": int(fin_stats[4]),
            "dev_queries": int(split_overlap[0]),
            "test_queries": int(split_overlap[1]),
            "overlapping_query_ids": int(split_overlap[2]),
            "overlapping_doc_ids": int(split_overlap[3]),
            "orphan_gold_queries": int(orphan_finqa),
        },
        "sec_xbrl_qa": {
            "total_queries": int(xbrl_queries.height),
            "orphan_gold_queries": int(orphan_xbrl),
            "by_query_type": {str(r[0]): int(r[1]) for r in xbrl_breakdown},
        },
        "abstention_probes": {
            "total_queries": int(abstention_probes.height),
        },
        "sectors": [
            {
                "sector": str(r[0]),
                "companies": int(r[1]),
                "filings": int(r[2]),
                "chunks": int(r[3]),
                "raw_html_mb": float(r[4]),
            }
            for r in sector_counts
        ],
    }

    save_json_atomic(audit, PROJECT_ROOT / "reports" / "data_quality_audit.json")
    print(f"[validate] Passed all contracts: {audit['sec_10k']['total_chunks']} SEC chunks, {audit['finqa']['total_chunks']} FinQA chunks, {audit['sec_xbrl_qa']['total_queries']} XBRL QA")
    return audit


if __name__ == "__main__":
    validate_corpus()
