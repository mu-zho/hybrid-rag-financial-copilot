"""Deliverable parity, 9-page CanonicalDeck PDF, copy hygiene, and repo cleanliness tests."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from src.utils.config import PROJECT_ROOT, load_json_file

EXPECTED_FIGURES = [
    "ablation_quality_pareto.png",
    "grounding_faithfulness_funnel.png",
    "corpus_sec_finqa_coverage.png",
    "retrieval_faiss_ann_benchmark.png",
    "reranker_grounding_abstention.png",
    "onnx_latency_and_drift.png",
]

FORBIDDEN_STRINGS = [
    "\u2014",
    "anti-slop",
    "antislop",
    "humanize",
    "ai-powered",
    "ai powered",
    "next generation",
    "next-generation",
    "revolutionary",
    "cutting edge",
    "cutting-edge",
    "game changer",
]


def test_figures_and_pdf_exist_with_expected_page_count() -> None:
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    for fname in EXPECTED_FIGURES:
        p = fig_dir / fname
        assert p.exists(), f"Missing static figure: {p}"
        assert p.stat().st_size > 20_000

    pdf_path = PROJECT_ROOT / "docs" / "Hybrid_RAG_Financial_Copilot_Case_Study.pdf"
    assert pdf_path.exists()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 9
    full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "\u2014" not in full_pdf_text


def test_single_source_of_truth_parity_between_json_and_readme() -> None:
    metrics = load_json_file(PROJECT_ROOT / "reports" / "metrics_summary.json")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    dq = metrics["data_quality"]
    gf = metrics["grounding_and_faithfulness"]
    assert f"{dq['sec_10k']['total_filings']}" in readme
    assert f"{dq['sec_10k']['unique_tickers']}" in readme
    assert f"{dq['finqa']['test_queries']:,}" in readme
    assert f"{gf['citation_precision'] * 100:.1f}%" in readme
    assert f"{gf['abstention_f1'] * 100:.1f}%" in readme

    for fig in EXPECTED_FIGURES:
        assert f"reports/figures/{fig}" in readme


def test_readme_key_engineering_decisions_inline_wide_figures() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    for idx, fname in [
        ("### 1.", "corpus_sec_finqa_coverage.png"),
        ("### 2.", "retrieval_faiss_ann_benchmark.png"),
        ("### 3.", "reranker_grounding_abstention.png"),
        ("### 4.", "onnx_latency_and_drift.png"),
    ]:
        assert idx in readme
        assert f'src="reports/figures/{fname}" width="100%"' in readme


def test_copy_hygiene_and_repo_cleanliness() -> None:
    pyproject_txt = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "reportlab" not in pyproject_txt

    gitignore_txt = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/docs/INTERVIEW_GUIDE.md" in gitignore_txt

    for forbidden_dir in (".agents", "AGENTS.md", "PORTFOLIO_ROADMAP.md", "DESIGN.md"):
        assert not (PROJECT_ROOT / forbidden_dir).exists()

    scan_paths: list[Path] = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "app" / "dashboard.py",
        *list((PROJECT_ROOT / "src").rglob("*.py")),
    ]
    for p in scan_paths:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p}"
        low = txt.lower()
        for bad in FORBIDDEN_STRINGS[1:]:
            assert bad not in low, f"Forbidden phrase '{bad}' found in {p}"
