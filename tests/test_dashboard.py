"""Streamlit AppTest smoke tests, cloud bundle budget, and decoupled import isolation."""

from __future__ import annotations

import subprocess
import sys

from streamlit.testing.v1 import AppTest

from src.utils.config import PROJECT_ROOT


def test_cloud_bundle_size_under_budget() -> None:
    app_data = PROJECT_ROOT / "app" / "data"
    total_bytes = sum(p.stat().st_size for p in app_data.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    assert total_mb <= 8.0, f"Cloud bundle {total_mb:.2f} MB exceeds 8.0 MB limit"
    assert (app_data / "cloud_reranker.onnx").exists()
    assert (app_data / "cloud_chunks.parquet").exists()
    assert (app_data / "preset_queries.parquet").exists()


def test_dashboard_decoupled_imports_without_heavy_training_deps() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import src.inference.engine; "
        "import src.models.grounding; "
        "import src.features.chunking; "
        "heavy = {'polars', 'duckdb', 'pandera', 'lightgbm', 'torch', 'transformers'}; "
        "found = heavy & set(sys.modules); "
        "assert not found, f'Heavy modules leaked into serving imports: {found}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_streamlit_apptest_all_tabs_and_playground_interaction() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

    # Switch playground to Live custom query mode and trigger a rerun
    for seg in at.segmented_control:
        if seg.key == "playground_mode":
            seg.set_value("Live custom query")
    at.run()
    assert not at.exception
