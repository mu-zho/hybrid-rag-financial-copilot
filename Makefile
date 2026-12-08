.PHONY: setup ingest validate train benchmark drift figures api dashboard lint test

setup:
	uv sync --all-groups

ingest:
	uv run python -m src.data.ingest

validate:
	uv run python -m src.data.validate

train:
	uv run python -m src.models.train_pipeline

benchmark:
	uv run python -m src.benchmarks.latency_profiler

drift:
	uv run python -m src.monitoring.drift_audit

figures:
	uv run python -m src.reporting.build_figures

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	uv run streamlit run app/dashboard.py

lint:
	uv run ruff check .

test:
	uv run pytest -v
