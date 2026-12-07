# NeuroRoute — the commands anyone needs.
# Windows: run these under Git Bash, or copy the command bodies.
# Python tooling is uv (https://docs.astral.sh/uv/): every command runs in the project's
# .venv through `uv run`, so nothing needs activating.

RUN := uv run

.PHONY: help install sync-all lock fmt lint types test test-all bench serve ui clean check stage-space docker docker-run deploy smoke upload-inputs

help:
	@echo "install    uv sync (dev group + bench extra) + pre-commit hooks"
	@echo "sync-all   uv sync with every extra (train, media, bench)"
	@echo "lock       re-resolve uv.lock after editing dependencies"
	@echo "fmt        ruff format + autofix"
	@echo "lint       ruff check"
	@echo "types      mypy strict on src/"
	@echo "test       unit + contract (fast, no network)"
	@echo "test-all   + golden (needs cassettes)"
	@echo "check      lint + types + test   <- run before every commit"
	@echo "bench      full benchmark against all baselines"
	@echo "serve      run the API with reload"
	@echo "ui         live DAG UI on http://localhost:5199 (docs/14)"

install:
	uv sync --extra bench
	$(RUN) pre-commit install

sync-all:
	uv sync --all-extras

lock:
	uv lock

fmt:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

types:
	$(RUN) mypy src/neuroroute

test:
	$(RUN) pytest tests/unit tests/contract

test-all:
	NEUROROUTE_CASSETTE=replay $(RUN) pytest tests/unit tests/contract tests/golden

# The pre-commit gate from docs/06-coding-patterns.md.
check: lint types test

bench:
	NEUROROUTE_CASSETTE=replay $(RUN) python -m bench.runners.run --systems all

serve:
	$(RUN) uvicorn neuroroute.api.app:create_app --factory --reload

# docs/14-dag-ui.md
ui:
	cd ui && npm install --no-audit --no-fund && npm run dev

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

# docs/15-deployment.md (D-028)
stage-space:
	$(RUN) scripts/stage_space.sh

docker: stage-space
	docker build -t neuroroute deploy/space

docker-run:
	docker run --rm -p 7860:7860 -e OPENROUTER_API_KEY -e NEUROROUTE_LIVE_PASSCODE neuroroute

# Manual Cloud Run deploy; CI does the same on every push to main (D-031).
deploy: stage-space
	scripts/deploy_cloudrun.sh

smoke:
	scripts/smoke_test.sh "$$(. deploy/cloudrun/cloudrun.env && gcloud run services describe $$SERVICE --project $$PROJECT --region $$REGION --format='value(status.url)')"

# Re-upload router / replay extract / run reports to the bucket CI builds from.
upload-inputs:
	$(RUN) scripts/upload_build_inputs.sh
