# NeuroRoute: API + built DAG UI in one container (D-028). Hugging Face Spaces (Docker)
# serves port 7860. Build from the staged folder, not the repo root:
#   make docker   (= scripts/stage_space.sh, which copies this file to deploy/space/, then
#                    docker build deploy/space)
#   make docker-run
#
# Needs in the build context (not in git; see docs/15-deployment.md):
#   artifacts/heads/neutral/<router run>/   trained router + ONNX encoder (~171 MB)
#   deploy/replay/sprout_demo.parquet       replay extract (training/data/export_replay_subset.py)
#   deploy/runs/<run>/report.json           training run reports for the Training tab

# ---- UI build ---------------------------------------------------------------------------
FROM node:20-slim AS ui
WORKDIR /app/ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
COPY config/base/dag_ui.yaml /app/config/base/dag_ui.yaml
RUN npm run build

# ---- runtime ----------------------------------------------------------------------------
FROM python:3.13-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs the container as uid 1000.
RUN useradd -m -u 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
# Editable: settings.REPO_ROOT resolves from the source tree, so config/ and data stay under /app.
RUN pip install --no-cache-dir -e ".[media]"

# Whisper "base" (config/base/modality.yaml) baked in, so the first audio query is fast.
ENV HF_HOME=/opt/hf
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')" \
    && chmod -R a+rX /opt/hf

COPY config/ config/
COPY docs/ docs/
COPY artifacts/ artifacts/
COPY deploy/replay/sprout_demo.parquet training/cache/sprout/sprout_demo.parquet
COPY deploy/replay/examples.json deploy/replay/examples.json
COPY deploy/runs/ runs/
COPY --from=ui /app/ui/dist ui/dist

# Read-only code and data under /app; everything written (spans, traces, answer cache)
# goes to /tmp. Replay is the default mode; live needs the passcode.
ENV NEUROROUTE_OUTPUT_ROOT=/tmp/neuroroute \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/v1/health')"
CMD ["uvicorn", "neuroroute.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
