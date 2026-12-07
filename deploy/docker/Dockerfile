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
#
# Stages (D-042): `base` = code, dependencies, config and UI, no private data. Pull requests
# build and scan it from a plain checkout:
#   docker build -f deploy/docker/Dockerfile --target base .
# The default (last) stage adds the router and replay data; only the deploy builds it.
# Images are pinned by digest; Dependabot (.github/dependabot.yml) proposes updates.

# ---- uv binary --------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

# ---- UI build ---------------------------------------------------------------------------
FROM node:26-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389 AS ui
WORKDIR /app/ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
COPY config/base/dag_ui.yaml /app/config/base/dag_ui.yaml
RUN npm run build

# ---- base: everything except private data ----------------------------------------------
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS base
# Security patches (D-042): upgrade the OS packages the pinned image shipped with (openssl,
# libzstd, ... get Debian security fixes), and remove the image's own pip, whose bundled
# packages (urllib3, msgpack, setuptools) carried known CVEs. The app never uses it: it
# runs from uv's /opt/venv, built from uv.lock.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends tesseract-ocr ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip

# Hugging Face Spaces runs the container as uid 1000.
RUN useradd -m -u 1000 app
WORKDIR /app

# Dependencies with uv, exactly as pinned in uv.lock: no dev group, plus the media extra.
# Same uv version as development; the venv lives outside /app so the code tree stays clean.
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version README.md ./
# Third-party packages first (cached layer while only src/ changes), then the project.
RUN uv sync --locked --no-dev --extra media --no-install-project
COPY src/ src/
# Editable: settings.REPO_ROOT resolves from the source tree, so config/ and data stay under /app.
RUN uv sync --locked --no-dev --extra media

# Whisper "base" (config/base/modality.yaml) baked in, so the first audio query is fast.
ENV HF_HOME=/opt/hf
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')" \
    && chmod -R a+rX /opt/hf

COPY config/ config/
COPY docs/ docs/
COPY --from=ui /app/ui/dist ui/dist

# Read-only code and data under /app; everything written (spans, traces, answer cache)
# goes to /tmp. Replay is the default mode; live needs the passcode.
ENV NEUROROUTE_OUTPUT_ROOT=/tmp/neuroroute \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/v1/health')"
# --timeout-graceful-shutdown 8: on SIGTERM stop accepting, let in-flight requests finish
# (Cloud Run kills 10 s after SIGTERM); = drain_timeout_s in config/base/api.yaml (D-041).
CMD ["uvicorn", "neuroroute.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860", \
     "--timeout-graceful-shutdown", "8"]

# ---- production: base + router and replay data (staged by scripts/stage_space.sh) ------
FROM base
COPY artifacts/ artifacts/
COPY deploy/replay/sprout_demo.parquet training/cache/sprout/sprout_demo.parquet
COPY deploy/replay/examples.json deploy/replay/examples.json
COPY deploy/runs/ runs/
