# 15 — Deployment

NeuroRoute deploys as **one Docker container**: the FastAPI app serves the query API, the
DAG UI's data streams and the built UI on one port. The target is a **Hugging Face Space
(Docker)** (decision D-028).

```
container (port 7860)
└── uvicorn neuroroute.api.app:create_app
    ├── /                       built UI (ui/dist)
    ├── /v1/ask                 query box: replay open, live needs the passcode
    ├── /v1/health              health check
    ├── /api/stream/pipeline    SSE: hello (+ simulator config) / live spans
    └── /api/stream/training    SSE: training-run snapshot
```

## What the image contains

Git does not hold every file the image needs. `deploy/stage_space.sh` assembles the build
folder `deploy/space/`:

| Content | Source | Size |
|---|---|---|
| Code, config, docs, UI source | tracked repo files | small |
| Trained router + ONNX encoder | `artifacts/heads/neutral/<router run>/` | ~171 MB |
| Replay extract: the 300 benchmark prompts, 4 model columns | `training/export_replay_subset.py` → `deploy/replay/` | ~1 MB |
| Example prompts for the query box | same script → `examples.json` | tiny |
| Training run reports (Training tab) | `runs/*/report.json` → `deploy/runs/` | ~2 MB |

The image also installs `tesseract-ocr` and `ffmpeg` (system packages) and
`faster-whisper` (the `media` extra). It bakes in the Whisper `base` model.

**Replay in the deployment** answers only the 300 extract prompts, greetings and cached
questions. The query box shows clickable examples from the extract.

## Settings

| Where | Key | Meaning |
|---|---|---|
| Space secret / env | `OPENROUTER_API_KEY` | needed for live mode |
| Space secret / env | `NEUROROUTE_LIVE_PASSCODE` | if set, live queries need it (`x-live-passcode` header; the UI asks for it) |
| env (Dockerfile) | `NEUROROUTE_OUTPUT_ROOT=/tmp/neuroroute` | spans, traces and the answer cache; the app tree is read-only |
| `config/base/api.yaml` | `live_passcode_env` | which env var holds the passcode |
| `config/base/api.yaml` | `live_rate_limit.per_minute` / `per_day` | live queries across all visitors: 10 / 100 |
| `config/base/api.yaml` | `ui_dist_dir` | built UI served at `/` when present |
| `config/base/dag_ui.yaml` | `query.examples_path`, `query.greeting` | example chips |

The OpenRouter key's own credit limit is the hard stop behind the rate limit. Set it on
openrouter.ai to the amount you are willing to spend.

## Steps

### 1. Stage and test locally

```bash
deploy/stage_space.sh                       # → deploy/space/ (~176 MB)
docker build -t neuroroute deploy/space
docker run --rm -p 7860:7860 \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  -e NEUROROUTE_LIVE_PASSCODE=choose-one \
  neuroroute
# open http://localhost:7860
```

Smoke test:
1. Click the "Hello!" chip: the T0 template answers.
2. Click a math example: replay, with the steps and the path highlighted.
3. Switch to Simulated and back.
4. Open the Training tab.
5. Pick Live and confirm the passcode prompt (a live query costs about a cent).

### 2. Create the Space (you, once)

On huggingface.co: **New Space**. Pick a name, **SDK: Docker**, the blank template, and
the free CPU hardware. Public lets judges open it without logging in.

In the Space's **Settings → Variables and secrets**, add the **secrets**
`OPENROUTER_API_KEY` and `NEUROROUTE_LIVE_PASSCODE`. Never put them in files.

### 3. Upload

```bash
pip install -U huggingface_hub     # provides the `hf` CLI
hf auth login                      # a token with write access
hf upload <user>/<space> deploy/space . --repo-type space
```

`hf upload` stores the large files (router, encoder) as LFS/Xet objects automatically. The
Space builds the Dockerfile; watch **Logs → Build**. The first build takes several minutes.

### 4. Verify on the public URL

Run the step 1 smoke test against `https://<user>-<space>.hf.space`. Then put the URL in the
README and the submission.

### 5. Before judging

- The free tier sleeps when idle; open the Space a few minutes early.
- Each restart starts with an empty answer cache and an empty live span file.
- Keep `docker run` locally as a backup.

### Updating

Re-run `deploy/stage_space.sh` and the `hf upload` line. Only changed files are uploaded.

## Development is unchanged

```bash
make serve   # API on :8000 (also serves the streams)
make ui      # Vite on :5199, proxies /api and /v1 to the API
```

The Vite plugin that used to serve the streams is gone. The UI now always reads them from
the API, so development and production use the same code path.
