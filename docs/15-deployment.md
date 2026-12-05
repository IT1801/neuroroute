# 15 — Deployment

NeuroRoute deploys as **one Docker container**: the FastAPI app serves the query API, the
DAG UI's data streams and the built UI on one port. The target is **Google Cloud Run**
(decision D-029; it replaced the Hugging Face Space of D-028 when Docker Spaces stopped
being free).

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
folder `deploy/space/`. It also writes a `.gcloudignore` there; without it, `gcloud` would
fall back to `.gitignore` and leave the router and replay data out of the upload.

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
| Secret Manager → env | `OPENROUTER_API_KEY` | needed for live mode |
| Secret Manager → env | `NEUROROUTE_LIVE_PASSCODE` | if set, live queries need it (`x-live-passcode` header; the UI asks for it) |
| env (Dockerfile) | `NEUROROUTE_OUTPUT_ROOT=/tmp/neuroroute` | spans, traces and the answer cache; on Cloud Run `/tmp` is in memory and counts toward the 2 GiB |
| `config/base/api.yaml` | `live_passcode_env` | which env var holds the passcode |
| `config/base/api.yaml` | `live_rate_limit.per_minute` / `per_day` | live queries across all visitors: 10 / 100 (in memory, so it relies on `--max-instances 1`) |
| `config/base/api.yaml` | `ui_dist_dir` | built UI served at `/` when present |
| `config/base/dag_ui.yaml` | `query.examples_path`, `query.greeting` | example chips |

The OpenRouter key's own credit limit is the hard stop behind the rate limit. Set it on
openrouter.ai to the amount you are willing to spend.

### Cloud Run service settings (D-029)

| Flag | Value | Why |
|---|---|---|
| `--region` | `asia-south1` (Mumbai) | closest to the judges |
| `--memory` / `--cpu` | `2Gi` / `1` | measured ~430 MB after a replay query; live mode and Whisper add more |
| `--min-instances` / `--max-instances` | `0` / `1` | scales to zero when idle (free); one instance keeps the rate limit and the live span file in one place |
| `--port` | `7860` | the Dockerfile's port |
| `--timeout` | `3600` | the SSE streams are long requests; the UI's EventSource reconnects when one is cut |
| `--cpu-boost` | on | extra CPU during startup, for a shorter cold start |
| `--allow-unauthenticated` | on | judges open the URL without a Google login |

**Cost.** Billing is per request, and an open UI tab holds an SSE request, so the instance
is billed while someone has the page open. At 1 vCPU / 2 GiB the monthly free allowance
covers about 50 hours of open tabs. The image in Artifact Registry (~2.4 GB) is above its
0.5 GB free storage, about $0.20/month. Set a budget alert on the billing account.

**Cold start.** After idle the first visit waits for a new instance (about 5–10 s plus the
router load on the first query). Open the URL and run one query a few minutes before judging.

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

The local image on an Apple Silicon Mac is arm64; Cloud Run needs amd64. That is why step 4
builds on Google's side (Cloud Build) rather than pushing the local image.

### 2. Google Cloud setup (you, once)

1. Install the CLI: `brew install --cask google-cloud-sdk`, then `gcloud init` (log in, create
   or pick a project).
2. Link a billing account to the project (console → Billing). Cloud Run requires one even
   inside the free tier. Add a budget alert while you are there.
3. Enable the services:
   ```bash
   gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
     artifactregistry.googleapis.com secretmanager.googleapis.com
   ```

### 3. Secrets (you, once)

Neither value is ever written to a file or shown on screen:

```bash
set -a; source .env; set +a                  # loads OPENROUTER_API_KEY into this shell
printf %s "$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key --data-file=-
read -rs "PASS?Live passcode: "; echo        # zsh; in bash: read -rsp "Live passcode: " PASS
printf %s "$PASS" | gcloud secrets create neuroroute-live-passcode --data-file=-; unset PASS

# Let the Cloud Run service account read them.
SA="$(gcloud projects describe "$(gcloud config get-value project)" \
      --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
for s in openrouter-api-key neuroroute-live-passcode; do
  gcloud secrets add-iam-policy-binding "$s" \
    --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
done
```

To change one later: `gcloud secrets versions add <name> --data-file=-`, then redeploy.

### 4. Deploy

```bash
deploy/stage_space.sh
gcloud run deploy neuroroute --source deploy/space \
  --region asia-south1 --port 7860 \
  --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 \
  --timeout 3600 --cpu-boost --allow-unauthenticated \
  --set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest,NEUROROUTE_LIVE_PASSCODE=neuroroute-live-passcode:latest
```

`--source` uploads `deploy/space/` (~176 MB), builds the Dockerfile with Cloud Build, stores
the image in Artifact Registry (it offers to create the `cloud-run-source-deploy` repository
the first time; answer yes) and deploys it. The first build takes several minutes. It ends
by printing the service URL (`https://neuroroute-….run.app`).

If the build fails on permissions, the default compute service account needs the
`roles/cloudbuild.builds.builder` role; the error message names the account.

### 5. Verify on the public URL

Run the step 1 smoke test against the service URL. Then put the URL in the README and the
submission.

### 6. Before judging

- Open the URL and run one query a few minutes early (cold start).
- Each new instance starts with an empty answer cache and an empty live span file.
- Close UI tabs you are not using; open tabs keep the instance billed.
- Keep `docker run` locally as a backup.

### Updating

Re-run `deploy/stage_space.sh` and the same `gcloud run deploy` line. Every deploy uploads
the staged folder again and builds a new revision.

## Development is unchanged

```bash
make serve   # API on :8000 (also serves the streams)
make ui      # Vite on :5199, proxies /api and /v1 to the API
```

The Vite plugin that used to serve the streams is gone. The UI now always reads them from
the API, so development and production use the same code path.
