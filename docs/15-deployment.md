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
    ├── /v1/health              liveness: the process answers (always 200)
    ├── /v1/ready               readiness: 200 once the replay V1 runtime is warm (D-041);
    │                           Cloud Run's startup probe, and 503 while draining
    ├── /api/stream/pipeline    SSE: hello (+ simulator config) / live spans
    └── /api/stream/training    SSE: training-run snapshot
```

## What the image contains

Git does not hold every file the image needs. `scripts/stage_space.sh` assembles the build
folder `deploy/space/`. It also writes a `.gcloudignore` there; without it, `gcloud` would
fall back to `.gitignore` and leave the router and replay data out of the upload.

| Content | Source | Size |
|---|---|---|
| Code, config, docs, UI source | tracked repo files | small |
| Replay set: the 40 pilot prompts' recorded V1 and V2 runs (D-047) | tracked: `deploy/replay/pilot40.jsonl.gz`, from `bench/reporting/export_replay_set.py` | ~130 kB |
| Trained router + ONNX encoder | `artifacts/heads/neutral/<router run>/` | ~171 MB |
| Training run reports (Training view, hidden since D-051; also the measured router latency) | `runs/*/report.json` → `deploy/runs/` | ~2 MB |

The image also installs `tesseract-ocr` and `ffmpeg` (system packages) and
`faster-whisper` (the `media` extra). It bakes in the Whisper `base` model.

**Replay in the deployment** (D-047) plays back the 40 pilot prompts' recorded runs, for V1
and V2, and answers greetings at T0. Anything else is a `replay_miss` 422 asking for Live.
The query box lists the 40 prompts (`GET /v1/replay/prompts`).

## Settings

| Where | Key | Meaning |
|---|---|---|
| Secret Manager → env | `OPENROUTER_API_KEY` | needed for live mode |
| Secret Manager → env | `NEUROROUTE_LIVE_PASSCODE` | if set, live queries need it (`x-live-passcode` header; the UI asks for it) |
| Secret Manager → env | `JEV_API_KEY` | V2 (Jev) requests (D-036); without it V2 returns 503 and V1 is unaffected. The deploy fails if the secret does not exist |
| env (Dockerfile) | `NEUROROUTE_OUTPUT_ROOT=/tmp/neuroroute` | spans, traces and the answer cache; on Cloud Run `/tmp` is in memory and counts toward the 2 GiB |
| `config/base/api.yaml` | `live_passcode_env` | which env var holds the passcode |
| `config/base/api.yaml` | `live_rate_limit.per_minute` / `per_day` | live queries across all visitors: 10 / 100 (in memory, so it relies on `--max-instances 1`) |
| `config/base/api.yaml` | `ui_dist_dir` | built UI served at `/` when present |
| `config/base/api.yaml` | `request_id_header`, `request_id_pattern` | `X-Request-ID`: the caller's id if it matches the pattern, else `r_<ULID>`; becomes the pipeline's request id, echoed in the header and every error body (D-041) |
| `config/base/api.yaml` | `access_log_prefixes` | paths that get one JSONL `http_request` log line (method, path, status, ms, request_id) |
| `config/base/api.yaml` | `warm_on_start` | runtimes built in the background at startup; `/v1/ready` waits for them |
| `config/base/api.yaml` | `drain_timeout_s` | on shutdown, in-flight `/v1/ask` calls get this long (8 s; matches uvicorn `--timeout-graceful-shutdown` in the Dockerfile) |
| `deploy/cloudrun/cloudrun.env` | `STARTUP_PROBE` | HTTP startup probe on `/v1/ready` (5 s period, up to 240 s) |

Every error is JSON: `{"detail": "...", "code": "...", "request_id": "..."}`. Codes:
`replay_miss` 422, `invalid_request` 422, `forbidden` 403, `rate_limited` 429,
`bad_request` 400, `upstream_auth` 401, `upstream_error` 502, `upstream_timeout` 504,
`upstream_rate_limited` 503, `not_configured` 503, `internal_error` 500 (generic message;
the stack trace is only in the log, under the same request id).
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
scripts/stage_space.sh                       # → deploy/space/ (~176 MB)
docker build -t neuroroute deploy/space
docker run --rm -p 7860:7860 \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  -e NEUROROUTE_LIVE_PASSCODE=choose-one \
  neuroroute
# open http://localhost:7860
```

Smoke test:
1. Click the "Hello!" chip: the T0 template answers.
2. Click a math example: its recorded run plays back, with the steps, the benchmark score
   and the path highlighted. Switch to V2 and run it again.
3. Switch to Simulated and back.
4. Pick Live and confirm the passcode prompt (a live query costs about a cent).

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

No value is ever written to a file or shown on screen:

```bash
set -a; source .env; set +a                  # loads OPENROUTER_API_KEY into this shell
printf %s "$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key --data-file=-
read -rs "PASS?Live passcode: "; echo        # zsh; in bash: read -rsp "Live passcode: " PASS
printf %s "$PASS" | gcloud secrets create neuroroute-live-passcode --data-file=-; unset PASS
printf %s "$JEV_API_KEY" | gcloud secrets create jev-api-key --data-file=-   # V2, D-036

# Let the Cloud Run service account read them.
SA="$(gcloud projects describe "$(gcloud config get-value project)" \
      --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
for s in openrouter-api-key neuroroute-live-passcode jev-api-key; do
  gcloud secrets add-iam-policy-binding "$s" \
    --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
done
```

To change one later: `gcloud secrets versions add <name> --data-file=-`, then redeploy.

### 4. Deploy

Normally CI does this (section 7). By hand:

```bash
make deploy        # = scripts/stage_space.sh + scripts/deploy_cloudrun.sh
make smoke         # free smoke test of the deployed URL
```

`scripts/deploy_cloudrun.sh` runs `gcloud run deploy --source deploy/space` with the flags
above. Every value comes from `deploy/cloudrun/cloudrun.env`, the one settings file for both manual
deploys and CI.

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

### 7. CI/CD (D-031, D-042)

`.github/workflows/ci-cd.yml` deploys automatically:

| Event | What runs |
|---|---|
| Pull request | lint (`ruff check`, `ruff format --check`), types (`mypy`), tests, UI build, and the security jobs below |
| Push to `main` | the same; if all pass, deploy, then `scripts/smoke_test.sh` on the URL |
| Push to `main` that changes only `.md` files | checks only, no deploy |
| Manual (Actions → CI/CD → Run workflow) | checks, then deploy |

**Security jobs (D-042).** They block on HIGH or CRITICAL findings that have a fix;
everything else is only reported.

| Job | Checks |
|---|---|
| UI build + npm audit | `npm audit --omit=dev --audit-level=high` on `ui/package-lock.json` |
| Secrets and dependency scans | gitleaks over the checked-out tree (allowlist in `.gitleaks.toml`, kept narrow: only the `dataset_key` cache hash in `artifacts/manifest.json`); Trivy over `uv.lock` and `ui/package-lock.json` (the gate); pip-audit over the exported lock, **report only**, in the job summary |
| Image build (base) + scan | builds the Dockerfile's `base` stage (everything but the private router / replay data, so no credentials are needed), starts it and checks `/v1/health`, then Trivy scans the image |

**Pinning.** Base images are pinned by digest, actions by commit SHA (a comment names the
release), Python packages by `uv.lock`, npm by `package-lock.json`. The Dockerfile still
runs `apt-get upgrade` so Debian security fixes land at each build, and removes the base
image's own pip (its bundled urllib3 / msgpack / setuptools had CVEs; the app runs from
uv's `/opt/venv`). Dependabot (`.github/dependabot.yml`) opens weekly PRs for actions,
image digests, `uv.lock` and npm: minor and patch grouped. npm and Python majors are
ignored and the python/node images stay on their tag (digest refreshes only); majors are
planned upgrades, and security updates still come for any version (D-043).

**A scan failed?** Update the package (`uv lock --upgrade-package <name>`, `npm update`,
or merge the Dependabot PR). If there is no fix yet and the risk does not apply, add the
id to a `.trivyignore` file with a comment and an expiry date, and say so in the PR.

**How the deploy job works.** GitHub logs in to Google Cloud without a stored key
(Workload Identity Federation). Google trusts tokens only from pushes to `main` of
`IT1801/neuroroute` and lets them act as `github-deployer@neuroroute-demo`, which has only:
`roles/run.sourceDeveloper` and `roles/serviceusage.serviceUsageConsumer` on the project,
`roles/iam.serviceAccountUser` on the runtime service account, and read access to the
build-inputs bucket. The job then runs:

1. `scripts/fetch_build_inputs.sh`: downloads the files git does not hold from
   `gs://neuroroute-demo-build-inputs` (router, run reports; ~173 MB).
2. `scripts/stage_space.sh --from-inputs DIR`: stages from those files instead of local
   ones.
3. `scripts/deploy_cloudrun.sh`: Cloud Build + Cloud Run, as in section 4.
4. `scripts/smoke_test.sh URL`: health, readiness, UI page, a replay greeting (T0), a
   recorded prompt replayed in V1 and in V2, live refused without the passcode, request-id echo and the JSON
   error format. No paid calls. A failure marks the run red;
   the new revision is already serving by then, so fix forward or roll back (below).

**When you change the router or the training runs**, CI cannot rebuild
them. Upload them first, then push:

```bash
make upload-inputs   # stages locally, rsyncs the 2 folders to the bucket
```

**Rollback.** Cloud Run keeps old revisions:

```bash
gcloud run revisions list --service neuroroute --region asia-south1
gcloud run services update-traffic neuroroute --region asia-south1 --to-revisions <revision>=100
```

### Updating

Push to `main`. For a manual deploy, `make deploy`.

## Development is unchanged

```bash
make serve   # API on :8000 (also serves the streams)
make ui      # Vite on :5199, proxies /api and /v1 to the API
```

The Vite plugin that used to serve the streams is gone. The UI now always reads them from
the API, so development and production use the same code path.
