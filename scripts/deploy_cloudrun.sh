#!/usr/bin/env bash
# Build deploy/space on Cloud Build and deploy it to Cloud Run (D-029, docs/15-deployment.md).
# Used by CI and by hand. Run scripts/stage_space.sh first.
# Prints the service URL as the last line.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source deploy/cloudrun/cloudrun.env

[ -f deploy/space/Dockerfile ] || { echo "deploy/space is not staged; run scripts/stage_space.sh" >&2; exit 1; }

gcloud run deploy "$SERVICE" --source deploy/space \
  --project "$PROJECT" --region "$REGION" --port "$PORT" \
  --memory "$MEMORY" --cpu "$CPU" \
  --min-instances "$MIN_INSTANCES" --max-instances "$MAX_INSTANCES" \
  --timeout "$TIMEOUT" --cpu-boost --allow-unauthenticated \
  --startup-probe "$STARTUP_PROBE" \
  --set-secrets "$SECRETS" \
  --quiet

gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --format='value(status.url)'
