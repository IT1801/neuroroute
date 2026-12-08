#!/usr/bin/env bash
# Stage everything the Docker image needs into deploy/space/ (D-028, D-029, docs/15-deployment.md).
# Then: docker build deploy/space                         (local test)
#   or: gcloud run deploy neuroroute --source deploy/space ...   (Google Cloud Run, see docs/15)
#
# The staged folder = tracked repo files + the large local files git does not hold:
#   the trained router artifact and the training run reports. The replay set
#   (deploy/replay/pilot40.jsonl.gz, D-047) is tracked, so step 1 copies it.
#
#   scripts/stage_space.sh                     build those from local files (router, runs/)
#   scripts/stage_space.sh --from-inputs DIR   copy them from DIR instead, laid out as in the
#                                             build-inputs bucket (CI; scripts/upload_build_inputs.sh)
set -euo pipefail
cd "$(dirname "$0")/.."

ROUTER_RUN="sprout-lgbm-v6-knn-20261203T211201Z"   # = config/base/runtime.yaml router_dir
OUT=deploy/space
INPUTS=""
if [ "${1:-}" = "--from-inputs" ]; then
  INPUTS="${2:?usage: stage_space.sh --from-inputs DIR}"
  INPUTS="$(cd "$INPUTS" && pwd)"
fi

rm -rf "$OUT"
mkdir -p "$OUT"

# 1. Tracked files (respects .gitignore; includes uncommitted edits to tracked files).
git ls-files -z --cached --others --exclude-standard | grep -zv '^deploy/space/' \
  | xargs -0 -I{} rsync -R "{}" "$OUT/"

# The Dockerfile lives in deploy/docker/; Docker and Cloud Build expect it at the context root.
cp deploy/docker/Dockerfile deploy/docker/.dockerignore "$OUT/"

# 2. Trained router + ONNX encoder.
mkdir -p "$OUT/artifacts/heads/neutral"
rsync -a "${INPUTS:-.}/artifacts/heads/neutral/$ROUTER_RUN" "$OUT/artifacts/heads/neutral/"

if [ -n "$INPUTS" ]; then
  # 3 from the downloaded build inputs.
  mkdir -p "$OUT/deploy"
  rsync -a "$INPUTS/deploy/runs" "$OUT/deploy/"
else
  # 3. Training run reports (Training tab and the measured estimator latency).
  for d in runs/*/; do
    name=$(basename "$d")
    case "$name" in bench-*|live|cache) continue ;; esac
    if [ -f "$d/report.json" ]; then
      mkdir -p "$OUT/deploy/runs/$name" && cp "$d/report.json" "$OUT/deploy/runs/$name/"
    fi
  done
fi

for f in "artifacts/heads/neutral/$ROUTER_RUN" deploy/replay/pilot40.jsonl.gz deploy/runs; do
  [ -e "$OUT/$f" ] || { echo "missing in staged folder: $f" >&2; exit 1; }
done

# 4. Upload filter for `gcloud run deploy --source`. Without this file gcloud falls back to
#    .gitignore, which ignores the router and runs/ -- exactly the files
#    staged above. The Docker build itself still applies .dockerignore.
cat > "$OUT/.gcloudignore" <<'IGNORE'
.gcloudignore
.git
IGNORE

du -sh "$OUT"
echo "staged in $OUT"
