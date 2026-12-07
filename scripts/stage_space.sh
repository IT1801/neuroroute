#!/usr/bin/env bash
# Stage everything the Docker image needs into deploy/space/ (D-028, D-029, docs/15-deployment.md).
# Then: docker build deploy/space                         (local test)
#   or: gcloud run deploy neuroroute --source deploy/space ...   (Google Cloud Run, see docs/15)
#
# The staged folder = tracked repo files + the large local files git does not hold:
#   the trained router artifact, the replay extract, and the training run reports.
#
#   scripts/stage_space.sh                     build those from local files (router, SPROUT, runs/)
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
PY="${PYTHON:-python}"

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
  # 3-4 from the downloaded build inputs.
  mkdir -p "$OUT/deploy"
  rsync -a "$INPUTS/deploy/replay" "$INPUTS/deploy/runs" "$OUT/deploy/"
else
  # 3. Replay extract + example prompts.
  SAMPLE="${SAMPLE:-$(ls -d runs/bench-sprout300-*/sample.jsonl | tail -1)}"
  "$PY" training/data/export_replay_subset.py --sample "$SAMPLE" --out "$OUT/deploy/replay"

  # 4. Training run reports (Training tab and the measured estimator latency).
  for d in runs/*/; do
    name=$(basename "$d")
    case "$name" in bench-*|live|cache) continue ;; esac
    if [ -f "$d/report.json" ]; then
      mkdir -p "$OUT/deploy/runs/$name" && cp "$d/report.json" "$OUT/deploy/runs/$name/"
    fi
  done
fi

for f in "artifacts/heads/neutral/$ROUTER_RUN" deploy/replay/sprout_demo.parquet \
         deploy/replay/examples.json deploy/runs; do
  [ -e "$OUT/$f" ] || { echo "missing in staged folder: $f" >&2; exit 1; }
done

# 5. Upload filter for `gcloud run deploy --source`. Without this file gcloud falls back to
#    .gitignore, which ignores the router, the replay extract and runs/ -- exactly the files
#    staged above. The Docker build itself still applies .dockerignore.
cat > "$OUT/.gcloudignore" <<'IGNORE'
.gcloudignore
.git
IGNORE

du -sh "$OUT"
echo "staged in $OUT"
