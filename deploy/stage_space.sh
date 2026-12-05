#!/usr/bin/env bash
# Stage everything the Docker image needs into deploy/space/ (D-028, D-029, docs/15-deployment.md).
# Then: docker build deploy/space                         (local test)
#   or: gcloud run deploy neuroroute --source deploy/space ...   (Google Cloud Run, see docs/15)
#
# The staged folder = tracked repo files + the large local files git does not hold:
#   the trained router artifact, the replay extract, and the training run reports.
set -euo pipefail
cd "$(dirname "$0")/.."

ROUTER_RUN="sprout-lgbm-v6-knn-20261203T211201Z"   # = config/base/runtime.yaml router_dir
SAMPLE="${SAMPLE:-$(ls -d runs/bench-sprout300-*/sample.jsonl | tail -1)}"
OUT=deploy/space
PY="${PYTHON:-python}"

rm -rf "$OUT"
mkdir -p "$OUT"

# 1. Tracked files (respects .gitignore; includes uncommitted edits to tracked files).
git ls-files -z --cached --others --exclude-standard | grep -zv '^deploy/space/' \
  | xargs -0 -I{} rsync -R "{}" "$OUT/"

# 2. Trained router + ONNX encoder.
mkdir -p "$OUT/artifacts/heads/neutral"
rsync -a "artifacts/heads/neutral/$ROUTER_RUN" "$OUT/artifacts/heads/neutral/"

# 3. Replay extract + example prompts.
"$PY" training/export_replay_subset.py --sample "$SAMPLE" --out "$OUT/deploy/replay"

# 4. Training run reports (Training tab and the measured estimator latency).
for d in runs/*/; do
  name=$(basename "$d")
  case "$name" in bench-*|live|cache) continue ;; esac
  [ -f "$d/report.json" ] && mkdir -p "$OUT/deploy/runs/$name" && cp "$d/report.json" "$OUT/deploy/runs/$name/"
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
