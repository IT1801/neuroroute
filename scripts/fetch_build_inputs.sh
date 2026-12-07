#!/usr/bin/env bash
# Download the build inputs from the private bucket into DIR (D-031). Used by CI before
#   scripts/stage_space.sh --from-inputs DIR
# Sliced (parallel-range) downloads are turned off: they hung on the large router files.
set -euo pipefail
DIR="${1:?usage: fetch_build_inputs.sh DIR}"
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source deploy/cloudrun/cloudrun.env
export CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD=0

for d in artifacts/heads/neutral deploy/replay deploy/runs; do
  mkdir -p "$DIR/$d"
  gcloud storage rsync --recursive "$INPUTS_BUCKET/$d" "$DIR/$d"
done
du -sh "$DIR"
