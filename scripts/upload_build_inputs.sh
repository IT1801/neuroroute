#!/usr/bin/env bash
# Upload the build inputs git does not hold to the private bucket CI reads (D-031):
#   artifacts/heads/neutral/<router run>/, deploy/replay/, deploy/runs/
# Run this by hand after retraining the router, changing the replay sample, or adding
# training runs. It stages locally first, so it needs the router, SPROUT cache and runs/.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source deploy/cloudrun/cloudrun.env

scripts/stage_space.sh
for d in artifacts/heads/neutral deploy/replay deploy/runs; do
  gcloud storage rsync --recursive --delete-unmatched-destination-objects \
    "deploy/space/$d" "$INPUTS_BUCKET/$d"
done
gcloud storage du --summarize --readable-sizes "$INPUTS_BUCKET"
