#!/usr/bin/env bash
# Free smoke test of a deployed NeuroRoute (docs/15-deployment.md). No live model calls.
#   scripts/smoke_test.sh https://neuroroute-....run.app
set -euo pipefail
URL="${1:?usage: smoke_test.sh URL}"
URL="${URL%/}"
fail() { echo "FAIL: $*" >&2; exit 1; }

# Health, allowing for a cold start.
for _ in $(seq 1 12); do
  curl -fsS --max-time 20 "$URL/v1/health" | grep -q '"ok"' && break
  sleep 5
done
curl -fsS --max-time 20 "$URL/v1/health" | grep -q '"ok"' || fail "health"
echo "ok: health"

curl -fsS --max-time 20 "$URL/" | grep -q "<title>NeuroRoute" || fail "UI page"
echo "ok: UI page"

ask() {
  curl -sS --max-time 60 -X POST "$URL/v1/ask" -H 'content-type: application/json' "$@"
}

ask -d '{"text":"Hello!","mode":"replay"}' | grep -q '"final_tier":"T0"' || fail "replay greeting"
echo "ok: replay greeting (T0)"

ask -d '{"text":"Evaluate $99\\times 99$ in your head.","mode":"replay"}' \
  | grep -q '"steps":\[' || fail "replay benchmark prompt"
echo "ok: replay benchmark prompt"

code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 -X POST "$URL/v1/ask" \
  -H 'content-type: application/json' -d '{"text":"hi","mode":"live"}')
[ "$code" = "403" ] || fail "live without passcode returned $code, expected 403"
echo "ok: live refused without passcode"

echo "smoke test passed: $URL"
