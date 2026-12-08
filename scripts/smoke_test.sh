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

# Readiness: the replay runtime is warmed at startup (D-041).
for _ in $(seq 1 24); do
  curl -fsS --max-time 20 "$URL/v1/ready" | grep -q '"ready"' && break
  sleep 5
done
curl -fsS --max-time 20 "$URL/v1/ready" | grep -q '"ready"' || fail "ready"
echo "ok: ready"

curl -fsS --max-time 20 "$URL/" | grep -q "<title>NeuroRoute" || fail "UI page"
echo "ok: UI page"

ask() {
  curl -sS --max-time 60 -X POST "$URL/v1/ask" -H 'content-type: application/json' "$@"
}

ask -d '{"text":"Hello!","mode":"replay"}' | grep -q '"final_tier":"T0"' || fail "replay greeting"
echo "ok: replay greeting (T0)"

for v in v1 v2; do
  ask -d '{"text":"Who won the oscar over wolf of wall street?","mode":"replay","version":"'$v'"}' \
    | grep -q '"grade":{' || fail "replay recorded prompt ($v)"
  echo "ok: replay recorded prompt ($v)"
done

code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 -X POST "$URL/v1/ask" \
  -H 'content-type: application/json' -d '{"text":"hi","mode":"live"}')
[ "$code" = "403" ] || fail "live without passcode returned $code, expected 403"
echo "ok: live refused without passcode"

# Request id echoed, errors are JSON with a code (D-041).
hdrs=$(curl -sS -D - -o /dev/null --max-time 20 "$URL/v1/health" -H 'X-Request-ID: smoke-1')
echo "$hdrs" | grep -qi '^x-request-id: smoke-1' || fail "request id not echoed"
ask -d '{"text":""}' | grep -q '"code":"invalid_request"' || fail "error body has no code"
echo "ok: request id and error format"

echo "smoke test passed: $URL"
