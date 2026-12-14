#!/bin/bash
# test_usage_savings.sh — lifetime usage and its API price (`/v1/usage`, `/v1/usage/prices`, `/v1/usage/reset`) over a
# scratch HOME. Part A loads no model: the file's counts come back priced by the shipped book, a clean stop writes the
# file, an unreadable file is moved aside, reset zeroes it. Part B (only with a model dir) sends one request per API
# surface and checks each one is counted once, with the split its own `usage` reported.
#
#   ./tests/test_usage_savings.sh [model_dir] [port]

set -u
source "$(dirname "$0")/lib/server.sh"

MODEL=${1:-}
PORT=${2:-11450}
BASE="http://127.0.0.1:$PORT"
BIN=./zig-out/bin/mlx-serve
PASS=0
FAIL=0

[ -x "$BIN" ] || { echo "FAIL: mlx-serve not built — run 'zig build -Doptimize=ReleaseFast' first"; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "FAIL: jq is required"; exit 1; }

SCRATCH=$(mktemp -d)
FILE="$SCRATCH/.mlx-serve/usage.json"
LOG="$SCRATCH/server.log"
EMPTY="$SCRATCH/models"
mkdir -p "$SCRATCH/.mlx-serve" "$EMPTY"
SRV=""
cleanup() { srv_stop "$SRV"; rm -rf "$SCRATCH"; }
trap cleanup EXIT

check() {
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"
    else FAIL=$((FAIL + 1)); echo "  FAIL: $1 — expected '$3', got '$2'"; fi
}

start() {
    srv_preclean "$PORT"
    HOME="$SCRATCH" "$BIN" serve --port "$PORT" --host 127.0.0.1 --log-level info --model-dir "${1:-$EMPTY}" >"$LOG" 2>&1 &
    SRV=$!
    srv_wait_health "$BASE" 120 0.5 "$SRV" || { echo "FAIL: server did not start"; tail -20 "$LOG"; exit 1; }
}

stop() { srv_stop "$SRV"; SRV=""; }

echo "=== A: the file, the book, reset ==="
cat >"$FILE" <<'EOF'
{"version":1,"since":"2026-01-02T03:04:05.000Z","models":[
 {"model":"mlx-community/Qwen4-35B-A3B-4bit","requests":2,"promptTokens":1000,"cachedTokens":4000,"completionTokens":500,"cost":0.00024},
 {"model":"some-org/local-only-model","requests":3,"promptTokens":30,"cachedTokens":0,"completionTokens":9,"cost":0}]}
EOF
start
U=$(curl -s "$BASE/v1/usage")
check "version" "$(jq -r .version <<<"$U")" "1"
check "since survives" "$(jq -r .since <<<"$U")" "2026-01-02T03:04:05.000Z"
check "priced row labelled from the book" "$(jq -r '.models[0].label' <<<"$U")" "Qwen4-35B-A3B"
check "priced row basis" "$(jq -r '.models[0].basis' <<<"$U")" "official"
check "priced row keeps its cost" "$(jq -r '.models[0].cost' <<<"$U")" "0.00024"
check "unpriced row" "$(jq -r '.models[1].priced, .models[1].label' <<<"$U" | tr '\n' ' ')" "false null "
check "totals" "$(jq -r '.totals | "\(.requests) \(.promptTokens) \(.cachedTokens) \(.completionTokens) \(.unpricedRequests)"' <<<"$U")" "5 1030 4000 509 3"
P=$(curl -s "$BASE/v1/usage/prices")
check "price book served" "$(jq -r '.version, .unit' <<<"$P" | tr '\n' ' ')" "1 per 1M tokens "
check "one checked date" "$(jq -r .checked <<<"$U")" "$(jq -r .checked <<<"$P")"
check "POST /v1/usage is 405" "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/v1/usage" -d '')" "405"
check "GET /v1/usage/reset is 405" "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/v1/usage/reset")" "405"
check "OPTIONS /v1/usage is a 204 preflight" "$(curl -s -o /dev/null -w '%{http_code}' -X OPTIONS "$BASE/v1/usage")" "204"
check "OPTIONS /v1/usage/reset is a 204 preflight" "$(curl -s -o /dev/null -w '%{http_code}' -X OPTIONS "$BASE/v1/usage/reset")" "204"

stop
check "with nothing counted, a stop leaves the file as it was" "$(jq -r '.version, (.models | length), .totals' "$FILE" | tr '\n' ' ')" "1 2 null "

printf '{"version":1,"models":[' >"$FILE"
start
check "an unreadable file reads as empty" "$(curl -s "$BASE/v1/usage" | jq -r '.models | length')" "0"
ASIDE=$(ls "$SCRATCH/.mlx-serve" | grep -c '^usage.json.bad-')
check "and is moved aside, not deleted" "$ASIDE" "1"

check "another site's page cannot reset" "$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Origin: https://example.com' "$BASE/v1/usage/reset" -d '')" "403"
check "a reset addressed by another name is refused" "$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Host: evil.test:$PORT" "$BASE/v1/usage/reset" -d '')" "403"
check "this server's own page can" "$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Origin: $BASE" "$BASE/v1/usage/reset" -d '')" "200"
R=$(curl -s -X POST "$BASE/v1/usage/reset" -d '')
check "reset answers the empty body" "$(jq -r '.since, (.models | length)' <<<"$R" | tr '\n' ' ')" "null 0 "
check "reset writes the file" "$(jq -r '.models | length' "$FILE")" "0"
stop

if [ -n "$MODEL" ]; then
    MODEL=$(eval echo "$MODEL")
    [ -d "$MODEL" ] || { echo "FAIL: no model at $MODEL"; exit 1; }
    echo "=== B: every surface counts once ==="
    ID="$(basename "$(dirname "$MODEL")")/$(basename "$MODEL")"
    start "$(dirname "$(dirname "$MODEL")")"
    MSG='[{"role":"user","content":"Say hi."}]'
    C=$(curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$ID\",\"messages\":$MSG,\"max_tokens\":8,\"temperature\":0}")
    WANT=$(jq -r '.usage | "\(.prompt_tokens - (.prompt_tokens_details.cached_tokens // 0)) \(.completion_tokens)"' <<<"$C")
    GOT=$(curl -s "$BASE/v1/usage" | jq -r --arg id "$ID" '.models[] | select(.model==$id) | "\(.promptTokens) \(.completionTokens)"')
    check "the first request's split is its own usage" "$GOT" "$WANT"
    curl -s "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$ID\",\"messages\":$MSG,\"max_tokens\":8,\"stream\":true}" >/dev/null
    curl -s "$BASE/v1/messages" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$ID\",\"messages\":$MSG,\"max_tokens\":8}" >/dev/null
    curl -s "$BASE/v1/responses" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$ID\",\"input\":\"Say hi.\",\"max_output_tokens\":8}" >/dev/null
    curl -s "$BASE/api/chat" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$ID\",\"messages\":$MSG,\"stream\":false,\"options\":{\"num_predict\":8}}" >/dev/null
    U=$(curl -s "$BASE/v1/usage")
    check "five requests on five surfaces" "$(jq -r --arg id "$ID" '.models[] | select(.model==$id) | .requests' <<<"$U")" "5"
    stop
    check "the stop wrote them" "$(jq -r .totals.requests "$FILE")" "5"
else
    echo "SKIP: B (pass a model dir to count real requests)"
fi

echo "=== $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
