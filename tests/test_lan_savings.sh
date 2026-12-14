#!/bin/bash
# test_lan_savings.sh — every Mac's savings over LAN sharing, with servers on one machine (each its own scratch HOME).
#
#   ./tests/test_lan_savings.sh [/path/to/model] [base port]
#
# A: no model needed. A shares one model id; C shares A's usage file; B discovers both. Checks: a LAN read of A's
#    /v1/usage shows only its shared models, its reset and /v1/usage/lan stay host-local; B's /v1/usage/lan lists A
#    and C, counts their one file once ("sameTallyAs") and sums only the servers it counted.
# B: with a model. A2 shares it, B2 chats through it: the request is counted on A2 alone, once across the LAN.
# SKIPs without a non-loopback IP; part B SKIPs without a model. Hermetic twins: host/usage/{lan,ledger}.zig.
set -u
source "$(dirname "$0")/lib/server.sh"

MODEL="${1:-}"
BASE="${2:-11460}"
BIN="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
PASS=0
FAIL=0
[ -x "$BIN" ] || { echo "FAIL: $BIN not built — run 'zig build -Doptimize=ReleaseFast' first"; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "FAIL: jq is required"; exit 1; }
LAN_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)
[ -n "$LAN_IP" ] || { echo "SKIP test_lan_savings: no non-loopback IP"; exit 0; }

SCRATCH=$(mktemp -d)
PIDS=()
cleanup() {
    for p in ${PIDS[@]+"${PIDS[@]}"}; do srv_stop "$p"; done
    rm -rf "$SCRATCH"
}
trap cleanup EXIT

check() {
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS: $1"
    else FAIL=$((FAIL + 1)); echo "  FAIL: $1 — expected '$3', got '$2'"; fi
}

# start <name> <port> <home> <args...>
start() {
    local name="$1" port="$2" home="$3"
    shift 3
    mkdir -p "$home/.mlx-serve" "$SCRATCH/empty"
    srv_preclean "$port"
    HOME="$home" "$BIN" serve --port "$port" --log-level debug --log-file off "$@" >"$SCRATCH/$name.log" 2>&1 &
    PIDS+=($!)
    srv_wait_health "http://127.0.0.1:$port" 240 0.5 "$!" || { echo "FAIL: $name did not start"; tail -20 "$SCRATCH/$name.log"; exit 1; }
}

# lan_view <port> <peer names...>: B's /v1/usage/lan once every named peer has answered (up to 45 s).
lan_view() {
    local port="$1" body _ n
    shift
    for _ in $(seq 1 45); do
        body=$(curl -s -m 10 "http://127.0.0.1:$port/v1/usage/lan")
        n=0
        for peer in "$@"; do
            [ "$(echo "$body" | jq -r --arg p "$peer" '[.servers[] | select(.name == $p and .report != null)] | length' 2>/dev/null)" = "1" ] && n=$((n + 1))
        done
        [ "$n" = "$#" ] && { echo "$body"; return 0; }
        sleep 1
    done
    echo "$body"
}

# Requests summed from the servers the view counted (answered, not a repeat of another's tally).
counted_sum='[.servers[] | select(.report != null and .sameTallyAs == null) | .report.totals.requests] | add'

echo "=== A: what a peer may read, and one file counted once ==="
A_HOME="$SCRATCH/a"
B_HOME="$SCRATCH/b"
mkdir -p "$A_HOME/.mlx-serve" "$B_HOME/.mlx-serve"
cat >"$A_HOME/.mlx-serve/usage.json" <<'EOF'
{"version":1,"since":"2026-01-02T03:04:05.000Z","models":[
 {"model":"acme/shared-7b","requests":2,"promptTokens":100,"cachedTokens":0,"completionTokens":10,"cost":0},
 {"model":"private-model","requests":3,"promptTokens":30,"cachedTokens":0,"completionTokens":9,"cost":0}]}
EOF
cat >"$B_HOME/.mlx-serve/usage.json" <<'EOF'
{"version":1,"since":"2026-01-02T03:04:05.000Z","models":[
 {"model":"bee-model","requests":1,"promptTokens":5,"cachedTokens":0,"completionTokens":1,"cost":0}]}
EOF
NAME_A="lsa-$$"
NAME_C="lsc-$$"
PORT_A=$BASE PORT_B=$((BASE + 1)) PORT_C=$((BASE + 2))
start a "$PORT_A" "$A_HOME" --model-dir "$SCRATCH/empty" --lan-share shared-7b --lan-name "$NAME_A"
start c "$PORT_C" "$A_HOME" --model-dir "$SCRATCH/empty" --lan-share all --lan-name "$NAME_C"
start b "$PORT_B" "$B_HOME" --model-dir "$SCRATCH/empty" --lan-discover

LAN_A="http://$LAN_IP:$PORT_A"
check "a LAN read of A shows its shared model" "$(curl -s -m 10 "$LAN_A/v1/usage" | jq -r '[.models[].model] | join(",")')" "acme/shared-7b"
check "and its totals count only that model" "$(curl -s -m 10 "$LAN_A/v1/usage" | jq -r '.totals.requests')" "2"
check "A's own read shows every model" "$(curl -s -m 10 "http://127.0.0.1:$PORT_A/v1/usage" | jq -r '.totals.requests')" "5"
check "a LAN peer cannot ask A to sum the LAN" "$(curl -s -o /dev/null -w '%{http_code}' -m 10 "$LAN_A/v1/usage/lan")" "403"
check "a LAN peer cannot reset A" "$(curl -s -o /dev/null -w '%{http_code}' -m 10 -X POST "$LAN_A/v1/usage/reset")" "403"

VIEW=$(lan_view "$PORT_B" "$NAME_A" "$NAME_C")
check "B lists itself first" "$(echo "$VIEW" | jq -r '.servers[0].self')" "true"
check "B lists A with its report" "$(echo "$VIEW" | jq -r --arg p "$NAME_A" '[.servers[] | select(.name == $p and .report != null)] | length')" "1"
REPEATS=$(echo "$VIEW" | jq -r --arg a "$NAME_A" --arg c "$NAME_C" '[.servers[] | select((.name == $a and .sameTallyAs == $c) or (.name == $c and .sameTallyAs == $a))] | length')
check "A and C share one file: one of them is the other's repeat" "$REPEATS" "1"
check "the combined total sums only the servers counted" "$(echo "$VIEW" | jq -r ".combined.totals.requests == ($counted_sum)")" "true"
check "unavailable counts the servers with no report" "$(echo "$VIEW" | jq -r '.unavailable == ([.servers[] | select(.report == null)] | length)')" "true"
for p in ${PIDS[@]+"${PIDS[@]}"}; do srv_stop "$p"; done
PIDS=()

echo "=== B: a proxied request is counted once, on the Mac that ran it ==="
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
    echo "  SKIP: no model directory given"
else
    NAME_A2="lsa2-$$"
    start a2 "$PORT_A" "$SCRATCH/a2" --model "$MODEL" --lan-share all --lan-name "$NAME_A2"
    start b2 "$PORT_B" "$SCRATCH/b2" --model-dir "$SCRATCH/empty" --lan-discover
    RID=""
    for _ in $(seq 1 45); do
        RID=$(curl -s "http://127.0.0.1:$PORT_B/v1/models" | jq -r --arg p "@$NAME_A2" '[.data[].id | select(endswith($p))][0] // ""')
        [ -n "$RID" ] && break
        sleep 1
    done
    check "B2 discovered A2's model" "$([ -n "$RID" ] && echo yes)" "yes"
    CODE=$(curl -s -o /dev/null -w '%{http_code}' -m 180 "http://127.0.0.1:$PORT_B/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$RID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi.\"}],\"max_tokens\":8,\"temperature\":0}")
    check "a chat through B2 runs on A2" "$CODE" "200"
    check "A2 counted it" "$(curl -s "http://127.0.0.1:$PORT_A/v1/usage" | jq -r '.totals.requests')" "1"
    check "B2, which only proxied it, did not" "$(curl -s "http://127.0.0.1:$PORT_B/v1/usage" | jq -r '.totals.requests')" "0"
    VIEW=$(lan_view "$PORT_B" "$NAME_A2")
    check "B2's LAN view counts it once" "$(echo "$VIEW" | jq -r --arg p "$NAME_A2" '[.servers[] | select(.self or .name == $p) | .report.totals.requests] | add')" "1"
fi

echo "=== $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
