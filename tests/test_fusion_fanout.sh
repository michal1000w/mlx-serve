#!/bin/bash
# test_fusion_fanout.sh — the Fusion engine computes an agent fleet's shared prefix once. Two arms of one binary on a
# pack Fusion serves (Qwen4, GLM-5.3-Flash, DeepSeek-V4.1), `engine: mlx` and `engine: fusion` (a scratch HOME's
# model-settings.json), each sent N requests at once
# that share a ~4k-token prefix, end in their own question and write agent-length replies (the first still decodes
# while the rest prefill). [1] both arms answer every request with text;
# [2] only the fusion arm logs one shared-prefix commit, and at least N-2 requests restore it; [3] the fusion arm
# prefills at most a third of the tokens the mlx arm does; [4] /v1/models reports `engine: fusion` and lists it;
# [5] greedy replies open with the same first line on both arms (all but one agent).
#
#   FUSION_TEST_MODEL=<dir> BINARY=./zig-out/bin/mlx-serve ./tests/test_fusion_fanout.sh [port]
#
# Needs the model's memory once (the arms run one after the other); SKIPs without a model.
source "$(dirname "$0")/_lib_models.sh"

set -u
source "$(dirname "$0")/lib/server.sh"

PORT="${1:-11492}"
BINARY="${BINARY:-./zig-out/bin/mlx-serve}"
MODEL="${FUSION_TEST_MODEL:-$(find_model ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit || echo "$HOME/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit")}"
N="${FUSION_TEST_N:-8}"
WORK="$(mktemp -d)"
SERVER_PID=""
FAIL=0
# One prompt set for both arms (fresh per run, so no cache from an earlier run serves it).
NONCE="$(uuidgen)"

cleanup() {
    srv_stop "$SERVER_PID"
    rm -rf "$WORK"
}
trap cleanup EXIT

if [ ! -x "$BINARY" ]; then
    echo "[fail] $BINARY not found — build first: zig build -Doptimize=ReleaseFast"
    exit 1
fi
if [ ! -d "$MODEL" ]; then
    echo "[skip] no model at $MODEL (set FUSION_TEST_MODEL)"
    exit 0
fi

cat > "$WORK/fleet.py" <<'PYEOF'
import json, sys, threading, urllib.request

port, n, out, nonce = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
shared = f"[fleet {nonce}]\n" + "".join(
    f"Rule {i}. Settlement batches carry an identifier, a value date, a currency, a payment count and a control sum; "
    "a batch whose control sum disagrees with the recomputed total is quarantined until an operator corrects it. "
    for i in range(96))
results = [None] * n
model_id = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30))["data"][0]["id"]

def ask(i):
    body = {"model": model_id, "stream": False, "temperature": 0, "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": shared},
                         {"role": "user", "content": f"Agent {i}: write a detailed, step-by-step operator runbook of at least 400 words for batch #{1000 + i}."}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    results[i] = {"text": j["choices"][0]["message"].get("content") or "", "prompt_tokens": j["usage"]["prompt_tokens"]}

threads = [threading.Thread(target=ask, args=(i,)) for i in range(n)]
for t in threads: t.start()
for t in threads: t.join()
models = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30))["data"][0]
json.dump({"results": results, "engine": models.get("meta", {}).get("engine"), "engines": models.get("engines")},
          open(out, "w"))
PYEOF

# run_arm <engine>: serves MODEL with that engine setting and writes $WORK/<engine>.json and .log.
run_arm() {
    local engine="$1" home="$WORK/home-$1"
    mkdir -p "$home/.mlx-serve"
    printf '{"%s": {"engine": "%s"}}\n' "$MODEL" "$engine" > "$home/.mlx-serve/model-settings.json"
    srv_preclean "$PORT"
    HOME="$home" "$BINARY" --model "$MODEL" --port "$PORT" --max-concurrent "$N" >"$WORK/$engine.log" 2>&1 &
    SERVER_PID=$!
    srv_wait_health "http://127.0.0.1:$PORT" 600 1 "$SERVER_PID" || { echo "[fail] $engine arm: no server"; tail -5 "$WORK/$engine.log"; exit 1; }
    python3 "$WORK/fleet.py" "$PORT" "$N" "$WORK/$engine.json" "$NONCE" || { echo "[fail] $engine arm: requests failed"; exit 1; }
    srv_stop "$SERVER_PID"
    SERVER_PID=""
}

run_arm mlx
run_arm fusion

python3 - "$WORK" "$N" <<'PYEOF' || FAIL=1
import json, re, sys
work, n = sys.argv[1], int(sys.argv[2])
# Greedy on both arms; a restored hybrid checkpoint is not bit-identical to a prefill and batched GLM moves its own
# near-ties run to run (two mlx arms part inside the opening), so only each reply's first line is held.
def opening(text): return text.strip().split("\n")[0]
ok = True
def check(cond, msg):
    global ok
    print(("[pass] " if cond else "[fail] ") + msg)
    ok = ok and cond
prefilled = {}
for arm in ("mlx", "fusion"):
    data = json.load(open(f"{work}/{arm}.json"))
    log = open(f"{work}/{arm}.log").read()
    check(all(r and r["text"].strip() for r in data["results"]), f"[1] {arm}: all {n} requests answered with text")
    # A module-owned state (DeepSeek-V4.1) logs its restores by position.
    hits = re.findall(r"\[hot-cache\] (?:reused (\d+)/|module restored source=\w+ id=\d+ position=(\d+))", log)
    reused = sum(int(a or b) for a, b in hits)
    prefilled[arm] = sum(r["prompt_tokens"] for r in data["results"]) - reused
    data["commits"] = len(re.findall(r"\[fusion\] committed the shared prefix", log))
    data["restores"] = len(hits)
    globals()[arm] = data
check(mlx["commits"] == 0, "[2] mlx: no shared-prefix commit")
check(fusion["commits"] == 1, f"[2] fusion: one shared-prefix commit (got {fusion['commits']})")
check(fusion["restores"] >= n - 2, f"[2] fusion: {fusion['restores']} of {n} requests restored the shared prefix")
check(prefilled["fusion"] * 3 <= prefilled["mlx"],
      f"[3] fusion prefilled {prefilled['fusion']} tokens, mlx {prefilled['mlx']}")
same = sum(opening(a["text"]) == opening(b["text"]) for a, b in zip(mlx["results"], fusion["results"]))
check(same >= n - 1, f"[5] {same} of {n} replies open with the same first line on both engines")
check(fusion["engine"] == "fusion" and "fusion" in (fusion["engines"] or []),
      f"[4] /v1/models: engine {fusion['engine']}, engines {fusion['engines']}")
sys.exit(0 if ok else 1)
PYEOF

[ "$FAIL" = 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }
