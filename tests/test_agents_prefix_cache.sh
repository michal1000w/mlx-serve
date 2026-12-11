#!/bin/bash
# test_agents_prefix_cache.sh — an agent fleet on a hybrid (in-place SSM) model keeps its prefix cache, read through
# `usage.prompt_tokens_details.cached_tokens`:
#   1. turn N+1 of a session restores to the end of turn N (prompt + completion, slack 16), MTP on and off;
#   2. a sibling with the same system+tools block restores at least that block (the leading-block checkpoint);
#   3. 8 agents taking turns on one cache key keep their tips in a cache first filled with one-off conversations.
#
#   AGENTS_CACHE_TEST_MODEL=<qwen4 / qwen3.5 dir> ./tests/test_agents_prefix_cache.sh [port]
source "$(dirname "$0")/_lib_models.sh"
source "$(dirname "$0")/lib/server.sh"

set -u
PORT="${1:-11320}"
BASE="http://127.0.0.1:$PORT"
MODEL="${AGENTS_CACHE_TEST_MODEL:-$(find_model mlx-community/Qwen4-35B-A3B-4bit mlx-community/Qwen4-35B-A3B-oQ4e-mtp-1207 || true)}"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; NC='\033[0m'

if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_agents_prefix_cache: no hybrid model (set AGENTS_CACHE_TEST_MODEL)"
    exit 0
fi
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
[ -x "$BINARY" ] || { echo -e "${RED}FAIL${NC} $BINARY not built"; exit 1; }

srv_preclean "$PORT"
LOG=$(mktemp)
"$BINARY" --model "$MODEL" --serve --port "$PORT" --host 127.0.0.1 --max-concurrent 8 --prefix-cache-entries 8 --prefix-cache-disk off \
    --log-level info --log-file off > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; rm -f "$LOG"' EXIT
srv_wait_health "$BASE" 300 1 "$SRV" || { echo -e "${RED}FAIL${NC} server never healthy"; tail -20 "$LOG"; exit 1; }

python3 - "$BASE" <<'PY'
import json, sys, urllib.request
BASE = sys.argv[1]
GREEN, RED, NC = "\033[0;32m", "\033[0;31m", "\033[0m"
TOOLS = [{"type": "function", "function": {"name": n, "description": f"{n} a path in the repository.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
         for n in ("read_file", "list_dir", "grep", "write_file")]
SYS = "You are a coding agent. Answer in one short sentence or make exactly one tool call.\n\n" + \
      "\n".join(f"Rule {i}: keep module {i} free of global state and document every exported symbol." for i in range(400))
# A task longer than the prompt-end checkpoint's backoff, so only the block's own checkpoint can serve a sibling.
TASK = " Context: " + " ".join(f"file{i}.zig" for i in range(120))

def chat(messages, mtp=True, max_tokens=64):
    body = {"model": "mlx-serve", "messages": messages, "tools": TOOLS, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": False, "enable_mtp": mtp, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    u = d["usage"]
    return d["choices"][0]["message"], u["prompt_tokens"], u["completion_tokens"], \
        u.get("prompt_tokens_details", {}).get("cached_tokens", 0)

def follow(msg):
    out = [{"role": "assistant", "content": msg.get("content") or ""}]
    if msg.get("tool_calls"):
        out[0]["tool_calls"] = msg["tool_calls"]
        out += [{"role": "tool", "tool_call_id": tc.get("id", "x"), "content": "ok: 3 matches"} for tc in msg["tool_calls"]]
    else:
        out.append({"role": "user", "content": "Continue."})
    return out

fails = 0
def check(ok, desc):
    global fails
    print(f"  {GREEN + 'PASS' if ok else RED + 'FAIL'}{NC} {desc}")
    fails += 0 if ok else 1

for mtp in (True, False):
    hist = [{"role": "system", "content": SYS}, {"role": "user", "content": f"Task (mtp={mtp}): find where the cache commits." + TASK}]
    msg, p, g, _ = chat(hist, mtp)
    for turn in (1, 2):
        hist += follow(msg)
        msg, p2, g2, cached = chat(hist, mtp)
        check(cached >= p + g - 16, f"mtp={mtp} turn {turn + 1} restores turn {turn}'s end ({cached} >= {p + g - 16})")
        p, g = p2, g2

_, _, _, cached = chat([{"role": "system", "content": SYS}, {"role": "user", "content": "Sibling: list the tests directory." + TASK}])
_, block_and_probe, _, _ = chat([{"role": "system", "content": SYS}, {"role": "user", "content": "x"}], max_tokens=1)
# The probe's user turn "x" and the assistant header follow the block: about 20 tokens.
check(cached >= block_and_probe - 24, f"a sibling restores the system+tools block ({cached} >= {block_and_probe - 24})")
# A cache full of one-off conversations under other keys, then a fleet of 8 agents on one key, round-robin.
for i in range(16):
    chat([{"role": "system", "content": f"One-off assistant {i}. " + "Be brief. " * 60}, {"role": "user", "content": f"Say hi {i}."}], max_tokens=8)
FLEET = "You are agent of fleet F. Answer in one short sentence or make exactly one tool call.\n\n" + \
        "\n".join(f"Guide {i}: prefer small diffs in package {i} and test every change." for i in range(150))
hist = [[{"role": "system", "content": FLEET}, {"role": "user", "content": f"Agent {a}: inspect package {a}." + TASK}] for a in range(8)]
need = [None] * 8
kept = total = 0
for step in range(3):
    for a in range(8):
        msg, p, g, cached = chat(hist[a])
        if need[a] is not None:
            total += 1
            kept += cached >= need[a] - 16
        need[a] = p + g
        hist[a] += follow(msg)
check(kept >= total - 1, f"a fleet of 8 in a cache full of other keys keeps its tips ({kept}/{total})")
sys.exit(1 if fails else 0)
PY
