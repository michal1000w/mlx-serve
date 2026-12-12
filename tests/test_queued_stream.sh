#!/bin/bash
# test_queued_stream.sh — a streaming request past the submit queue (`--max-concurrent` + 32 in flight) opens its
# stream within ~1 s (SSE head + role chunk), hears keepalives while it waits, and completes once room frees.
#
#   QUEUED_STREAM_TEST_MODEL=<dir> ./tests/test_queued_stream.sh [port]
source "$(dirname "$0")/_lib_models.sh"
source "$(dirname "$0")/lib/server.sh"

set -u
PORT="${1:-11340}"
BASE="http://127.0.0.1:$PORT"
MODEL="${QUEUED_STREAM_TEST_MODEL:-$(find_model mlx-community/gemma-4-e4b-it-4bit mlx-community/Qwen4-35B-A3B-oQ4e-mtp-1207 || true)}"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; NC='\033[0m'

if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
    echo -e "${YELLOW}SKIP${NC} test_queued_stream: no model (set QUEUED_STREAM_TEST_MODEL)"
    exit 0
fi
BINARY="${MLX_SERVE_BINARY:-./zig-out/bin/mlx-serve}"
[ -x "$BINARY" ] || { echo -e "${RED}FAIL${NC} $BINARY not built"; exit 1; }

srv_preclean "$PORT"
LOG=$(mktemp)
"$BINARY" --model "$MODEL" --serve --port "$PORT" --host 127.0.0.1 --max-concurrent 1 --prefix-cache-disk off \
    --log-level info --log-file off > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; rm -f "$LOG"' EXIT
srv_wait_health "$BASE" 300 1 "$SRV" || { echo -e "${RED}FAIL${NC} server never healthy"; tail -20 "$LOG"; exit 1; }

python3 - "$PORT" <<'PY'
import http.client, json, sys, threading, time
PORT = int(sys.argv[1])
GREEN, RED, NC = "\033[0;32m", "\033[0;31m", "\033[0m"
FULL = 1 + 32  # --max-concurrent 1 plus the submit queue

def body(i, n):
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": f"Story {i}: count slowly."}], "max_tokens": n,
                       "ignore_eos": True, "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}})

def hold(i):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    c.request("POST", "/v1/chat/completions", body(i, 600), {"Content-Type": "application/json"})
    c.getresponse().read()

holders = [threading.Thread(target=hold, args=(i,), daemon=True) for i in range(FULL)]
for t in holders: t.start()
time.sleep(2.0)

t0 = time.time()
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
c.request("POST", "/v1/chat/completions", body("late", 8), {"Content-Type": "application/json"})
r = c.getresponse()
head_s = time.time() - t0
lines = []
first_data_s = None
first_content_s = None
while True:
    line = r.fp.readline()
    if not line: break
    line = line.decode().strip()
    if line.startswith("data:") and first_data_s is None: first_data_s = time.time() - t0
    if first_content_s is None and '"content":"' in line and '"content":""' not in line: first_content_s = time.time() - t0
    lines.append(line)
    if line == "data: [DONE]": break
total_s = time.time() - t0
busy = sum(t.is_alive() for t in holders)
fails = 0
def check(ok, msg):
    global fails
    print(f"  {GREEN + 'PASS' if ok else RED + 'FAIL'}{NC} {msg}")
    fails += 0 if ok else 1
role = next((l for l in lines if l.startswith("data:") and '"role":"assistant"' in l), None)
check(r.status == 200 and head_s < 3.0, f"a request past the queue gets its SSE head at once ({head_s:.1f}s, status {r.status})")
check(role is not None and first_data_s is not None and first_data_s < 3.0, f"... and its role chunk ({first_data_s}s)")
check(total_s > 1.5, f"... after really waiting for queue room ({total_s:.1f}s)")
# Keepalives come every 5 s (STREAM_KEEPALIVE_MS): only a wait for the first token longer than that must carry one.
if first_content_s is not None and first_content_s > 6.5:
    check(any(l.startswith(": keepalive") for l in lines), f"... and keepalives while it waits ({first_content_s:.1f}s to its first token)")
else:
    print(f"  (no keepalive required: first token after {first_content_s}s)")
check(lines[-1:] == ["data: [DONE]"] and sum('"content"' in l for l in lines) >= 2, "... and completes once room frees")
print(f"  ({busy} holders still running at the end)")
sys.exit(1 if fails else 0)
PY
RC=$?
[ "$RC" = "0" ] && echo -e "${GREEN}ALL PASS${NC} test_queued_stream" || { tail -20 "$LOG"; exit 1; }
