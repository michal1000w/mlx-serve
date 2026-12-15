#!/usr/bin/env python3
r"""Probe a preheated, isolated Ciru Ergo server with the Amazon DSpark sidecar.

Start the server on loopback with --warmup-full, --log-level debug, at least
two concurrent slots, and a hot prefix cache. Capture its output in a fresh
log. Run with no other traffic to that listener. Mixed streams may trigger
the MoE scheduler's logged yield from drafting to plain decode.

    python3 tests/test_ergo.py --port 11472 --model MODEL_ID \
        --drafter-path "$ERGO_DSPARK" --log "$SERVER_LOG"
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
import json
import math
import os
from pathlib import Path
import re
import sys
from threading import Barrier
import time
import uuid

HOST = "127.0.0.1"
LISTEN = "Server listening on http://"
TARGET = "[plugin] ergo serves ergo (64 layers)"
DRAFTER = "DFlash drafter ready"
MARKOV = "[dflash] dspark: markov head rank=256, rope theta=1000000 (neox)"
COMPANY_YIELD = "dflash=disabled (company: decoding plain in the batched group)"
LIMIT = 1 << 20
ROWS = 34


class ProbeError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ProbeError(message)


def port_number(text):
    port = int(text)
    if not 11472 <= port <= 65535:
        raise ValueError("port must be in 11472–65535")
    return port


def check_identity(listing, model, sidecar):
    matches = [row for row in listing["data"] if row["id"] == model]
    require(len(matches) == 1, f"exact model ID {model!r} is missing or ambiguous")
    row = matches[0]
    require(row.get("owned_by") == "mlx-serve" and row.get("loaded") is True
            and row.get("state") == "ready", f"{model!r} is not a ready local model")
    meta = row["meta"]
    keys = ("architecture", "engine", "num_layers", "hidden_size", "vocab_size")
    require(tuple(meta.get(k) for k in keys) == ("ergo", "mlx", 64, 8192, 262144),
            f"{model!r} is not the expected Ergo architecture")
    path = Path(meta.get("drafter_path") or "")
    require(meta.get("drafter_loaded") is True and path.is_absolute()
            and path.resolve() == sidecar.resolve(), f"unexpected sidecar {path}")


def log_lines(log, prefix):
    return [line for line in map(str.strip, log.splitlines()) if line.startswith(prefix)]


def check_startup(log, port):
    require(log_lines(log, LISTEN) == [f"{LISTEN}{HOST}:{port}"],
            "log must show one listener on the selected loopback port")
    require(log_lines(log, TARGET) == [TARGET] and log_lines(log, MARKOV) == [MARKOV],
            "log must show one Ergo load and the Amazon DSpark Markov head")
    drafts = log_lines(log, DRAFTER)
    require(len(drafts) == 1, "log must show one ready draft binding")
    match = re.search(r"block_size=([2-9])\b.*targets=\{\s*1,\s*16,\s*31,\s*46,\s*61\s*\}", drafts[0])
    require(match, "unexpected DSpark verify width or Ergo tap IDs")
    return int(match[1])


class LogWindow:
    def __init__(self, path, port):
        self.path = path
        stat = path.stat()
        self.inode = stat.st_dev, stat.st_ino
        self.block = check_startup(path.read_text(errors="replace"), port)
        self.mark()

    def mark(self):
        stat = self.path.stat()
        require((stat.st_dev, stat.st_ino) == self.inode, "server log was replaced")
        return stat.st_size

    def since(self, start):
        size = self.mark()
        require(0 <= size - start <= LIMIT, "server log was truncated or exceeded the window limit")
        with self.path.open("rb") as source:
            stat = os.fstat(source.fileno())
            require((stat.st_dev, stat.st_ino) == self.inode, "server log was replaced")
            source.seek(start)
            data = source.read(size - start)
        require(len(data) == size - start and self.mark() >= size, "server log changed during read")
        return data.decode(errors="replace")


def check_arm(log, arms, block):
    require(not log_lines(log, (LISTEN, TARGET, DRAFTER)), "server restarted or reloaded")
    mixed = any(arms) and not all(arms)
    headers = log_lines(log, "POST /v1/completions (")
    require(len(headers) == len(arms) and all("temp=0.00," in line for line in headers),
            "log does not show the expected isolated greedy requests")
    expected = [
        f"[spec-wiring] mtp=false dflash={flag} drafter=false pld=false "
        f"(slot: drafter_flag={flag} dflash_handle={flag} drafter_handle=false)"
        for flag in (str(arm).lower() for arm in arms)
    ]
    require(sorted(log_lines(log, "[spec-wiring]")) == sorted(expected), "incorrect request spec wiring")
    yields = log_lines(log, COMPANY_YIELD)
    require(not yields or (mixed and yields == [COMPANY_YIELD]), "unexpected company yield")
    stats = log_lines(log, "[spec-stats] mode=")
    require(len(stats) == sum(arms), "unexpected number of draft verify summaries")
    accepted = 0
    for line in stats:
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        require(fields.get("mode") == "dflash" and fields.get("block_size") == str(block)
                and fields.get("copies") == "0/0/0", "unexpected draft verify mode")
        attempts, accepts = int(fields["attempts"]), int(fields["accepts"])
        require(attempts > 0 and 0 <= accepts <= attempts * (block - 1),
                "no valid native draft verify attempt")
        require(mixed or accepts > 0, "no valid native draft acceptance")
        require(not yields or fields.get("runtime_disabled") == "true", "company yield missing from draft stats")
        accepted += accepts
    return accepted


@dataclass(frozen=True)
class Reply:
    text: str
    finish: str
    cached: int
    tokens: int
    first: float = 0
    end: float = 0

    def greedy(self):
        return self.text, self.finish, self.tokens


def read_reply(text, finish, usage, first=0, end=0):
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    tokens = usage["completion_tokens"]
    require(usage["prompt_tokens"] == ROWS and type(cached) is int and 0 <= cached <= ROWS
            and type(tokens) is int and tokens > 0, "invalid usage or wrong prompt width")
    require(isinstance(text, str) and text and finish in ("length", "stop"), "invalid completion")
    return Reply(text, finish, cached, tokens, first, end)


def parse_stream(response, model):
    parts = []
    first = end = 0
    reason = usage = request_id = None
    done = False
    remaining = LIMIT
    while raw := response.readline(remaining + 1):
        remaining -= len(raw)
        require(remaining >= 0, "stream exceeded size limit")
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        require(not done and line.startswith(b"data:"), "unexpected SSE frame")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            continue
        event = json.loads(payload)
        require(event.get("error") is None and event.get("model") == model, "invalid SSE event or model")
        request_id = request_id or event.get("id")
        require(event.get("id") == request_id, "stream switched completion IDs")
        choices = event["choices"]
        if not choices:
            require(reason is not None and usage is None, "unexpected SSE usage")
            usage = event["usage"]
            continue
        require(len(choices) == 1 and reason is None and choices[0]["index"] == 0,
                "unexpected SSE choice")
        choice = choices[0]
        text = choice["text"]
        if text:
            first = first or time.monotonic()
            parts.append(text)
        reason = choice["finish_reason"]
        if reason is not None:
            end = time.monotonic()
    require(done and usage is not None, "incomplete SSE stream")
    return read_reply("".join(parts), reason, usage, first, end)


def check_overlap(a, b):
    require(max(a[0], b[0]) < min(a[1], b[1]), "two streamed slots did not overlap")


class Client:
    def __init__(self, port, model, timeout):
        self.port = port_number(port)
        self.model = model
        self.timeout = timeout

    def exchange(self, path, body=None, stream=False):
        method = "POST" if body is not None else "GET"
        conn = http.client.HTTPConnection(HOST, self.port, timeout=self.timeout if body else 10)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json", "Connection": "close"})
            with conn.getresponse() as response:
                require(response.status == 200, f"{method} {path}: HTTP {response.status}")
                if stream:
                    return parse_stream(response, self.model)
                data = response.read(LIMIT + 1)
                require(len(data) <= LIMIT, f"{path} reply exceeded size limit")
                return json.loads(data)
        finally:
            conn.close()

    def ready(self, sidecar):
        require(self.exchange("/health").get("status") == "ok", "server is not ready")
        check_identity(self.exchange("/v1/models"), self.model, sidecar)

    def tokenize(self, text):
        return self.exchange("/tokenize", {"model": self.model, "content": text})["tokens"]

    def complete(self, prompt, enabled, *, stream=False, stop=None, max_tokens=48):
        body = dict(model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=0, top_p=1,
                    top_k=0, min_p=0, repeat_penalty=1, presence_penalty=0, frequency_penalty=0,
                    enable_drafter=enabled, enable_mtp=False, enable_pld=False, stream=stream)
        if stream:
            body["stream_options"] = {"include_usage": True}
        if stop:
            body["stop"] = [stop]
        wire = self.exchange("/v1/completions", body, stream)
        if stream:
            return wire
        require(wire.get("error") is None and wire.get("model") == self.model, "invalid response or model")
        choices = wire["choices"]
        require(len(choices) == 1 and choices[0]["index"] == 0, "unexpected response choices")
        return read_reply(choices[0]["text"], choices[0]["finish_reason"], wire["usage"])


def number_prompt(client, step):
    nonce = uuid.uuid4().hex[:8]
    prefix = client.tokenize(f"{nonce}. Complete this arithmetic progression using the same "
                             "comma separated format. Only write the next numbers in the sequence below.")
    suffix = client.tokenize("\n" + ", ".join(str(i * step) for i in range(1, 7)) + ",")
    require(0 < len(suffix) < ROWS and len(prefix) + len(suffix) >= ROWS,
            "could not construct a 34-token completion prompt")
    return prefix[:ROWS - len(suffix)] + suffix


def check_plain_to_draft(client, log):
    prompt = number_prompt(client, 1)
    start = log.mark()
    plain = client.complete(prompt, False)
    check_arm(log.since(start), (False,), log.block)
    require(plain.cached < ROWS - 1, "plain-to-draft fixture already had a full prefix")

    start = log.mark()
    draft = client.complete(prompt, True)
    evidence = log.since(start)
    require(draft.greedy() == plain.greedy(), "plain-to-draft changed the greedy completion")
    accepted = check_arm(evidence, (True,), log.block)
    require(draft.cached == 0, "plain-to-draft reused prefix rows without assistant taps")
    require(f"[hot-cache] Ergo DSpark missing taps; re-forwarding {ROWS - 1} cached prompt tokens" in evidence,
            "plain-to-draft did not exercise a full cached prefix with missing taps")
    print(f"PASS plain-to-draft kept greedy parity and accepted {accepted} drafts")


def run(client, log):
    a, b = number_prompt(client, 1), number_prompt(client, 2)

    def serial(prompt, enabled, **options):
        start = log.mark()
        reply = client.complete(prompt, enabled, **options)
        evidence = log.since(start)
        return reply, evidence, check_arm(evidence, (enabled,), log.block)

    def check_reuse(reply, evidence, label):
        require(reply.cached > 0 and re.search(
            rf"(?m)^[ \t]*\[hot-cache\] (?:full reuse|reused) {reply.cached}/{ROWS}\b", evidence
        ), f"{label} replay did not restore the Ergo prefix")

    draft, _, accepted = serial(a, True)
    require(ROWS - draft.cached > 32, "cache reuse bypassed the 32-row prefill boundary")
    warm, evidence, warm_accepted = serial(a, True)
    check_reuse(warm, evidence, "drafted")
    restore = re.search(r"(?m)^[ \t]*\[hot-cache\] dflash context restored: (\d+) tokens from base (\d+)\b", evidence)
    require(restore and sum(map(int, restore.groups())) == warm.cached,
            "drafted replay did not restore the assistant context through the cached prefix")
    require(warm.greedy() == draft.greedy(), "drafted replay changed the greedy completion")
    print(f"PASS drafted replay restored {warm.cached} tokens and accepted {warm_accepted} drafts")

    # Finish the model's token budget on the stop marker so its draft stats are published.
    starts = [match.start() for match in re.finditer(r"\S+", warm.text)]
    stop_at = next((i for i in reversed(starts[1:]) if warm.text.find(warm.text[i:]) == i), None)
    require(stop_at is not None, "drafted baseline did not generate a unique stop suffix")
    stopped, _, stop_accepted = serial(
        a, True, stream=True, stop=warm.text[stop_at:], max_tokens=warm.tokens
    )
    require(stopped.finish == "stop" and stopped.text == warm.text[:stop_at],
            "drafted stream did not stop at the reference byte boundary")
    print(f"PASS drafted streamed stop with {stop_accepted} native accepts")

    plain, evidence, _ = serial(a, False)
    require(plain.greedy() == draft.greedy(), "drafting changed the greedy completion")
    check_reuse(plain, evidence, "plain")
    print(f"PASS 34-token prefill, greedy parity, {accepted} native accepts, {plain.cached} cached tokens")

    words = list(re.finditer(r"\S+", plain.text))
    stops = [m for m in words[2:-1] if plain.text.find(m[0]) == m.start()]
    require(stops, "baseline did not generate a unique interior stop candidate")
    stop = stops[len(stops) // 2]
    stopped, _, _ = serial(a, False, stream=True, stop=stop[0])
    require(stopped.finish == "stop" and stopped.text == plain.text[:stop.start()],
            "stream did not stop at the reference byte boundary")
    print("PASS streamed stop")

    other, _, _ = serial(b, False)
    require(other.text != plain.text, "concurrent slot fixtures generated indistinguishable text")
    for mixed in (False, True):
        first_prompt, reference = a, plain
        if mixed:
            first_prompt = number_prompt(client, 1)
            reference, _, _ = serial(first_prompt, True)
            require(reference.text != other.text, "mixed slot fixtures generated indistinguishable text")
        barrier = Barrier(2, timeout=10)

        def parallel(prompt, enabled):
            barrier.wait()
            return client.complete(prompt, enabled, stream=True)

        start = log.mark()
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = pool.submit(parallel, first_prompt, mixed), pool.submit(parallel, b, False)
            first, second = (request.result() for request in requests)
        evidence = log.since(start)
        if mixed and log_lines(evidence, COMPANY_YIELD):
            print("OBSERVED mixed company yield to concurrent plain decode")
        accepts = check_arm(evidence, (mixed, False), log.block)
        check_overlap((first.first, first.end), (second.first, second.end))
        require((first.greedy(), second.greedy()) == (reference.greedy(), other.greedy()),
                "concurrent slots diverged from their serial completions")
        if mixed:
            print(f"PASS mixed streams match their serial completions. DSpark verified with {accepts} accepts")
        else:
            print("PASS two overlapping streams match the serial completions")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", required=True, type=port_number)
    parser.add_argument("--model", required=True, help="exact ID from the selected server's /v1/models")
    parser.add_argument("--drafter-path", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--plain-to-draft-only", action="store_true",
                        help="run only the warm prefix regression")
    parser.add_argument("--timeout", type=float, default=900, help="generation socket timeout in seconds")
    args = parser.parse_args(argv)
    if not args.model.strip() or not args.drafter_path.is_absolute() or not (
        math.isfinite(args.timeout) and args.timeout > 0
    ):
        parser.error("provide a model ID, an absolute drafter path and a positive finite timeout")
    try:
        log = LogWindow(args.log, args.port)
        client = Client(args.port, args.model, args.timeout)
        client.ready(args.drafter_path)
        check_plain_to_draft(client, log)
        if not args.plain_to_draft_only:
            run(client, log)
        client.ready(args.drafter_path)
    except (ProbeError, OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        print(f"FAIL Ergo integration: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
