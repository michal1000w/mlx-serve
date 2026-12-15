"""Check DeepSeek V4.1 request fields against a loaded local server."""
import argparse
import http.client
import json


def post(port, endpoint, payload, expected=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", "/v1/" + endpoint, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read().decode()
        if response.status != expected:
            raise AssertionError((endpoint, response.status, data[:500]))
        if payload.get("stream") and expected == 200:
            return [json.loads(line[6:]) for line in data.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"]
        return json.loads(data)
    finally:
        conn.close()


def check(port, model):
    common = {"model": model, "temperature": 0}
    user = {"role": "user", "content": "Look up Paris."}
    chat = dict(common, messages=[user], max_tokens=96)
    responses = dict(common, input="What is 2+3?", max_output_tokens=16)
    for endpoint, body, reason in [
        ("chat/completions", dict(chat, reasoning_effort=0), "effort"),
        ("messages", dict(chat, output_config={"effort": 101}), "effort"),
        ("responses", dict(responses, reasoning={"effort": 1.5}), "effort"),
        ("chat/completions", dict(chat, messages=[dict(user, task="title")]), "task"),
        ("chat/completions", dict(chat, tools=[{"type": "function", "namespace": "",
                                               "function": {"name": "lookup"}}]), "namespace"),
    ]:
        error = post(port, endpoint, body, 400)["error"]
        assert reason in error["message"].lower(), error

    choice = {"type": "function", "namespace": "search", "function": {"name": "lookup"}}
    tool = dict(choice, function={"name": "lookup", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}})
    for stream in (False, True):
        reply = post(port, "responses", dict(responses, stream=stream, reasoning={"effort": 37}))
        envelopes = [event["response"] for event in reply if "response" in event] if stream else [reply]
        assert envelopes and all(env["reasoning"]["effort"] == 37 for env in envelopes), envelopes
        reply = post(port, "chat/completions", dict(chat, stream=stream, reasoning_effort="none",
                                                    tools=[tool], tool_choice=choice))
        parts = [c["delta"] for event in reply for c in event["choices"]] if stream else [reply["choices"][0]["message"]]
        calls = [call for part in parts for call in part.get("tool_calls", [])]
        assert calls and calls[0]["namespace"] == "search", calls
        assert "".join(c["function"].get("name", "") for c in calls) == "lookup", calls
        assert json.loads("".join(c["function"].get("arguments", "") for c in calls)) == {"city": "Paris"}, calls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    check(args.port, args.model)
    print("PASS DeepSeek V4.1 request fields")
