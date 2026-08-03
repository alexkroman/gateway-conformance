#!/usr/bin/env python3
"""Per-model preflight for the conformance harness.

The full ChatModelIntegrationTests suite is ~50 network tests per model, so before running
it across every model the gateway advertises, this sends the *smallest request that carries
the harness's own assumptions* — `temperature=0` plus a tool definition, optionally streamed
— and records what the gateway does with it.

The point is to separate two very different kinds of red:

  * the harness sent something this model doesn't accept (our bug — a false red), and
  * the model accepted the request and the gateway mistranslated the response (the real
    conformance bug this suite exists to catch).

Run: ASSEMBLYAI_API_KEY=... python smoke_models.py
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("GATEWAY_BASE_URL", "https://llm-gateway.assemblyai.com/v1")
KEY = os.environ["ASSEMBLYAI_API_KEY"]

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def post(path: str, payload: dict, timeout: int = 90):
    """POST JSON; return (status, parsed-or-raw-body). Non-2xx comes back, it doesn't raise."""
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": KEY, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:  # timeouts, connection resets
        return 0, f"{type(e).__name__}: {e}"


def err_text(body: str) -> str:
    """Pull the human-readable message out of an error body, whatever shape it's in."""
    try:
        d = json.loads(body)
    except Exception:
        return body[:200].replace("\n", " ")
    e = d.get("error", d)
    if isinstance(e, dict):
        return str(e.get("message") or e)[:200]
    return str(e)[:200]


def probe(model: str) -> dict:
    """Run the three probes that decide whether the harness can run against `model`."""
    out = {"model": model}

    # 1. Does it accept the harness's hardcoded temperature=0?
    st, body = post("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "temperature": 0,
        "max_tokens": 32,
    })
    out["temp"] = "ok" if st == 200 else f"{st}: {err_text(body)}"

    # 2. And without it? (Isolates temperature as the cause of any failure above.)
    st, body = post("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 32,
    })
    out["plain"] = "ok" if st == 200 else f"{st}: {err_text(body)}"

    # 3. Tool calling — the capability the harness asserts on unconditionally. We check the
    #    request is accepted AND that a tool_call comes back with a non-null top-level id,
    #    which is the known gateway translation bug.
    st, body = post("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
        "tools": [TOOL],
        "max_tokens": 256,
    })
    if st != 200:
        out["tools"] = f"{st}: {err_text(body)}"
    else:
        try:
            msg = json.loads(body)["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            if not tcs:
                out["tools"] = "200 but no tool_calls"
            elif not tcs[0].get("id"):
                out["tools"] = "200 tool_call but id=None (translation bug)"
            else:
                out["tools"] = "ok"
        except Exception as e:
            out["tools"] = f"200 unparseable: {e}"
    return out


def main():
    req = urllib.request.Request(BASE + "/models", headers={"Authorization": KEY})
    with urllib.request.urlopen(req, timeout=60) as r:
        models = [m["id"] for m in json.load(r)["data"]]

    print(f"{len(models)} models advertised by {BASE}\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(probe, models))

    print("%-32s %-14s %-14s %s" % ("model", "temp=0", "no-temp", "tool calling"))
    print("-" * 110)
    for r in results:
        print("%-32s %-14s %-14s %s" % (
            r["model"], r["temp"][:13], r["plain"][:13], r["tools"]))

    os.makedirs("report", exist_ok=True)
    with open("report/preflight.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote report/preflight.json")


if __name__ == "__main__":
    main()
