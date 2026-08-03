#!/usr/bin/env python3
"""Run the conformance suite once per gateway model, in parallel, then build the report.

The suite is ~50 network-bound tests per model, so running models sequentially is dominated
by waiting. Each model gets its own pytest process (`-k` won't do — we need per-model JUnit
XML for the report), and processes run concurrently up to --jobs.

By default this covers *every* model the gateway advertises via `GET /v1/models`, which is
the whole point: the question this repo answers is "is the gateway OpenAI-compatible for
everything it sells?", and that list changes without notice.

Run:

    export ASSEMBLYAI_API_KEY=...
    python run_all.py                  # every advertised model
    python run_all.py --jobs 4         # throttle if the gateway rate-limits
    python run_all.py claude-opus-4-7 gemini-3.6-flash   # just these
    python run_all.py --deploy         # ...and publish the report to Vercel

Outputs report/xml/<model>.xml (parsed by build_report.py), report/log/<model>.log (the full
pytest output, kept because -vv tracebacks carry the gateway's raw 400/500 bodies), and
report/site/index.html (the deployable report).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request

BASE = os.environ.get("GATEWAY_BASE_URL", "https://llm-gateway.assemblyai.com/v1")
XML_DIR = "report/xml"
LOG_DIR = "report/log"


def safe(name: str) -> str:
    """Match build_report.py's filename scheme so it can find our XMLs."""
    return "".join(c if c.isalnum() else "_" for c in name)


def advertised_models(key: str) -> list[str]:
    req = urllib.request.Request(BASE.rstrip("/") + "/models", headers={"Authorization": key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [m["id"] for m in json.load(resp)["data"]]


def run_model(model: str) -> tuple[str, int, float]:
    """Run the suite for one model; return (model, pytest returncode, elapsed seconds).

    A non-zero return code is the normal case for a model with conformance failures — the
    XML is what matters, so we record the code and keep going rather than aborting the run.
    """
    started = time.monotonic()
    xml = os.path.join(XML_DIR, f"{safe(model)}.xml")
    log = os.path.join(LOG_DIR, f"{safe(model)}.log")
    env = {**os.environ, "GATEWAY_MODELS": model}
    with open(log, "w") as fh:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
             f"--junitxml={xml}", "test_gateway_conformance.py"],
            env=env, stdout=fh, stderr=subprocess.STDOUT,
        )
    return model, proc.returncode, time.monotonic() - started


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="*", help="models to run (default: all advertised)")
    ap.add_argument("--jobs", type=int, default=6, help="concurrent pytest processes")
    ap.add_argument("--no-report", action="store_true", help="skip building the HTML report")
    ap.add_argument("--deploy", action="store_true",
                    help="publish report/site to Vercel production after building")
    args = ap.parse_args()

    key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not key:
        print("ASSEMBLYAI_API_KEY is not set", file=sys.stderr)
        return 2

    models = args.models or advertised_models(key)
    os.makedirs(XML_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    print(f"running {len(models)} models, {args.jobs} at a time\n")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futures = [ex.submit(run_model, m) for m in models]
        # as_completed, NOT ex.map: map yields in *submission* order, so one slow model
        # (gpt-5 is a reliable offender — reasoning tokens, and the suite sets no max_tokens)
        # silently withholds the lines for every model that finished behind it. The run looks
        # hung when it's fine. Print each model the moment it lands instead.
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            model, code, secs = future.result()
            results.append((model, code))
            # rc 0 = all green; 1 = tests failed (expected); anything else = pytest itself
            # broke (collection error, bad env), which is worth calling out distinctly.
            flag = "PASS" if code == 0 else ("fail" if code == 1 else f"PYTEST-ERR({code})")
            print(f"  [{done:2}/{len(models)}] {model:32} {flag:16} {secs:6.1f}s", flush=True)

    broken = [m for m, c in results if c not in (0, 1)]
    if broken:
        print(f"\npytest itself errored for: {', '.join(broken)} — check report/log/",
              file=sys.stderr)

    if not args.no_report:
        print()
        subprocess.run([sys.executable, "build_report.py"], check=True)

    if args.deploy:
        if args.no_report:
            print("--deploy needs the report; drop --no-report", file=sys.stderr)
            return 2
        print()
        # Deploy only report/site — it contains index.html and nothing else, so the raw
        # pytest logs in report/log (full request/response bodies) never leave the machine.
        # --yes skips the interactive "link to which project?" prompt.
        subprocess.run(["vercel", "deploy", "--prod", "--yes", "report/site"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
