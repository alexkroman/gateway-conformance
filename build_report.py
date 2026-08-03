#!/usr/bin/env python3
"""Build an HTML conformance report from the per-model JUnit XMLs in report/xml/.

Each model's LangChain ChatModelIntegrationTests run is written to report/xml/<model>.xml
by run_all.py. This collates them into a single self-contained page: a model x outcome
summary matrix plus a per-model breakdown of every test, with failure messages inlined for
the reds.

Output goes to report/site/index.html. That directory is the *only* deployable artifact —
it holds no raw logs, so `vercel deploy report/site` can't leak the request/response bodies
captured in report/log/. See README for the deploy step.
"""

from __future__ import annotations

import datetime
import glob
import html
import os

try:
    # The XMLs we parse are our own local pytest output (trusted), but defusedxml
    # hardens against malformed/hostile XML for free when it's available.
    import defusedxml.ElementTree as ET
except ImportError:  # pragma: no cover - fallback for minimal envs
    import xml.etree.ElementTree as ET

XML_DIR = "report/xml"
# A directory with index.html at its root is a complete static Vercel deployment as-is —
# no framework, no build step, no vercel.json required.
OUT = "report/site/index.html"

# Preferred display order: family-grouped, matching `GET /v1/models`. This is only a sort
# hint — any XML for a model not listed here is still picked up by the glob fallback in
# main(), so a newly added gateway model shows up in the report without a code change.
MODEL_ORDER = [
    # Anthropic
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5-20251101",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5-20251001",
    # OpenAI
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1",
    "gpt-oss-120b",
    "gpt-oss-20b",
    # Google
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    # Qwen
    "qwen3-next-80b-a3b",
    "qwen3-32B",
    "qwen3.5-4b-32k-experimental",
]


def safe(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def classify(case) -> str:
    """One outcome per testcase: error > failed > skipped > passed."""
    if case.find("error") is not None:
        return "error"
    if case.find("failure") is not None:
        return "failed"
    if case.find("skipped") is not None:
        return "skipped"
    return "passed"


def detail(case) -> str:
    node = case.find("failure")
    if node is None:
        node = case.find("error")
    if node is None:
        node = case.find("skipped")
    if node is None:
        return ""
    msg = node.get("message", "") or ""
    body = node.text or ""
    return (msg + "\n\n" + body).strip()


def parse_model(model: str):
    """Return (tests, list-of-(testname, outcome, detail)) for one model, or None if no XML."""
    path = os.path.join(XML_DIR, f"{safe(model)}.xml")
    if not os.path.exists(path):
        return None
    tree = ET.parse(path)
    cases = []
    for case in tree.iter("testcase"):
        outcome = classify(case)
        cases.append((case.get("name", "?"), outcome, detail(case)))
    cases.sort(key=lambda c: c[0])
    return cases


COLORS = {
    "passed": "#1f9d55",
    "failed": "#e3342f",
    "error": "#b91c1c",
    "skipped": "#8795a1",
}


def counts(cases):
    c = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for _, outcome, _ in cases:
        c[outcome] += 1
    return c


def main():
    results = {}
    for model in MODEL_ORDER:
        cases = parse_model(model)
        if cases is not None:
            results[model] = cases
    # Pick up any models not in MODEL_ORDER (defensive).
    for path in sorted(glob.glob(os.path.join(XML_DIR, "*.xml"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        if not any(safe(m) == stem for m in results):
            cases = parse_model(stem)
            if cases:
                results[stem] = cases

    generated = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = []
    parts.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Gateway conformance report</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       margin: 0; padding: 2rem; background: #0d1117; color: #e6edf3; }}
h1 {{ font-size: 1.6rem; margin: 0 0 .25rem; }}
.sub {{ color: #8b949e; margin: 0 0 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 2rem; }}
th, td {{ padding: .5rem .7rem; text-align: left; border-bottom: 1px solid #21262d; }}
th {{ color: #8b949e; font-weight: 600; font-size: .85rem; text-transform: uppercase; letter-spacing: .03em; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.pill {{ display: inline-block; padding: .1rem .5rem; border-radius: 999px; font-size: .8rem; font-weight: 600; color: #fff; }}
.bar {{ display: flex; height: 10px; border-radius: 5px; overflow: hidden; min-width: 120px; }}
.bar span {{ display: block; }}
details {{ border: 1px solid #21262d; border-radius: 8px; margin-bottom: .75rem; background: #161b22; }}
summary {{ cursor: pointer; padding: .75rem 1rem; font-weight: 600; list-style: none; display: flex; align-items: center; gap: .75rem; }}
summary::-webkit-details-marker {{ display: none; }}
.model-name {{ font-size: 1.05rem; }}
.case {{ padding: .35rem 1rem; border-top: 1px solid #21262d; display: flex; gap: .6rem; align-items: baseline; }}
.case code {{ color: #c9d1d9; }}
.dot {{ width: .6rem; height: .6rem; border-radius: 50%; flex: 0 0 auto; margin-top: .45rem; }}
pre {{ background: #0d1117; border: 1px solid #21262d; border-radius: 6px; padding: .6rem; overflow-x: auto;
      font-size: .8rem; color: #ffa198; margin: .25rem 0 .5rem 1.2rem; white-space: pre-wrap; }}
.ok {{ color: #3fb950; }} .bad {{ color: #f85149; }} .meh {{ color: #8b949e; }}
</style></head><body>
<h1>LLM Gateway — OpenAI-compatibility conformance</h1>
<p class="sub">LangChain <code>ChatModelIntegrationTests</code> against
<code>llm-gateway.assemblyai.com/v1</code> · {len(results)} models · generated {generated}</p>
""")

    # Summary matrix.
    parts.append("<table><thead><tr><th>Model</th><th class='num'>Pass</th><th class='num'>Fail</th>"
                 "<th class='num'>Error</th><th class='num'>Skip</th><th class='num'>Total</th>"
                 "<th>Result</th><th style='width:35%'>Breakdown</th></tr></thead><tbody>")
    for model, cases in results.items():
        c = counts(cases)
        total = sum(c.values())
        bad = c["failed"] + c["error"]  # skips don't count against the verdict
        if bad == 0:
            verdict = "<span class='pill' style='background:#1f9d55'>PASS</span>"
        else:
            verdict = f"<span class='pill' style='background:#e3342f'>{bad} FAIL</span>"
        seg = ""
        for k in ("passed", "failed", "error", "skipped"):
            if c[k]:
                pct = 100 * c[k] / total
                seg += f"<span style='background:{COLORS[k]};width:{pct:.2f}%' title='{k}: {c[k]}'></span>"
        parts.append(
            f"<tr><td><code>{html.escape(model)}</code></td>"
            f"<td class='num ok'>{c['passed']}</td>"
            f"<td class='num bad'>{c['failed'] or ''}</td>"
            f"<td class='num bad'>{c['error'] or ''}</td>"
            f"<td class='num meh'>{c['skipped'] or ''}</td>"
            f"<td class='num'>{total}</td>"
            f"<td>{verdict}</td>"
            f"<td><div class='bar'>{seg}</div></td></tr>"
        )
    parts.append("</tbody></table>")

    # Per-model detail.
    for model, cases in results.items():
        c = counts(cases)
        bad = c["failed"] + c["error"]
        status_dot = COLORS["passed"] if bad == 0 else COLORS["failed"]
        open_attr = " open" if bad else ""
        parts.append(
            f"<details{open_attr}><summary>"
            f"<span class='dot' style='background:{status_dot};margin-top:0'></span>"
            f"<span class='model-name'><code>{html.escape(model)}</code></span>"
            f"<span class='meh' style='font-weight:400'>"
            f"{c['passed']} passed · {c['failed']} failed · {c['error']} error · {c['skipped']} skipped"
            f"</span></summary>"
        )
        for name, outcome, det in cases:
            dot = COLORS[outcome]
            parts.append(f"<div class='case'><span class='dot' style='background:{dot}'></span>"
                         f"<div><code>{html.escape(name)}</code>")
            if outcome in ("failed", "error") and det:
                snippet = det if len(det) < 4000 else det[:4000] + "\n… (truncated)"
                parts.append(f"<pre>{html.escape(snippet)}</pre>")
            parts.append("</div></div>")
        parts.append("</details>")

    parts.append("</body></html>")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("".join(parts))
    print(f"wrote {OUT} ({len(results)} models)")


if __name__ == "__main__":
    main()
