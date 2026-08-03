# LLM Gateway OpenAI-compatibility conformance suite

Runs LangChain's published **`ChatModelIntegrationTests`** against the AssemblyAI LLM
Gateway by pointing `langchain_openai.ChatOpenAI` at its `/v1/chat/completions` endpoint.

This is the canonical "is it actually OpenAI-compatible?" check: it's the same suite
LangChain uses to certify providers, and it drives the API the way real clients (LangChain,
the OpenAI SDK, deepagents) do. **A green run means those clients work; a red run names the
exact translation bug.** Because it routes every configured model through one suite, it
catches model-agnostic translation bugs in a single pass.

> **Standalone.** This is *not* part of the `assemblyai-cli` test gate — it hits the
> network, needs an API key, and depends on `langchain-tests` (not a CLI dependency). It
> belongs in the **gateway repo's CI**. Keep it out of the CLI's gate (don't add its deps to
> `uv.lock`); if you leave it in this checkout, gitignore the directory.

## Run

With [uv](https://docs.astral.sh/uv/) (recommended — it reads `pyproject.toml` and manages
the venv for you):

```sh
export ASSEMBLYAI_API_KEY=sk-...                      # required
export GATEWAY_MODELS="claude-sonnet-4-6,gpt-4o"      # OPTIONAL; defaults to every model
                                                      # the gateway's /models advertises
export GATEWAY_BASE_URL="https://llm-gateway.assemblyai.com/v1"   # optional (this is the default)

uv run pytest
```

With `GATEWAY_MODELS` unset, the harness discovers the model list from `GET /v1/models`, so
"every model the gateway sells" is the default question — a newly added model is covered
without a code change.

### All models, in parallel, with a report

`pytest` in one process runs models sequentially, and the suite is ~50 network-bound tests
per model. `run_all.py` forks one pytest per model instead (needed anyway — the report wants
per-model JUnit XML):

```sh
python run_all.py                 # every advertised model, 6 at a time, then build the report
python run_all.py --jobs 4        # throttle if the gateway rate-limits
python run_all.py --deploy        # ...and publish the report to Vercel
python run_all.py gpt-5.2 qwen3-32B   # just these
```

## Publishing the report

`build_report.py` writes **`report/site/index.html`**. A directory with an `index.html` at
its root is a complete static Vercel deployment as-is — no framework, no build step, no
`vercel.json`:

```sh
vercel login                              # once
vercel deploy --prod --yes report/site    # or: python run_all.py --deploy
```

> **Deploy `report/site`, never `report/`.** `report/log/` holds the raw `-vv` pytest output,
> which includes full gateway request/response bodies and request IDs. `report/site/` is
> generated to contain the HTML page and nothing else, so there's nothing there to leak.

`report/` is gitignored — it's large, machine-generated, and rebuilt by every run. Publish it
from CI rather than committing it.

`uv run` syncs the dependencies in `pyproject.toml` into `.venv` on first run and re-uses it
after. If `.venv` is already populated (or your environment blocks re-fetching freshly
published packages), skip the re-resolve with `uv run --no-sync pytest`.

Plain `pip` works too:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .          # or: pip install -r requirements.txt
pytest
```

> The dependencies live in **`pyproject.toml`**; `requirements.txt` is kept as a mirror for
> pip-only setups.

Each model becomes its own class — `TestGateway_claude_sonnet_4_6`, etc. — so a failure is
attributed to a specific model. With no `ASSEMBLYAI_API_KEY` set the suite skips cleanly, so
it's safe to drop into a CI matrix where the secret may be absent.

## Per-model capabilities (why the harness isn't one-size-fits-all)

The gateway advertises 29 models and they do **not** accept the same parameters. The harness
reads `supported_parameters` from `GET /v1/models` and only sends/asserts what a model claims
to support, because sending an unsupported parameter turns the whole suite red for a reason
that has nothing to do with OpenAI compatibility.

That mattered: the earlier hardcoded `temperature=0` made **`claude-opus-4-7` report 1 pass /
37 fail** — every failure a 400 `` `temperature` is deprecated for this model ``, none of them
a real bug. A conformance suite that emits false reds trains people to ignore it.

| Model(s) | Quirk | How the harness handles it |
|---|---|---|
| `claude-opus-4-7`, `claude-opus-4-8`, `claude-sonnet-5`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-terra` | 400 on `temperature` (`model X does not support temperature`) | omit `temperature` when `/models` doesn't list it |
| `gpt-5.6-luna`, `gpt-5.6-terra` | 400 on function tools unless reasoning is off | `reasoning_effort="none"` |
| `gemini-3.6-flash` | 400 `can only be used with model_region = 'global'` | `extra_body={"model_region": "global"}` |
| `qwen3.5-4b-32k-experimental` | 400 `does not support tools` | `has_tool_calling = False` |
| `gpt-oss-20b`, `gpt-oss-120b` | 400 `does not support stream` | **not handled** — see below |

The `model_region` and `reasoning_effort` quirks aren't discoverable from `/models`, so they
live in `EXTRA_BODY` / `REASONING_NONE` in `test_gateway_conformance.py`. Each was found by
probing, and each 400 names its own fix.

### Structured output transport

`ChatOpenAI.with_structured_output` defaults to `method="json_schema"`, which sends
`response_format`. Nine models 400 on that, so the default charged them ~8 failures each for
a transport *we* chose. `structured_output_kwargs` now switches those models to
`method="function_calling"`, which expresses the same intent through `tools`. The test then
measures whether structured output round-trips instead of whether we picked the right
transport.

### Streaming

`ChatModelIntegrationTests` has no `supports_streaming` capability flag, so `conftest.py`
skips the streaming-only tests at collection time for any model that doesn't advertise
`stream` — currently `gpt-oss-20b` and `gpt-oss-120b`, which 400 on `stream: true`. That
removed 14 identical reds that only restated what `/models` already says.

Note that **8 tests stream without "stream" in the name** — `test_tool_calling`,
`test_tool_calling_async`, `test_tool_calling_with_no_arguments`, `test_structured_output`,
`test_structured_output_async`, `test_structured_output_pydantic_2_v1`, `test_json_mode` — they
invoke normally and *then* stream. They're deliberately left enabled (`STREAMING_ONLY` in
`conftest.py` is derived from an AST walk for `.stream(`/`.astream(` calls, not from name
matching), because skipping them to spare the streaming half would throw away their
non-streaming coverage. Expect them to keep failing on a non-streaming model.

### Usage metadata

`returns_usage_metadata` is **off**, which makes the suite skip `test_usage_metadata` and
`test_usage_metadata_streaming`. The gateway reports usage on its own terms: no top-level
`model` (it comes back as `request.model`, so LangChain reads `model_name` as `None`), and no
`id`, `object`, or `created`. Token counts are returned both ways —
`prompt_tokens`/`completion_tokens` *and* `input_tokens`/`output_tokens`. Since the usage
envelope is a deliberate design difference rather than a translation bug, asserting on its
shape measured a decision, not compatibility. Flip the flag to `True` if the gateway ever
adopts the OpenAI usage envelope verbatim.

### Preflight

`smoke_models.py` sends the smallest request carrying the harness's assumptions (a
`temperature=0` call, the same call without it, and a tool call) to every advertised model.
It's the cheap way to tell "we sent something this model rejects" apart from "the gateway
mistranslated the response" before spending ~50 tests × 29 models:

```sh
ASSEMBLYAI_API_KEY=... python smoke_models.py     # table + report/preflight.json
```

## What the standard tests catch (mapped to the bugs we found)

| Standard test | Catches |
|---|---|
| `test_tool_calling`, `test_tool_calling_async` | Streaming/non-streaming tool calls parse — would fail on the **tool-call `id` nested inside `function`** bug (`id` comes back `None`). |
| **`test_tool_calling_with_no_arguments`** | A direct hit for the **empty-`arguments` → missing `tool_use.input`** bug — a tool called with no args, replayed, is exactly the 400/500 that wedges a session. |
| `test_tool_message_histories_string_content`, `test_tool_message_histories_list_content`, `test_tool_message_error_status` | Replaying a tool call + result (incl. an error result) and continuing — the multi-turn round-trip the gateway must not reject. |
| `test_structured_output`, `test_structured_output_optional_param` | Structured output (tool-calling under the hood) round-trips. |
| `test_usage_metadata`, `test_usage_metadata_streaming` | Token usage is reported in the OpenAI shape (`prompt_tokens`/`completion_tokens`), not Anthropic's `input_tokens`/`output_tokens`. |
| `test_stream`, `test_astream` | Streaming deltas assemble into a coherent message. |

## How to drive the fix

Send the gateway owner **one** report — "OpenAI tool-calling round-trip is broken" — with
this suite as the regression guard, and the ask as: *make `pytest -v` pass for every model in
CI.* That fixes the known bugs and prevents the next ones, instead of patching individual
JSON quirks one at a time.

## Notes / tuning

- Multimodal capabilities (image/PDF/audio inputs) are turned **off** in
  `test_gateway_conformance.py` so the run stays focused on text + tools. Flip the
  `supports_*` properties on if the gateway grows those features.
- `langchain-tests` and `langchain-openai` must be version-compatible; install the latest of
  both together. If a test references a capability flag your installed version doesn't have,
  pin both to the same `langchain` minor release.
