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
export GATEWAY_MODELS="claude-sonnet-4-6,gpt-4o"      # comma-separated; suite runs once per model
export GATEWAY_BASE_URL="https://llm-gateway.assemblyai.com/v1"   # optional (this is the default)

uv run pytest
```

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
