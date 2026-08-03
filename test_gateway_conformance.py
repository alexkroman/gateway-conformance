"""LangChain's standard chat-model conformance suite, run against the AssemblyAI LLM Gateway.

This points ``langchain_openai.ChatOpenAI`` at the gateway's OpenAI-compatible
``/v1/chat/completions`` endpoint and runs LangChain's published
``ChatModelIntegrationTests`` — the same suite LangChain uses to certify a provider as
OpenAI-compatible. Because real clients (LangChain, the OpenAI SDK, deepagents) drive the
API exactly the way this suite does, a green run here means those clients work; a red run
points at the exact translation bug.

It is a *standalone* harness — it is NOT part of the assemblyai-cli test gate (it hits the
network, needs an API key, and depends on `langchain-tests`, which the CLI doesn't ship).
Run it from the gateway repo's CI, once per model.

Run:

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    export ASSEMBLYAI_API_KEY=sk-...                       # required
    export GATEWAY_MODELS="claude-sonnet-4-6,gpt-4o"       # optional; defaults to EVERY model
                                                           # the gateway's /models advertises
    export GATEWAY_BASE_URL="https://llm-gateway.assemblyai.com/v1"   # optional; this is the default
    pytest -v

Each model gets its own test class (``TestGateway_<model>``), so failures are attributed
per model. See README.md for which standard tests catch which known bugs.

Per-model capabilities are read from the gateway's own ``GET /models`` response rather than
hardcoded, because models genuinely differ in what they accept: ``claude-opus-4-7`` rejects
``temperature`` with a 400, ``qwen3.5-4b-32k-experimental`` rejects ``tools``. Sending a
parameter a model doesn't support turns the whole suite red for a reason that has nothing to
do with OpenAI compatibility — a false red that hides the real translation bugs. Asserting
only what the gateway claims to support keeps every red meaningful.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

import pytest
from langchain_openai import ChatOpenAI
from langchain_tests.integration_tests import ChatModelIntegrationTests

GATEWAY_BASE_URL = os.environ.get("GATEWAY_BASE_URL", "https://llm-gateway.assemblyai.com/v1")
API_KEY = os.environ.get("ASSEMBLYAI_API_KEY")

# Request quirks that ``/models`` does not advertise, so they can't be derived. Each was
# found by probing (see smoke_models.py) and each 400 names its own fix, e.g.
# "model gemini-3.6-flash can only be used with model_region = 'global'".
EXTRA_BODY: dict[str, dict] = {
    "gemini-3.6-flash": {"model_region": "global"},
}
# These reject function tools unless reasoning is off: "Function tools with reasoning_effort
# are not supported for <model> in /v1/chat/completions [...] or set reasoning_effort to
# 'none'". The gateway applies a non-none default, so we have to say so explicitly.
REASONING_NONE = {"gpt-5.6-luna", "gpt-5.6-terra"}


def _advertised_capabilities() -> dict[str, set[str]]:
    """Map ``model id -> supported_parameters`` from the gateway's ``GET /models``.

    Returns ``{}`` if the gateway can't be reached; callers then fall back to assuming a
    model supports everything, which reproduces the old hardcoded behaviour rather than
    silently skipping tests.
    """
    req = urllib.request.Request(
        GATEWAY_BASE_URL.rstrip("/") + "/models", headers={"Authorization": API_KEY or ""}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.load(resp)
    except Exception:  # offline / bad key / gateway down — don't fail collection over it
        return {}
    return {m["id"]: set(m.get("supported_parameters") or []) for m in payload.get("data", [])}


CAPABILITIES = _advertised_capabilities() if API_KEY else {}

# Default to the gateway's full advertised list so "does it pass on every model?" is the
# out-of-the-box question. GATEWAY_MODELS narrows it for a targeted run or a CI shard.
_requested = os.environ.get("GATEWAY_MODELS", "")
MODELS = (
    [m.strip() for m in _requested.split(",") if m.strip()]
    if _requested.strip()
    else sorted(CAPABILITIES)
)


def _supports(model: str, param: str) -> bool:
    """Whether the gateway advertises ``param`` for ``model``.

    An unadvertised model (explicitly named in GATEWAY_MODELS, or a failed /models fetch) is
    assumed to support everything — better to get a real failure than a silent skip.
    """
    caps = CAPABILITIES.get(model)
    return True if caps is None else param in caps

# Skip the whole module (rather than erroring) when no key is configured, so `pytest` in a
# CI matrix without the secret is a clean no-op instead of a hard failure.
pytestmark = pytest.mark.skipif(
    not API_KEY, reason="set ASSEMBLYAI_API_KEY to run the gateway conformance suite"
)


class _GatewayConformance(ChatModelIntegrationTests):
    """Base case: wire ChatOpenAI to the gateway. One subclass per model is generated below.

    The capability flags below tell the suite what to assert. Tool calling, streaming, and
    tool-message round-trips are the point of this harness (that's where the gateway's
    OpenAI<->Anthropic translation bugs live), so they stay on wherever the model accepts
    them. The multimodal flags are off because they aren't what we're certifying here — flip
    them on if the gateway grows those.
    """

    MODEL = "claude-sonnet-4-6"

    @property
    def chat_model_class(self) -> type[ChatOpenAI]:
        return ChatOpenAI

    @property
    def chat_model_params(self) -> dict:
        params: dict = {
            "model": self.MODEL,
            "base_url": GATEWAY_BASE_URL,
            "api_key": API_KEY,
            # The gateway implements chat-completions, not the OpenAI Responses API that
            # langchain would otherwise prefer for some model ids.
            "use_responses_api": False,
        }
        # Only pin temperature where it's accepted. The reasoning-first models (opus-4-7/4-8,
        # sonnet-5, gpt-5.5, gpt-5.6-*) 400 on it outright, and sending it anyway is what made
        # claude-opus-4-7 report 37 spurious failures in the previous run.
        if _supports(self.MODEL, "temperature"):
            params["temperature"] = 0
        if self.MODEL in REASONING_NONE:
            params["reasoning_effort"] = "none"
        if self.MODEL in EXTRA_BODY:
            params["extra_body"] = EXTRA_BODY[self.MODEL]
        return params

    # --- capabilities under test -------------------------------------------------------
    @property
    def has_tool_calling(self) -> bool:
        return _supports(self.MODEL, "tools")

    @property
    def has_structured_output(self) -> bool:
        # LangChain drives structured output through tool calling, so `tools` is the
        # capability that matters here — not `response_format` (that's json mode, below).
        return _supports(self.MODEL, "tools")

    @property
    def structured_output_kwargs(self) -> dict:
        """Steer structured output away from `response_format` where it isn't supported.

        `ChatOpenAI.with_structured_output` defaults to `method="json_schema"`, which sends
        `response_format`. Nine models 400 on that (`model X does not support
        response_format`), so the default charged them ~8 failures each for a request we
        chose to send. `method="function_calling"` expresses the same intent through `tools`,
        which they do support — so the test measures whether structured output round-trips
        rather than whether we picked the wrong transport.
        """
        if _supports(self.MODEL, "response_format"):
            return {}
        return {"method": "function_calling"}

    # NOTE: json mode (`response_format`) is advertised by most models but left off, so this
    # run stays comparable to the previous baseline. `supports_json_mode` can be wired to
    # `_supports(self.MODEL, "response_format")` to add that dimension.

    @property
    def returns_usage_metadata(self) -> bool:
        """Off: the gateway reports usage on its own terms, not LangChain's.

        This is the suite's own opt-out (it makes `test_usage_metadata` and
        `test_usage_metadata_streaming` call `pytest.skip`), so we're declaring a deliberate
        difference rather than muting a failure.

        The gateway's response envelope isn't OpenAI's: there's no top-level `model` (it comes
        back as `request.model`, so LangChain reads `model_name` as None), and no `id`,
        `object` or `created` either. Token counts are reported both ways —
        `prompt_tokens`/`completion_tokens` alongside `input_tokens`/`output_tokens`. Since
        usage accounting is intentionally ours and not LangChain's, asserting on its shape
        measures a design decision, not compatibility. Flip this to True if the gateway ever
        adopts the OpenAI usage envelope verbatim.
        """
        return False

    # --- capabilities intentionally out of scope (toggle on if the gateway supports them) -
    @property
    def supports_image_inputs(self) -> bool:
        return False

    @property
    def supports_image_urls(self) -> bool:
        return False

    @property
    def supports_pdf_inputs(self) -> bool:
        return False

    @property
    def supports_audio_inputs(self) -> bool:
        return False


def _make_case(model: str) -> type[_GatewayConformance]:
    """Build a ``TestGateway_<model>`` subclass pinned to ``model`` for pytest to collect."""
    name = "TestGateway_" + re.sub(r"\W+", "_", model)
    return type(name, (_GatewayConformance,), {"MODEL": model})


# Register one collectable test class per model (the `_GatewayConformance` base, not named
# `Test*`, is not collected on its own).
for _model in MODELS:
    _case = _make_case(_model)
    globals()[_case.__name__] = _case
