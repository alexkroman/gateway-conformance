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
    export GATEWAY_MODELS="claude-sonnet-4-6,gpt-4o"       # comma-separated; suite runs per model
    export GATEWAY_BASE_URL="https://llm-gateway.assemblyai.com/v1"   # optional; this is the default
    pytest -v

Each model gets its own test class (``TestGateway_<model>``), so failures are attributed
per model. See README.md for which standard tests catch which known bugs.
"""

from __future__ import annotations

import os
import re

import pytest
from langchain_openai import ChatOpenAI
from langchain_tests.integration_tests import ChatModelIntegrationTests

GATEWAY_BASE_URL = os.environ.get("GATEWAY_BASE_URL", "https://llm-gateway.assemblyai.com/v1")
API_KEY = os.environ.get("ASSEMBLYAI_API_KEY")
MODELS = [
    m.strip() for m in os.environ.get("GATEWAY_MODELS", "claude-sonnet-4-6").split(",") if m.strip()
]

# Skip the whole module (rather than erroring) when no key is configured, so `pytest` in a
# CI matrix without the secret is a clean no-op instead of a hard failure.
pytestmark = pytest.mark.skipif(
    not API_KEY, reason="set ASSEMBLYAI_API_KEY to run the gateway conformance suite"
)


class _GatewayConformance(ChatModelIntegrationTests):
    """Base case: wire ChatOpenAI to the gateway. One subclass per model is generated below.

    The capability flags below tell the suite what to assert. Tool calling, streaming, and
    tool-message round-trips are the point of this harness (that's where the gateway's
    OpenAI<->Anthropic translation bugs live), so they stay on. The multimodal flags are off
    because they aren't what we're certifying here — flip them on if the gateway grows those.
    """

    MODEL = "claude-sonnet-4-6"

    @property
    def chat_model_class(self) -> type[ChatOpenAI]:
        return ChatOpenAI

    @property
    def chat_model_params(self) -> dict:
        return {
            "model": self.MODEL,
            "base_url": GATEWAY_BASE_URL,
            "api_key": API_KEY,
            # The gateway implements chat-completions, not the OpenAI Responses API that
            # langchain would otherwise prefer for some model ids.
            "use_responses_api": False,
            "temperature": 0,
        }

    # --- capabilities under test -------------------------------------------------------
    @property
    def has_tool_calling(self) -> bool:
        return True

    @property
    def has_structured_output(self) -> bool:
        return True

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
