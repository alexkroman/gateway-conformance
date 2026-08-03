"""Skip streaming tests for models the gateway says can't stream.

`ChatModelIntegrationTests` has no `supports_streaming` capability flag (unlike
`supports_image_inputs` and friends), so there's no in-class way to turn its streaming tests
off. `gpt-oss-20b` and `gpt-oss-120b` reject `stream: true` outright:

    400 {"metadata": {"errors": ["model gpt-oss-20b does not support stream"]}}

That produced 7 identical reds per model — noise that says nothing beyond "this model has no
streaming", which `GET /v1/models` already told us. Skip them at collection time instead, so
the reds that remain are ones a client would actually be surprised by.

The skip is driven by the gateway's advertised `supported_parameters`, not a hardcoded model
list, so a new non-streaming model is handled automatically.
"""

from __future__ import annotations

import pytest

from test_gateway_conformance import _supports

# Tests whose *only* purpose is streaming — safe to skip wholesale.
#
# Determined by walking the suite's AST for `.stream(`/`.astream(` calls, not by matching
# "stream" in the name. That matters: test_tool_calling, test_tool_calling_async,
# test_tool_calling_with_no_arguments, test_structured_output, test_structured_output_async,
# test_structured_output_pydantic_2_v1 and test_json_mode ALSO stream, as a second pass after
# a normal invoke. They are deliberately NOT in this set — skipping them to spare the
# streaming half would throw away their non-streaming coverage, which is the more important
# half. Expect those to keep failing for a non-streaming model; that's an honest red.
STREAMING_ONLY = {
    "test_stream",
    "test_astream",
    "test_stream_events_v3",
    "test_astream_events_v3",
    "test_stream_with_model_override",
    "test_astream_with_model_override",
    "test_usage_metadata_streaming",
    "test_stream_time",
}


def pytest_collection_modifyitems(config, items):
    """Mark streaming tests as skipped on models that don't advertise `stream`."""
    for item in items:
        model = getattr(getattr(item, "cls", None), "MODEL", None)
        if not model or _supports(model, "stream"):
            continue
        # Strip the pytest parametrisation suffix: "test_stream[model0]" -> "test_stream".
        base = item.name.split("[", 1)[0]
        if base in STREAMING_ONLY:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"{model} does not advertise `stream` in /v1/models "
                           f"supported_parameters (gateway 400s on stream: true)"
                )
            )
