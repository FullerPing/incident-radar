"""Official Sentry SDK 3.x AI Agent Monitoring instrumentation layer.

Follows Sentry's Python SDK 3.x Manual Instrumentation specification:
- `gen_ai.invoke_agent` container spans (`invoke_agent {agent_name}`)
- `gen_ai.chat` sibling LLM spans (`chat {request_model}`) with `{role, parts}` messages
  (including `reasoning`, `tool_call`, `tool_call_response`, and `text` parts)
- `gen_ai.execute_tool` sibling tool spans (`execute_tool {tool_name}`) with error status
  and `error.type` so Sentry's Tool Errors widget populates accurately
- `gen_ai.memory.client` spans (`search_memory` / `upsert_memory`)
- `gen_ai.handoff` spans connecting `LogForensicsAgent` -> `PatchVerifierAgent`
- `gen_ai.conversation.id` + `set_user` scope attribution for Sentry Conversations
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import time
from typing import Any, Iterator
import warnings

import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA

from incident_radar.models import LLMResponse, SpanRecord, TokenUsage


PIPELINE_NAME = "incident-radar-triage"
MEMORY_STORE_ID = "incident-runbook-sqlite"

# Per-1M-token USD pricing table (input, cached_input, output) aligned with provider pricing.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.075, 0.60),
    "openai/gpt-4o": (2.50, 1.25, 10.00),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-helium": (1.50, 0.075, 7.50),
    "claude-3-5-sonnet": (3.00, 0.30, 15.00),
}


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Compute USD cost using Sentry's exact subset formula (cached is a subset of input)."""
    key = model.lower().removeprefix("mock/")
    rates = MODEL_PRICING_PER_1M.get(key)
    if rates is None:
        for prefix, candidate in MODEL_PRICING_PER_1M.items():
            if key.startswith(prefix):
                rates = candidate
                break
    if rates is None:
        warnings.warn(f"No price known for model {model!r}, so its cost is shown as 0", stacklevel=2)
        return 0.0

    input_rate, cache_read_rate, output_rate = rates
    uncached_input = max(0, usage.input_tokens - usage.cache_read_input_tokens)
    cost = (
        (uncached_input / 1_000_000.0) * input_rate
        + (usage.cache_read_input_tokens / 1_000_000.0) * cache_read_rate
        + (usage.output_tokens / 1_000_000.0) * output_rate
    )
    return cost


def init_sentry(
    dsn: str | None,
    environment: str = "dev-challenge",
    release: str = "incident-radar@0.1.0",
    transport: sentry_sdk.Transport | None = None,
) -> bool:
    """Initialize Sentry Python SDK 3.x with full Agent Tracing & GenAI data collection."""
    if not dsn and transport is None:
        # Disable cleanly for local offline runs without a DSN
        sentry_sdk.init(dsn="")
        return False

    effective_dsn = dsn or "https://public@example.ingest.sentry.io/0"
    init_kwargs: dict[str, Any] = {
        "dsn": effective_dsn,
        "traces_sample_rate": 1.0,
        "environment": environment,
        "release": release,
        "data_collection": {
            # Local variables in stack traces can hold the LLM API key
            "stack_frame_variables": False,
            "gen_ai": {
                "inputs": True,
                "outputs": True,
            }
        },
    }
    if transport is not None:
        init_kwargs["transport"] = transport

    sentry_sdk.init(**init_kwargs)
    return True


def flush_sentry(timeout: float = 5.0) -> None:
    """Flush buffered streamed spans and events before process exit."""
    sentry_sdk.flush(timeout=timeout)


def _json_attr(value: Any) -> str:
    """Serialize structured span attributes as compact JSON strings (required by Sentry SDK 3.x)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass
class LocalTraceRecorder:
    """Captures a local copy of emitted spans so CLI/HTML reports mirror Sentry exactly."""

    origin_ns: int = field(default_factory=time.perf_counter_ns)
    spans: list[SpanRecord] = field(default_factory=list)
    _id_stack: list[str] = field(default_factory=list)
    _seq: int = 0
    trace_id: str = ""

    def next_fallback_id(self) -> str:
        self._seq += 1
        return f"local-{self._seq:04d}"

    def push_span(self, span_obj: Any) -> tuple[str, str | None, str]:
        span_id = getattr(span_obj, "span_id", None) or self.next_fallback_id()
        trace_id = getattr(span_obj, "trace_id", None) or self.trace_id or "local-trace"
        if not self.trace_id and trace_id:
            self.trace_id = trace_id
        parent_id = getattr(span_obj, "_parent_span_id", None)
        if parent_id is None and self._id_stack:
            parent_id = self._id_stack[-1]
        self._id_stack.append(span_id)
        return span_id, parent_id, trace_id

    def pop_span(
        self,
        span_id: str,
        parent_id: str | None,
        trace_id: str,
        op: str,
        name: str,
        status: str,
        start_ns: int,
        end_ns: int,
        attributes: dict[str, Any],
    ) -> None:
        if self._id_stack and self._id_stack[-1] == span_id:
            self._id_stack.pop()
        self.spans.append(
            SpanRecord(
                span_id=span_id,
                parent_span_id=parent_id,
                trace_id=trace_id,
                op=op,
                name=name,
                status=status,
                start_ms=(start_ns - self.origin_ns) / 1_000_000.0,
                duration_ms=max(0.01, (end_ns - start_ns) / 1_000_000.0),
                attributes=dict(attributes),
            )
        )


@contextmanager
def conversation_scope(
    conversation_id: str,
    user_id: str,
    username: str,
    scenario: str,
    incident_id: str,
    service: str,
) -> Iterator[sentry_sdk.Scope]:
    """Isolate each incident run into a fresh trace + Sentry Conversation scope."""
    with sentry_sdk.new_scope() as scope:
        sentry_sdk.new_trace()
        scope.set_user({"id": user_id, "username": username})
        scope.set_attribute(SPANDATA.GEN_AI_CONVERSATION_ID, conversation_id)
        scope.set_attribute("incident_radar.scenario", scenario)
        scope.set_attribute("incident_radar.incident_id", incident_id)
        scope.set_attribute("incident_radar.service", service)
        scope.set_tag("scenario", scenario)
        scope.set_tag("incident_id", incident_id)
        scope.set_tag("service", service)
        yield scope


@contextmanager
def pipeline_span(
    recorder: LocalTraceRecorder,
    incident_id: str,
    service: str,
    scenario: str,
) -> Iterator[Any]:
    """Top-level workflow span wrapping the multi-agent triage pipeline."""
    op = "incident_radar.triage"
    name = f"triage {incident_id} ({scenario})"
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_PIPELINE_NAME: PIPELINE_NAME,
        "incident_radar.scenario": scenario,
        "incident_radar.incident_id": incident_id,
        "incident_radar.service": service,
    }
    start_ns = time.perf_counter_ns()
    status = "ok"
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span
        except Exception as exc:
            status = "error"
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            attrs["error.type"] = type(exc).__name__
            raise
        finally:
            if getattr(span, "status", None) == "error":
                status = "error"
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, status, start_ns, end_ns, attrs)


@contextmanager
def invoke_agent_span(
    recorder: LocalTraceRecorder,
    agent_name: str,
    model: str,
    provider: str,
    system_instructions: str,
    tool_definitions: list[dict[str, Any]],
    input_messages: list[dict[str, Any]],
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Create a Sentry `gen_ai.invoke_agent` container span."""
    op = OP.GEN_AI_INVOKE_AGENT
    name = f"invoke_agent {agent_name}"
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
        SPANDATA.GEN_AI_PIPELINE_NAME: PIPELINE_NAME,
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: model,
        SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS: system_instructions,
        SPANDATA.GEN_AI_TOOL_DEFINITIONS: _json_attr(tool_definitions),
        SPANDATA.GEN_AI_INPUT_MESSAGES: _json_attr(input_messages),
    }
    start_ns = time.perf_counter_ns()
    status = "ok"
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span, attrs
        except Exception as exc:
            status = "error"
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            attrs["error.type"] = type(exc).__name__
            raise
        finally:
            if getattr(span, "status", None) == "error":
                status = "error"
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, status, start_ns, end_ns, attrs)


def finalize_agent_span(
    span: Any,
    attrs: dict[str, Any],
    output_text: str,
    usage: TokenUsage,
    *,
    error: Exception | None = None,
) -> None:
    """Attach final output messages, aggregated token usage, and optional error status."""
    output_payload = _json_attr(
        [{"role": "assistant", "parts": [{"type": "text", "content": output_text}]}]
    )
    span.set_attribute(SPANDATA.GEN_AI_OUTPUT_MESSAGES, output_payload)
    # Note: Keep standard `gen_ai.usage.*` exclusively on child `gen_ai.chat` spans
    # so Sentry's Agents Dashboard never double-counts tokens across parent & child spans.
    # Attach agent-level rollups under custom `incident_radar.*` attributes instead.
    span.set_attribute("incident_radar.agent.input_tokens", usage.input_tokens)
    span.set_attribute("incident_radar.agent.output_tokens", usage.output_tokens)
    span.set_attribute("incident_radar.agent.total_tokens", usage.total_tokens)
    attrs["incident_radar.agent.input_tokens"] = usage.input_tokens
    attrs["incident_radar.agent.output_tokens"] = usage.output_tokens
    attrs["incident_radar.agent.total_tokens"] = usage.total_tokens

    if usage.cache_read_input_tokens > 0:
        span.set_attribute(
            "incident_radar.agent.cache_read_input_tokens",
            usage.cache_read_input_tokens,
        )
        attrs["incident_radar.agent.cache_read_input_tokens"] = usage.cache_read_input_tokens
    if usage.reasoning_output_tokens > 0:
        span.set_attribute(
            "incident_radar.agent.reasoning_output_tokens",
            usage.reasoning_output_tokens,
        )
        attrs["incident_radar.agent.reasoning_output_tokens"] = usage.reasoning_output_tokens

    if error is not None:
        span.status = "error"
        span.set_attribute("sentry.status.message", repr(error))
        span.set_attribute("error.type", type(error).__name__)
        attrs["error.type"] = type(error).__name__
        sentry_sdk.capture_exception(error)


@contextmanager
def chat_span(
    recorder: LocalTraceRecorder,
    agent_name: str,
    provider: str,
    request_model: str,
    system_instructions: str,
    tool_definitions: list[dict[str, Any]],
    input_messages: list[dict[str, Any]],
    temperature: float | None = 0.0,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Create a Sentry `gen_ai.chat` span for one LLM inference call."""
    op = OP.GEN_AI_CHAT
    name = f"chat {request_model}"
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: request_model,
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
        SPANDATA.GEN_AI_PIPELINE_NAME: PIPELINE_NAME,
        SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS: system_instructions,
        SPANDATA.GEN_AI_TOOL_DEFINITIONS: _json_attr(tool_definitions),
        SPANDATA.GEN_AI_INPUT_MESSAGES: _json_attr(input_messages),
    }
    if temperature is not None:
        attrs[SPANDATA.GEN_AI_REQUEST_TEMPERATURE] = temperature
    start_ns = time.perf_counter_ns()
    status = "ok"
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span, attrs
        except Exception as exc:
            status = "error"
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            attrs["error.type"] = type(exc).__name__
            sentry_sdk.capture_exception(exc)
            raise
        finally:
            if getattr(span, "status", None) == "error":
                status = "error"
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, status, start_ns, end_ns, attrs)


def record_chat_response(span: Any, attrs: dict[str, Any], response: LLMResponse) -> None:
    """Attach concrete response model, typed `{role, parts}` output, and token usage to `gen_ai.chat`."""
    output_json = _json_attr(response.to_sentry_output_messages())
    finish_json = _json_attr([response.finish_reason])

    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_MODEL, response.response_model)
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_ID, response.response_id)
    span.set_attribute(SPANDATA.GEN_AI_OUTPUT_MESSAGES, output_json)
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS, finish_json)
    span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, response.usage.input_tokens)
    span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, response.usage.output_tokens)
    span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, response.usage.total_tokens)

    if response.retry_wait_seconds:
        # This wait is inside the span's duration but is not model time
        span.set_attribute("incident_radar.llm.retry_wait_seconds", response.retry_wait_seconds)
        attrs["incident_radar.llm.retry_wait_seconds"] = response.retry_wait_seconds

    attrs[SPANDATA.GEN_AI_RESPONSE_MODEL] = response.response_model
    attrs[SPANDATA.GEN_AI_USAGE_INPUT_TOKENS] = response.usage.input_tokens
    attrs[SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS] = response.usage.output_tokens
    attrs[SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS] = response.usage.total_tokens

    if response.usage.cache_read_input_tokens > 0:
        span.set_attribute(
            SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            response.usage.cache_read_input_tokens,
        )
        attrs[SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = (
            response.usage.cache_read_input_tokens
        )
    if response.usage.reasoning_output_tokens > 0:
        span.set_attribute(
            SPANDATA.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
            response.usage.reasoning_output_tokens,
        )
        attrs[SPANDATA.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] = (
            response.usage.reasoning_output_tokens
        )


@contextmanager
def execute_tool_span(
    recorder: LocalTraceRecorder,
    agent_name: str,
    tool_name: str,
    tool_description: str,
    arguments: dict[str, Any],
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Create a Sentry `gen_ai.execute_tool` span with error-widget attribution on failure."""
    op = OP.GEN_AI_EXECUTE_TOOL
    name = f"execute_tool {tool_name}"
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
        SPANDATA.GEN_AI_PIPELINE_NAME: PIPELINE_NAME,
        SPANDATA.GEN_AI_TOOL_NAME: tool_name,
        SPANDATA.GEN_AI_TOOL_DESCRIPTION: tool_description,
        SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: _json_attr(arguments),
    }
    start_ns = time.perf_counter_ns()
    status = "ok"
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span, attrs
        except Exception as exc:
            status = "error"
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            attrs["error.type"] = type(exc).__name__
            sentry_sdk.capture_exception(exc)
            raise
        finally:
            if getattr(span, "status", None) == "error":
                status = "error"
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, status, start_ns, end_ns, attrs)


@contextmanager
def memory_span(
    recorder: LocalTraceRecorder,
    agent_name: str,
    operation: str,  # "search_memory" | "upsert_memory"
    *,
    query_text: str | None = None,
    record_id: str | None = None,
    store_id: str = MEMORY_STORE_ID,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Create an official Sentry `gen_ai.memory.client` span."""
    op = "gen_ai.memory.client"
    name = operation
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_OPERATION_NAME: operation,
        "gen_ai.memory.store.id": store_id,
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
    }
    if query_text is not None:
        attrs["gen_ai.memory.query.text"] = query_text
    if record_id is not None:
        attrs["gen_ai.memory.record.id"] = record_id

    start_ns = time.perf_counter_ns()
    status = "ok"
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span, attrs
        except Exception as exc:
            status = "error"
            span.status = "error"
            span.set_attribute("sentry.status.message", repr(exc))
            span.set_attribute("error.type", type(exc).__name__)
            attrs["error.type"] = type(exc).__name__
            raise
        finally:
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, status, start_ns, end_ns, attrs)


@contextmanager
def handoff_span(
    recorder: LocalTraceRecorder,
    from_agent: str,
    to_agent: str,
    payload_chars: int,
    compact: bool,
) -> Iterator[Any]:
    """Create a Sentry `gen_ai.handoff` span between LogForensicsAgent and PatchVerifierAgent."""
    op = OP.GEN_AI_HANDOFF
    name = f"handoff {from_agent} -> {to_agent}"
    attrs: dict[str, Any] = {
        "sentry.op": op,
        SPANDATA.GEN_AI_OPERATION_NAME: "handoff",
        SPANDATA.GEN_AI_AGENT_NAME: from_agent,
        SPANDATA.GEN_AI_PIPELINE_NAME: PIPELINE_NAME,
        "incident_radar.handoff.from_agent": from_agent,
        "incident_radar.handoff.to_agent": to_agent,
        "incident_radar.handoff.payload_chars": payload_chars,
        "incident_radar.handoff.compact": compact,
    }
    start_ns = time.perf_counter_ns()
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        span_id, parent_id, trace_id = recorder.push_span(span)
        try:
            yield span
        finally:
            end_ns = time.perf_counter_ns()
            recorder.pop_span(span_id, parent_id, trace_id, op, name, "ok", start_ns, end_ns, attrs)
