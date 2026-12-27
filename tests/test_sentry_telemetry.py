"""Deep Sentry SDK 3.x transport capture tests verifying exact span hierarchy & GenAI attributes.

Runs against REAL `sentry-sdk` (no SDK mocking!) with a custom `sentry_sdk.Transport` that
decodes actual streamed span v2 envelopes (`application/vnd.sentry.items.span.v2+json`) and
exception event envelopes — guaranteeing Sentry's AI Agents Dashboard, AI Spans waterfall,
Tool Errors widget, and Conversations replay will ingest every attribute cleanly.
"""

from __future__ import annotations

import json

from incident_radar.agents import IncidentTriagePipeline
from incident_radar.config import DEFAULT_WORKSPACE, RuntimeConfig, ScenarioConfig
from incident_radar.telemetry import flush_sentry
from tests.conftest import CapturedSentryStore


DEPRECATED_ATTRIBUTES = (
    "gen_ai.request.messages",
    "gen_ai.request.available_tools",
    "gen_ai.response.text",
    "gen_ai.response.tool_calls",
    "gen_ai.tool.input",
    "gen_ai.tool.output",
    "gen_ai.usage.input_tokens.cached",
    "gen_ai.usage.output_tokens.reasoning",
)


def _cfg(scenario_name: str) -> RuntimeConfig:
    return RuntimeConfig(
        workspace=DEFAULT_WORKSPACE,
        scenario=ScenarioConfig.from_name(scenario_name),
        provider="mock",
        model="gpt-4o-mini",
        api_key=None,
        sentry_dsn="https://testkey@o12345.ingest.sentry.io/67890",
        sentry_environment="pytest",
        sentry_release="incident-radar@test",
        fast_mode=True,
    )


def test_sentry_buggy_vs_fixed_envelopes_hierarchy_and_attributes(
    sentry_capture: CapturedSentryStore,
) -> None:
    buggy_summary = IncidentTriagePipeline(_cfg("buggy")).run()
    fixed_summary = IncidentTriagePipeline(_cfg("fixed")).run()
    flush_sentry(timeout=5.0)

    assert len(sentry_capture.spans) > 20, "Expected rich streamed spans from both runs"

    # Separate spans by trace_id (verifies new_trace() created two distinct traces!)
    assert buggy_summary.trace_id != fixed_summary.trace_id
    assert buggy_summary.conversation_id != fixed_summary.conversation_id

    buggy_spans = [s for s in sentry_capture.spans if s["trace_id"] == buggy_summary.trace_id]
    fixed_spans = [s for s in sentry_capture.spans if s["trace_id"] == fixed_summary.trace_id]
    assert len(buggy_spans) > len(fixed_spans)

    for label, spans, expected_conv_id in (
        ("buggy", buggy_spans, buggy_summary.conversation_id),
        ("fixed", fixed_spans, fixed_summary.conversation_id),
    ):
        by_id = {s["span_id"]: s for s in spans}

        # 1. Every span carries Conversations ID + User attribution + zero deprecated attributes
        for sp in spans:
            attrs = sp["attrs"]
            assert attrs.get("gen_ai.conversation.id") == expected_conv_id, (
                f"{label} span {sp['name']} missing gen_ai.conversation.id"
            )
            assert attrs.get("user.id") == "oncall-sre-01"
            assert attrs.get("user.name") == "oncall-engineer"
            for dep in DEPRECATED_ATTRIBUTES:
                assert dep not in attrs, f"Found deprecated attribute {dep} on {sp['name']}"

        # 2. Verify exact root -> agent/handoff -> chat/tool/memory parent-child hierarchy
        roots = [s for s in spans if s["attrs"].get("sentry.op") == "incident_radar.triage"]
        assert len(roots) == 1
        root = roots[0]
        assert root.get("parent_span_id") is None

        agent_spans = [s for s in spans if s["attrs"].get("sentry.op") == "gen_ai.invoke_agent"]
        assert {s["attrs"].get("gen_ai.agent.name") for s in agent_spans} == {
            "LogForensicsAgent",
            "PatchVerifierAgent",
        }
        for ag in agent_spans:
            assert ag["parent_span_id"] == root["span_id"]
            assert ag["attrs"]["gen_ai.operation.name"] == "invoke_agent"
            # Verify no double-counting of gen_ai.usage.* on parent invoke_agent spans
            assert "gen_ai.usage.input_tokens" not in ag["attrs"]
            assert "gen_ai.usage.output_tokens" not in ag["attrs"]
            # Valid JSON messages
            json.loads(ag["attrs"]["gen_ai.input.messages"])
            json.loads(ag["attrs"]["gen_ai.output.messages"])

        handoffs = [s for s in spans if s["attrs"].get("sentry.op") == "gen_ai.handoff"]
        assert len(handoffs) == 1
        assert handoffs[0]["parent_span_id"] == root["span_id"]

        agent_ids = {s["span_id"]: s["attrs"]["gen_ai.agent.name"] for s in agent_spans}

        # 3. Verify `gen_ai.chat` spans are direct children of invoke_agent (siblings to tools!)
        chat_spans = [s for s in spans if s["attrs"].get("sentry.op") == "gen_ai.chat"]
        assert len(chat_spans) >= 4
        for cs in chat_spans:
            attrs = cs["attrs"]
            assert cs["parent_span_id"] in agent_ids
            assert attrs["gen_ai.agent.name"] == agent_ids[cs["parent_span_id"]]
            assert attrs["gen_ai.operation.name"] == "chat"
            # Scripted runs must not pass for a real model in Sentry
            assert attrs["gen_ai.provider.name"] == "mock"
            assert attrs["gen_ai.request.model"] == "mock/gpt-4o-mini"
            assert attrs["gen_ai.response.model"] == "mock/gpt-4o-mini"
            assert attrs["gen_ai.system_instructions"]

            # Messages follow Sentry `{role, parts}` schema
            in_msgs = json.loads(attrs["gen_ai.input.messages"])
            out_msgs = json.loads(attrs["gen_ai.output.messages"])
            assert isinstance(in_msgs, list) and all("parts" in m for m in in_msgs)
            assert isinstance(out_msgs, list) and all("parts" in m for m in out_msgs)

            # Token usage & Sentry subset invariants
            in_tok = attrs["gen_ai.usage.input_tokens"]
            out_tok = attrs["gen_ai.usage.output_tokens"]
            tot_tok = attrs["gen_ai.usage.total_tokens"]
            cache_tok = attrs.get("gen_ai.usage.cache_read.input_tokens", 0)
            reason_tok = attrs.get("gen_ai.usage.reasoning.output_tokens", 0)
            assert in_tok > 0 and out_tok > 0
            assert tot_tok == in_tok + out_tok
            assert 0 <= cache_tok <= in_tok
            assert 0 <= reason_tok <= out_tok

        # 4. Verify `gen_ai.execute_tool` spans are siblings to `gen_ai.chat` (parent is invoke_agent)
        tool_spans = [s for s in spans if s["attrs"].get("sentry.op") == "gen_ai.execute_tool"]
        assert len(tool_spans) >= 5
        for ts in tool_spans:
            attrs = ts["attrs"]
            parent = by_id[ts["parent_span_id"]]
            assert parent["attrs"]["sentry.op"] == "gen_ai.invoke_agent"
            assert attrs["gen_ai.operation.name"] == "execute_tool"
            assert attrs["gen_ai.tool.name"]
            json.loads(attrs["gen_ai.tool.call.arguments"])
            if ts["status"] == "ok":
                assert "gen_ai.tool.call.result" in attrs
            else:
                assert attrs.get("error.type")
                assert attrs.get("sentry.status.message")

    # 5. Buggy-specific Sentry signals: 4 MetricQueryError tool spans + 1 IncidentReportSchemaError agent span
    buggy_error_tools = [
        s
        for s in buggy_spans
        if s["attrs"].get("sentry.op") == "gen_ai.execute_tool" and s["status"] == "error"
    ]
    assert len(buggy_error_tools) == 4
    assert all(s["attrs"]["gen_ai.tool.name"] == "query_metrics_window" for s in buggy_error_tools)
    assert all(s["attrs"]["error.type"] == "MetricQueryError" for s in buggy_error_tools)

    buggy_verifier = [
        s
        for s in buggy_spans
        if s["attrs"].get("sentry.op") == "gen_ai.invoke_agent"
        and s["attrs"].get("gen_ai.agent.name") == "PatchVerifierAgent"
    ][0]
    assert buggy_verifier["status"] == "error"
    assert buggy_verifier["attrs"]["error.type"] == "IncidentReportSchemaError"

    # 6. Fixed-specific Sentry signals: 0 tool errors, prompt caching active, memory hit + upsert!
    fixed_error_spans = [s for s in fixed_spans if s["status"] == "error"]
    assert len(fixed_error_spans) == 0

    fixed_cached_total = sum(
        s["attrs"].get("gen_ai.usage.cache_read.input_tokens", 0)
        for s in fixed_spans
        if s["attrs"].get("sentry.op") == "gen_ai.chat"
    )
    assert fixed_cached_total > 0

    buggy_mem = [s for s in buggy_spans if s["attrs"].get("sentry.op") == "gen_ai.memory.client"]
    fixed_mem = [s for s in fixed_spans if s["attrs"].get("sentry.op") == "gen_ai.memory.client"]
    assert len(buggy_mem) == 1 and buggy_mem[0]["attrs"]["gen_ai.memory.record.count"] == 0
    assert len(fixed_mem) == 2
    assert fixed_mem[0]["attrs"]["gen_ai.operation.name"] == "search_memory"
    assert fixed_mem[0]["attrs"]["gen_ai.memory.record.count"] >= 1
    assert fixed_mem[1]["attrs"]["gen_ai.operation.name"] == "upsert_memory"
    assert fixed_mem[1]["attrs"]["gen_ai.memory.record.count"] == 1

    # 7. Handoff compaction verified in Sentry span attributes
    buggy_ho = [s for s in buggy_spans if s["attrs"].get("sentry.op") == "gen_ai.handoff"][0]
    fixed_ho = [s for s in fixed_spans if s["attrs"].get("sentry.op") == "gen_ai.handoff"][0]
    assert fixed_ho["attrs"]["incident_radar.handoff.payload_chars"] * 10 < (
        buggy_ho["attrs"]["incident_radar.handoff.payload_chars"]
    )

    # 8. Captured Sentry exception events are linked directly to the buggy trace & error spans
    buggy_events = [
        ev
        for ev in sentry_capture.events
        if (ev.get("contexts", {}).get("trace") or {}).get("trace_id") == buggy_summary.trace_id
    ]
    fixed_events = [
        ev
        for ev in sentry_capture.events
        if (ev.get("contexts", {}).get("trace") or {}).get("trace_id") == fixed_summary.trace_id
    ]
    assert len(fixed_events) == 0
    assert len(buggy_events) == 5  # 4 MetricQueryError + 1 IncidentReportSchemaError
    # Stack frames carry no local variables, which could hold the LLM API key
    assert '"vars"' not in json.dumps(buggy_events, default=str)
    exc_types = [
        ev["exception"]["values"][0]["type"]
        for ev in buggy_events
        if ev.get("exception", {}).get("values")
    ]
    assert exc_types.count("MetricQueryError") == 4
    assert exc_types.count("IncidentReportSchemaError") == 1


def test_explicit_conversation_id_groups_multiple_runs_in_sentry(
    sentry_capture: CapturedSentryStore,
) -> None:
    """Verify passing an explicit conversation_id binds multiple runs into one Sentry Conversation."""
    shared_conv = "oncall-shift-2026-12-27-room-42"
    cfg = RuntimeConfig(
        workspace=DEFAULT_WORKSPACE,
        scenario=ScenarioConfig.fixed(),
        provider="mock",
        model="gpt-4o-mini",
        api_key=None,
        sentry_dsn="https://testkey@o12345.ingest.sentry.io/67890",
        sentry_environment="pytest",
        sentry_release="incident-radar@test",
        conversation_id=shared_conv,
        fast_mode=True,
    )
    run1 = IncidentTriagePipeline(cfg).run()
    run2 = IncidentTriagePipeline(cfg).run()
    flush_sentry(timeout=5.0)

    assert run1.trace_id != run2.trace_id
    assert run1.conversation_id == shared_conv
    assert run2.conversation_id == shared_conv

    matched = [
        s for s in sentry_capture.spans if s["attrs"].get("gen_ai.conversation.id") == shared_conv
    ]
    traces = {s["trace_id"] for s in matched}
    assert traces == {run1.trace_id, run2.trace_id}

