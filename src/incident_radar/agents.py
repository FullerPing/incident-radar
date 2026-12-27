"""Two-agent production incident triage pipeline instrumented with Sentry Agent Tracing.

Span hierarchy emitted for every run:
  triage INC-4091 (buggy|fixed)              [incident_radar.triage]
    ├── invoke_agent LogForensicsAgent       [gen_ai.invoke_agent]
    │     ├── search_memory                  [gen_ai.memory.client]
    │     ├── chat gpt-4o-mini               [gen_ai.chat]
    │     ├── execute_tool search_logs       [gen_ai.execute_tool]
    │     ├── chat gpt-4o-mini               [gen_ai.chat]
    │     ├── execute_tool query_metrics_window [gen_ai.execute_tool] (status=error in buggy!)
    │     └── ...
    ├── handoff LogForensicsAgent -> PatchVerifierAgent [gen_ai.handoff]
    └── invoke_agent PatchVerifierAgent      [gen_ai.invoke_agent]
          ├── chat gpt-4o-mini               [gen_ai.chat]
          ├── execute_tool get_service_blast_radius [gen_ai.execute_tool]
          ├── chat gpt-4o-mini               [gen_ai.chat]
          └── upsert_memory                  [gen_ai.memory.client] (fixed only)
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from incident_radar.config import RuntimeConfig
from incident_radar.llm import GeminiClient, LLMClient, MockLLMClient, OpenAICompatibleClient
from incident_radar.memory import RunbookMemoryStore, RunbookRecord
from incident_radar.models import (
    IncidentReport,
    IncidentReportSchemaError,
    RunSummary,
    TokenUsage,
)
from incident_radar.telemetry import (
    LocalTraceRecorder,
    chat_span,
    conversation_scope,
    estimate_cost_usd,
    finalize_agent_span,
    handoff_span,
    invoke_agent_span,
    pipeline_span,
    record_chat_response,
)
from incident_radar.tools import WorkspaceToolkit


FORENSICS_SYSTEM_INSTRUCTIONS = (
    "You are LogForensicsAgent, an SRE investigator. Batch independent reads (logs, metrics, commits) "
    "in parallel, inspect only the suspect code block, and output a concise root-cause dossier."
)

VERIFIER_SYSTEM_INSTRUCTIONS_BUGGY = (
    "You are PatchVerifierAgent. Review the forensics transcript and blast radius, then "
    "write a markdown explanation and JSON summary of the incident."
)

VERIFIER_SYSTEM_INSTRUCTIONS_FIXED = (
    "You are PatchVerifierAgent. Verify blast radius & rollback safety, then return ONLY valid JSON "
    "with keys: incident_id, service, severity, root_cause_commit, affected_file, summary, "
    "blast_radius (list[str]), rollback_safe (bool), recommended_fix, confidence (0..1)."
)


def build_llm_client(config: RuntimeConfig) -> LLMClient:
    """Instantiate the configured LLM provider (mock, openai, openrouter, or gemini)."""
    if config.provider == "mock":
        return MockLLMClient(
            scenario=config.scenario,
            model=config.model,
            fast_mode=config.fast_mode,
        )
    if config.provider in ("openai", "openrouter"):
        assert config.api_key, f"{config.provider} requires an API key"
        return OpenAICompatibleClient(
            provider=config.provider,
            api_key=config.api_key,
            model=config.model,
        )
    if config.provider == "gemini":
        assert config.api_key, "gemini requires GEMINI_API_KEY"
        return GeminiClient(api_key=config.api_key, model=config.model)
    raise ValueError(f"Unsupported provider: {config.provider}")


class IncidentTriagePipeline:
    """Orchestrates LogForensicsAgent -> handoff -> PatchVerifierAgent with full Sentry spans."""

    def __init__(self, config: RuntimeConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self.llm_client = llm_client or build_llm_client(config)
        self.toolkit = WorkspaceToolkit(config.workspace, config.scenario)
        self.memory = RunbookMemoryStore(config.workspace)

    def run(self) -> RunSummary:
        scenario = self.config.scenario
        conv_id = self.config.conversation_id or (
            f"{self.config.incident_id.lower()}-{scenario.name}-{uuid.uuid4().hex[:6]}"
        )
        recorder = LocalTraceRecorder()
        t0 = time.perf_counter()

        total_usage = TokenUsage(0, 0)
        llm_calls = 0
        memory_hits = 0
        memory_writes = 0
        report: IncidentReport | None = None
        error_message: str | None = None
        final_status = "resolved"

        raw_alert = (
            f"ALERT {self.config.incident_id} [{self.config.service}] at 2026-12-26T14:20:14Z: "
            f"PoolExhaustedError: connection pool exhausted after 2500ms "
            f"(active=20/20, idle=0, checkout_id=chk_885200, request_id=req-err-0000-9f3a00d4). "
            f"HTTP 503 spike on POST /v2/checkout/confirm. Triage root cause and verify rollback safety."
        )

        try:
            with conversation_scope(
                conversation_id=conv_id,
                user_id=self.config.user_id,
                username=self.config.username,
                scenario=scenario.name,
                incident_id=self.config.incident_id,
                service=self.config.service,
            ):
                with pipeline_span(
                    recorder,
                    incident_id=self.config.incident_id,
                    service=self.config.service,
                    scenario=scenario.name,
                ) as root_span:
                    # ------------------------------------------------------------------
                    # STAGE 1: LogForensicsAgent
                    # ------------------------------------------------------------------
                    forensics_tools = (
                        []
                        if scenario.prefetch_forensics_tools
                        else self.toolkit.tool_definitions(agent_role="forensics")
                    )
                    forensics_input = [
                        {"role": "user", "parts": [{"type": "text", "content": raw_alert}]}
                    ]

                    forensics_usage = TokenUsage(0, 0)
                    forensics_messages: list[dict[str, Any]] = list(forensics_input)
                    forensics_dossier = ""
                    matched_runbooks: list[RunbookRecord] = []

                    with invoke_agent_span(
                        recorder,
                        agent_name="LogForensicsAgent",
                        model=self.llm_client.request_model,
                        provider=self.llm_client.provider_name,
                        system_instructions=FORENSICS_SYSTEM_INSTRUCTIONS,
                        tool_definitions=forensics_tools,
                        input_messages=forensics_input,
                    ) as (agent1_span, agent1_attrs):
                        # Runbook memory lookup (emits `gen_ai.memory.client` / `search_memory`)
                        matched_runbooks = self.memory.search(
                            raw_alert,
                            service=self.config.service,
                            normalize=scenario.normalize_memory_query,
                            agent_name="LogForensicsAgent",
                            recorder=recorder,
                        )
                        memory_hits = len(matched_runbooks)
                        if matched_runbooks:
                            rb_summary = "\n".join(
                                f"- [{rb.id}] ({rb.score:.2f}) {rb.title}"
                                if scenario.compact_logs
                                else f"- [{rb.id}] (score={rb.score:.2f}) {rb.title}: {rb.content}"
                                for rb in matched_runbooks
                            )
                            forensics_messages.append(
                                {
                                    "role": "user",
                                    "parts": [
                                        {
                                            "type": "text",
                                            "content": f"Runbook hits:\n{rb_summary}",
                                        }
                                    ],
                                }
                            )

                        if scenario.prefetch_forensics_tools:
                            # v3 ultra mode: deterministically hydrate all 4 real workspace tools (0 LLM discovery turns)
                            log_res = self.toolkit.execute(
                                agent_name="LogForensicsAgent",
                                tool_name="search_logs",
                                arguments={"service": self.config.service, "level": "WARN_AND_ERROR"},
                                recorder=recorder,
                            )
                            metric_res = self.toolkit.execute(
                                agent_name="LogForensicsAgent",
                                tool_name="query_metrics_window",
                                arguments={
                                    "service": self.config.service,
                                    "metric_name": "db_pool_exhaustion_rate",
                                    "window_minutes": 30,
                                },
                                recorder=recorder,
                            )
                            commits_res = self.toolkit.execute(
                                agent_name="LogForensicsAgent",
                                tool_name="list_recent_commits",
                                arguments={"service": self.config.service, "limit": 1},
                                recorder=recorder,
                            )
                            top_file = (
                                (commits_res.get("commits") or [{}])[0].get("files_changed")
                                or ["checkout/payment_retry.py"]
                            )[0]
                            code_res = self.toolkit.execute(
                                agent_name="LogForensicsAgent",
                                tool_name="read_source_snippet",
                                arguments={"file_path": top_file, "start_line": 39, "end_line": 66},
                                recorder=recorder,
                            )
                            hydrated_parts = [
                                {
                                    "type": "tool_call_response",
                                    "id": "prefetch_logs_001",
                                    "name": "search_logs",
                                    "content": json.dumps(log_res, ensure_ascii=False, separators=(",", ":")),
                                },
                                {
                                    "type": "tool_call_response",
                                    "id": "prefetch_metric_002",
                                    "name": "query_metrics_window",
                                    "content": json.dumps(metric_res, ensure_ascii=False, separators=(",", ":")),
                                },
                                {
                                    "type": "tool_call_response",
                                    "id": "prefetch_commits_003",
                                    "name": "list_recent_commits",
                                    "content": json.dumps(commits_res, ensure_ascii=False, separators=(",", ":")),
                                },
                                {
                                    "type": "tool_call_response",
                                    "id": "prefetch_code_004",
                                    "name": "read_source_snippet",
                                    "content": json.dumps(code_res, ensure_ascii=False, separators=(",", ":")),
                                },
                            ]
                            forensics_messages.append({"role": "tool", "parts": hydrated_parts})

                        # Agent tool loop: end `gen_ai.chat` span BEFORE running `gen_ai.execute_tool`
                        for _turn in range(scenario.max_forensics_turns):
                            with chat_span(
                                recorder,
                                agent_name="LogForensicsAgent",
                                provider=self.llm_client.provider_name,
                                request_model=self.llm_client.request_model,
                                temperature=getattr(self.llm_client, "request_temperature", 0.0),
                                system_instructions=FORENSICS_SYSTEM_INSTRUCTIONS,
                                tool_definitions=forensics_tools,
                                input_messages=forensics_messages,
                            ) as (cspan, cattrs):
                                response = self.llm_client.chat(
                                    agent_name="LogForensicsAgent",
                                    system_instructions=FORENSICS_SYSTEM_INSTRUCTIONS,
                                    messages=forensics_messages,
                                    tool_definitions=forensics_tools,
                                    json_mode=False,
                                )
                                record_chat_response(cspan, cattrs, response)

                            llm_calls += 1
                            forensics_usage = forensics_usage.add(response.usage)
                            total_usage = total_usage.add(response.usage)

                            # Append assistant turn in Sentry `{role, parts}` schema
                            forensics_messages.extend(response.to_sentry_output_messages())

                            if not response.tool_calls:
                                forensics_dossier = response.text
                                break

                            # Execute requested tools as sibling `gen_ai.execute_tool` spans
                            tool_response_parts: list[dict[str, Any]] = []
                            for tc in response.tool_calls:
                                try:
                                    tool_result = self.toolkit.execute(
                                        agent_name="LogForensicsAgent",
                                        tool_name=tc.name,
                                        arguments=tc.arguments,
                                        recorder=recorder,
                                    )
                                    content_str = json.dumps(
                                        tool_result, ensure_ascii=False, separators=(",", ":")
                                    )
                                except Exception as exc:
                                    # Tool span already marked error + captured exception in Sentry.
                                    # Feed structured error message back to the LLM loop.
                                    content_str = json.dumps(
                                        {
                                            "error": type(exc).__name__,
                                            "message": str(exc),
                                        },
                                        separators=(",", ":"),
                                    )
                                tool_response_parts.append(
                                    {
                                        "type": "tool_call_response",
                                        "id": tc.id,
                                        "name": tc.name,
                                        "content": content_str,
                                    }
                                )

                            forensics_messages.append(
                                {"role": "tool", "parts": tool_response_parts}
                            )

                        if not forensics_dossier:
                            forensics_dossier = "LogForensicsAgent reached max_forensics_turns without final summary."

                        finalize_agent_span(
                            agent1_span,
                            agent1_attrs,
                            output_text=forensics_dossier,
                            usage=forensics_usage,
                        )

                    # ------------------------------------------------------------------
                    # HANDOFF: LogForensicsAgent -> PatchVerifierAgent
                    # ------------------------------------------------------------------
                    if scenario.compact_handoff_context:
                        runbook_hint = (
                            "; ".join(f"{r.id}: {r.title}" for r in matched_runbooks)
                            if matched_runbooks
                            else "none"
                        )
                        handoff_payload = (
                            f"Compact Forensics Handoff for {self.config.incident_id}:\n"
                            f"{forensics_dossier}\n"
                            f"Matched Runbooks: {runbook_hint}"
                        )
                    else:
                        # Buggy path: dumps the entire bloated raw forensics transcript into Agent 2!
                        raw_transcript = json.dumps(forensics_messages, ensure_ascii=False)
                        handoff_payload = (
                            f"Full Forensics Transcript for {self.config.incident_id}:\n"
                            f"{forensics_dossier}\n\n"
                            f"RAW_HISTORY_BLOB:\n{raw_transcript}"
                        )

                    with handoff_span(
                        recorder,
                        from_agent="LogForensicsAgent",
                        to_agent="PatchVerifierAgent",
                        payload_chars=len(handoff_payload),
                        compact=scenario.compact_handoff_context,
                    ):
                        pass

                    # ------------------------------------------------------------------
                    # STAGE 2: PatchVerifierAgent
                    # ------------------------------------------------------------------
                    verifier_system = (
                        VERIFIER_SYSTEM_INSTRUCTIONS_FIXED
                        if scenario.strict_json_mode
                        else VERIFIER_SYSTEM_INSTRUCTIONS_BUGGY
                    )
                    verifier_tools = self.toolkit.tool_definitions(agent_role="verifier")
                    verifier_input = [
                        {"role": "user", "parts": [{"type": "text", "content": handoff_payload}]}
                    ]
                    verifier_messages: list[dict[str, Any]] = list(verifier_input)
                    verifier_usage = TokenUsage(0, 0)
                    verifier_raw_output = ""

                    with invoke_agent_span(
                        recorder,
                        agent_name="PatchVerifierAgent",
                        model=self.llm_client.request_model,
                        provider=self.llm_client.provider_name,
                        system_instructions=verifier_system,
                        tool_definitions=[] if scenario.prefetch_blast_radius else verifier_tools,
                        input_messages=verifier_input,
                    ) as (agent2_span, agent2_attrs):
                        if scenario.prefetch_blast_radius:
                            # Deterministic graph lookup avoids a redundant LLM turn just to ask for service_map
                            blast_res = self.toolkit.execute(
                                agent_name="PatchVerifierAgent",
                                tool_name="get_service_blast_radius",
                                arguments={"service": self.config.service},
                                recorder=recorder,
                            )
                            verifier_messages.append(
                                {
                                    "role": "tool",
                                    "parts": [
                                        {
                                            "type": "tool_call_response",
                                            "id": "prefetch_blast_001",
                                            "name": "get_service_blast_radius",
                                            "content": json.dumps(
                                                blast_res, ensure_ascii=False, separators=(",", ":")
                                            ),
                                        }
                                    ],
                                }
                            )

                        for _turn in range(4):
                            # Request strict JSON mode once blast radius tool has been called
                            has_blast = any(
                                p.get("name") == "get_service_blast_radius"
                                for m in verifier_messages
                                if m.get("role") == "tool"
                                for p in m.get("parts", [])
                            )
                            active_tools = [] if (has_blast and scenario.strict_json_mode) else verifier_tools
                            use_json = scenario.strict_json_mode and has_blast

                            with chat_span(
                                recorder,
                                agent_name="PatchVerifierAgent",
                                provider=self.llm_client.provider_name,
                                request_model=self.llm_client.request_model,
                                temperature=getattr(self.llm_client, "request_temperature", 0.0),
                                system_instructions=verifier_system,
                                tool_definitions=active_tools,
                                input_messages=verifier_messages,
                            ) as (cspan, cattrs):
                                response = self.llm_client.chat(
                                    agent_name="PatchVerifierAgent",
                                    system_instructions=verifier_system,
                                    messages=verifier_messages,
                                    tool_definitions=active_tools,
                                    json_mode=use_json,
                                )
                                record_chat_response(cspan, cattrs, response)

                            llm_calls += 1
                            verifier_usage = verifier_usage.add(response.usage)
                            total_usage = total_usage.add(response.usage)
                            verifier_messages.extend(response.to_sentry_output_messages())

                            if not response.tool_calls:
                                verifier_raw_output = response.text
                                break

                            tool_parts: list[dict[str, Any]] = []
                            for tc in response.tool_calls:
                                try:
                                    res = self.toolkit.execute(
                                        agent_name="PatchVerifierAgent",
                                        tool_name=tc.name,
                                        arguments=tc.arguments,
                                        recorder=recorder,
                                    )
                                    content_str = json.dumps(res, ensure_ascii=False, separators=(",", ":"))
                                except Exception as exc:
                                    content_str = json.dumps(
                                        {"error": type(exc).__name__, "message": str(exc)},
                                        separators=(",", ":"),
                                    )
                                tool_parts.append(
                                    {
                                        "type": "tool_call_response",
                                        "id": tc.id,
                                        "name": tc.name,
                                        "content": content_str,
                                    }
                                )
                            verifier_messages.append({"role": "tool", "parts": tool_parts})

                        try:
                            report = IncidentReport.parse_strict(verifier_raw_output)
                            # Persist verified postmortem back into runbook memory (`upsert_memory`)
                            self.memory.upsert(
                                RunbookRecord(
                                    id=f"rb-{self.config.incident_id.lower()}",
                                    service=report.service,
                                    fingerprint=f"{report.service} {report.affected_file} {report.root_cause_commit}",
                                    title=f"{report.incident_id}: {report.affected_file} ({report.root_cause_commit})",
                                    content=report.recommended_fix,
                                    score=report.confidence,
                                ),
                                agent_name="PatchVerifierAgent",
                                recorder=recorder,
                            )
                            memory_writes = 1
                            finalize_agent_span(
                                agent2_span,
                                agent2_attrs,
                                output_text=verifier_raw_output,
                                usage=verifier_usage,
                            )
                        except IncidentReportSchemaError as exc:
                            final_status = "degraded"
                            error_message = str(exc)
                            finalize_agent_span(
                                agent2_span,
                                agent2_attrs,
                                output_text=verifier_raw_output,
                                usage=verifier_usage,
                                error=exc,
                            )
                            root_span.status = "error"
                            root_span.set_attribute("error.type", type(exc).__name__)
                            root_span.set_attribute("sentry.status.message", repr(exc))
        finally:
            self.memory.close()

        duration_ms = (time.perf_counter() - t0) * 1000.0
        est_cost = estimate_cost_usd(self.llm_client.request_model, total_usage)

        return RunSummary(
            scenario=scenario.name,
            provider=self.config.provider,
            model=self.llm_client.request_model,
            incident_id=self.config.incident_id,
            service=self.config.service,
            conversation_id=conv_id,
            trace_id=recorder.trace_id or "local-trace",
            status=final_status,
            report=report,
            error_message=error_message,
            duration_ms=duration_ms,
            llm_calls=llm_calls,
            tool_calls=self.toolkit.total_tool_calls,
            tool_errors=self.toolkit.total_tool_errors,
            memory_hits=memory_hits,
            memory_writes=memory_writes,
            usage=total_usage,
            estimated_cost_usd=est_cost,
            spans=recorder.spans,
        )
