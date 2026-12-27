"""Scripted stand-in for a model, for tests and offline demos.

The replies, the tool calls (mistakes included), the delays and the cache hits are all
scripted, and the token counts are estimated from the message length. Never present them
as measurements of a real model.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from incident_radar.config import ScenarioConfig
from incident_radar.llm.base import estimate_messages_tokens, estimate_tokens
from incident_radar.models import LLMResponse, TokenUsage, ToolCallRequest


class MockLLMClient:
    """Deterministic local LLM simulator with realistic tool-calling and cost/latency behavior."""

    # Never label scripted output as a real provider or model: these names reach Sentry
    provider_name = "mock"

    def __init__(
        self,
        scenario: ScenarioConfig,
        model: str = "gpt-4o-mini",
        fast_mode: bool = False,
    ) -> None:
        self.scenario = scenario
        self.request_model = f"mock/{model}"
        self.response_model = f"mock/{model}"
        self.fast_mode = fast_mode
        self._call_seq = 0

    def _next_id(self, prefix: str) -> str:
        self._call_seq += 1
        return f"{prefix}_{self._call_seq:03d}"

    def _simulate_latency(self, input_tokens: int, output_tokens: int) -> None:
        if self.fast_mode:
            return
        # Realistic bounded latency proportional to prompt bloat + output generation
        # (shows clear, authentic latency spread in Sentry's trace waterfall without taking forever)
        seconds = min(0.85, 0.09 + (input_tokens / 45_000.0) + (output_tokens / 1_400.0))
        time.sleep(seconds)

    def _tool_history(self, messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
        """Extract ordered (tool_name, tool_content) pairs already observed in conversation."""
        history: list[tuple[str, str]] = []
        for msg in messages:
            if msg.get("role") != "tool":
                continue
            for part in msg.get("parts", []):
                if part.get("type") == "tool_call_response":
                    history.append((str(part.get("name", "")), str(part.get("content", ""))))
        return history

    def _extract_commit_and_file(self, tool_history: list[tuple[str, str]]) -> tuple[str, str]:
        commit_sha = "c91f4a2"
        affected_file = "checkout/payment_retry.py"
        for name, content in tool_history:
            if name == "list_recent_commits":
                try:
                    parsed = json.loads(content)
                    commits = parsed.get("commits", [])
                    if commits:
                        commit_sha = str(commits[0].get("sha", commit_sha))
                        files = commits[0].get("files_changed", [])
                        if files:
                            affected_file = str(files[0])
                except json.JSONDecodeError:
                    pass
        return commit_sha, affected_file

    def _extract_blast_radius(self, tool_history: list[tuple[str, str]]) -> list[str]:
        for name, content in tool_history:
            if name == "get_service_blast_radius":
                try:
                    parsed = json.loads(content)
                    upstream = parsed.get("upstream_callers", [])
                    downstream = parsed.get("downstream_dependencies", [])
                    return list(upstream) + list(downstream)
                except json.JSONDecodeError:
                    pass
        return ["web-storefront", "billing-ledger", "order-fulfillment"]

    def _make_response(
        self,
        *,
        system_instructions: str,
        tool_definitions: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        text: str,
        reasoning: str,
        tool_calls: list[ToolCallRequest] | None = None,
        finish_reason: str = "stop",
        turn_index: int = 0,
    ) -> LLMResponse:
        calls = tool_calls or []
        input_tokens = estimate_messages_tokens(system_instructions, tool_definitions, messages)
        reasoning_tokens = estimate_tokens(reasoning)
        visible_tokens = estimate_tokens(text) + sum(
            estimate_tokens(tc.name + json.dumps(tc.arguments, separators=(",", ":")))
            for tc in calls
        )
        output_tokens = reasoning_tokens + max(12, visible_tokens)

        # Prompt-prefix caching works cleanly on turn 2+ ONLY when tool payloads aren't thrashing context
        cache_read = 0
        if self.scenario.simulate_prompt_cache and turn_index >= 1:
            # Stable system prompt + tool definitions + earlier compacted messages get ~65% cache hits
            cache_read = int(input_tokens * 0.65)

        self._simulate_latency(input_tokens, output_tokens)

        return LLMResponse(
            provider=self.provider_name,
            request_model=self.request_model,
            response_model=self.response_model,
            response_id=self._next_id("chatcmpl-mock"),
            text=text,
            reasoning=reasoning,
            tool_calls=calls,
            finish_reason=finish_reason,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_input_tokens=cache_read,
                reasoning_output_tokens=reasoning_tokens,
            ),
        )

    def chat(
        self,
        *,
        agent_name: str,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> LLMResponse:
        history = self._tool_history(messages)
        tool_names_seen = [name for name, _ in history]
        turn_index = sum(1 for m in messages if m.get("role") == "assistant")

        if agent_name == "LogForensicsAgent":
            return self._forensics_turn(
                system_instructions, tool_definitions, messages, history, tool_names_seen, turn_index
            )
        return self._verifier_turn(
            system_instructions, tool_definitions, messages, history, tool_names_seen, turn_index, json_mode
        )

    def _forensics_turn(
        self,
        system_instructions: str,
        tool_definitions: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        history: list[tuple[str, str]],
        tool_names_seen: list[str],
        turn_index: int,
    ) -> LLMResponse:
        # Step 1: In v2 fixed mode, batch all 3 independent reads in ONE parallel turn!
        if "search_logs" not in tool_names_seen:
            if self.scenario.batch_initial_tools:
                return self._make_response(
                    system_instructions=system_instructions,
                    tool_definitions=tool_definitions,
                    messages=messages,
                    text="",
                    reasoning=(
                        "Alert flags PoolExhaustedError on checkout-api; runbook rb-pool-leak-01 matched. "
                        "Fan out compacted logs, canonical db_pool_exhaustion_rate metric, and recent commits in parallel."
                    ),
                    tool_calls=[
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="search_logs",
                            arguments={"service": "checkout-api", "level": "WARN_AND_ERROR"},
                        ),
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="query_metrics_window",
                            arguments={
                                "service": "checkout-api",
                                "metric_name": "db_pool_exhaustion_rate",
                                "window_minutes": 30,
                            },
                        ),
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="list_recent_commits",
                            arguments={"service": "checkout-api", "limit": 2},
                        ),
                    ],
                    finish_reason="tool_calls",
                    turn_index=turn_index,
                )

            level = "WARN_AND_ERROR" if self.scenario.compact_logs else "ALL"
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text="",
                reasoning=(
                    "Start incident investigation by inspecting checkout-api production logs "
                    "for error clusters and deployment markers."
                ),
                tool_calls=[
                    ToolCallRequest(
                        id=self._next_id("call"),
                        name="search_logs",
                        arguments={"service": "checkout-api", "level": level},
                    )
                ],
                finish_reason="tool_calls",
                turn_index=turn_index,
            )

        # Step 2: Metrics correlation
        metric_attempts = [content for name, content in history if name == "query_metrics_window"]
        metric_succeeded = any('"anomaly_started_at"' in c for c in metric_attempts)

        if not self.scenario.normalize_metric_aliases:
            # Buggy path: ambiguous dotted Prometheus example in tool schema causes 4 sequential retries
            buggy_guesses = [
                "db.pool.exhaustion",
                "db.pool.exhaustion.rate",
                "checkout.db.pool.exhaustion",
                "pool_exhaustion",
            ]
            if not metric_succeeded and len(metric_attempts) < len(buggy_guesses):
                guess = buggy_guesses[len(metric_attempts)]
                return self._make_response(
                    system_instructions=system_instructions,
                    tool_definitions=tool_definitions,
                    messages=messages,
                    text="",
                    reasoning=(
                        f"Logs show repeated PoolExhaustedError spikes. Attempting metrics query "
                        f"with identifier {guess!r} (attempt {len(metric_attempts) + 1})."
                    ),
                    tool_calls=[
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="query_metrics_window",
                            arguments={
                                "service": "checkout-api",
                                "metric_name": guess,
                                "window_minutes": 30,
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                    turn_index=turn_index,
                )
        else:
            # Fixed path: strict enum schema + parallel tool calls succeed on the very first try!
            if not metric_succeeded and "list_recent_commits" not in tool_names_seen:
                return self._make_response(
                    system_instructions=system_instructions,
                    tool_definitions=tool_definitions,
                    messages=messages,
                    text="",
                    reasoning=(
                        "Compacted log digest isolates 56x PoolExhaustedError immediately following "
                        "22x GatewayTimeoutError after release rel-2026.12.26.4. Query canonical "
                        "db_pool_exhaustion_rate metric and recent commits in parallel."
                    ),
                    tool_calls=[
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="query_metrics_window",
                            arguments={
                                "service": "checkout-api",
                                "metric_name": "db_pool_exhaustion_rate",
                                "window_minutes": 30,
                            },
                        ),
                        ToolCallRequest(
                            id=self._next_id("call"),
                            name="list_recent_commits",
                            arguments={"service": "checkout-api", "limit": 5},
                        ),
                    ],
                    finish_reason="tool_calls",
                    turn_index=turn_index,
                )

        # Step 3: Recent commits (buggy path reaches here sequentially after metric retries)
        if "list_recent_commits" not in tool_names_seen:
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text="",
                reasoning=(
                    "Metric queries failed repeatedly. Falling back to recent deployment commits "
                    "to correlate the PoolExhaustedError onset."
                ),
                tool_calls=[
                    ToolCallRequest(
                        id=self._next_id("call"),
                        name="list_recent_commits",
                        arguments={"service": "checkout-api", "limit": 5},
                    )
                ],
                finish_reason="tool_calls",
                turn_index=turn_index,
            )

        # Step 4: Inspect suspect source file (surgical executable block in fixed mode)
        commit_sha, affected_file = self._extract_commit_and_file(history)
        if "read_source_snippet" not in tool_names_seen:
            start_ln, end_ln = (39, 66) if self.scenario.compact_logs else (20, 70)
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text="",
                reasoning=(
                    f"Commit {commit_sha} deployed 6m before pool exhaustion touched "
                    f"{affected_file}. Reading lines {start_ln}-{end_ln} to verify pool release."
                ),
                tool_calls=[
                    ToolCallRequest(
                        id=self._next_id("call"),
                        name="read_source_snippet",
                        arguments={
                            "file_path": affected_file,
                            "start_line": start_ln,
                            "end_line": end_ln,
                        },
                    )
                ],
                finish_reason="tool_calls",
                turn_index=turn_index,
            )

        # Step 5: Final forensics dossier
        has_leak_evidence = any(
            "pool.acquire()" in content and "pool.release" in content
            for name, content in history
            if name == "read_source_snippet"
        )
        leak_note = (
            "Verified connection leak in confirm_payment_with_retry(): pool.acquire() is held "
            "across gateway_charge() retries without try/finally release, leaking connections on "
            "declined early-return and GatewayTimeoutError exhaustion."
            if has_leak_evidence
            else "Suspect DB pool regression in recent checkout-api deployment."
        )

        if self.scenario.prefetch_forensics_tools:
            # Ultra v3 mode: tight machine-readable forensics JSON dossier in 1 LLM call
            dossier = json.dumps(
                {
                    "incident_id": "INC-4091",
                    "commit": commit_sha,
                    "file": affected_file,
                    "cause": "pool.acquire() held across gateway_charge() retries without try/finally release",
                    "metric_peak_pct": 64.5,
                },
                separators=(",", ":"),
            )
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text=dossier,
                reasoning="Hydrated logs/metrics/commit/code confirm pool leak in c91f4a2.",
                finish_reason="stop",
                turn_index=turn_index,
            )

        dossier = (
            f"Forensics Dossier for INC-4091 (checkout-api):\n"
            f"- Suspect commit: {commit_sha} (PR #1842, rel-2026.12.26.4, deployed 14:12:04Z)\n"
            f"- Affected file: {affected_file}\n"
            f"- Evidence: 56x PoolExhaustedError (active=20/20, idle=0) preceded by 22x GatewayTimeoutError.\n"
            f"- Root cause: {leak_note}\n"
            f"- Metric correlation: "
            + (
                "db_pool_exhaustion_rate spiked from 0.0% baseline to 64.5% peak at 14:18Z."
                if metric_succeeded
                else "UNAVAILABLE (4 consecutive MetricQueryError failures)."
            )
        )
        return self._make_response(
            system_instructions=system_instructions,
            tool_definitions=tool_definitions,
            messages=messages,
            text=dossier,
            reasoning="Enough evidence collected from logs, commits, and source inspection to hand off.",
            finish_reason="stop",
            turn_index=turn_index,
        )

    def _verifier_turn(
        self,
        system_instructions: str,
        tool_definitions: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        history: list[tuple[str, str]],
        tool_names_seen: list[str],
        turn_index: int,
        json_mode: bool,
    ) -> LLMResponse:
        if "get_service_blast_radius" not in tool_names_seen:
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text="",
                reasoning="Verify upstream/downstream blast radius and rollback safety before finalizing report.",
                tool_calls=[
                    ToolCallRequest(
                        id=self._next_id("call"),
                        name="get_service_blast_radius",
                        arguments={"service": "checkout-api"},
                    )
                ],
                finish_reason="tool_calls",
                turn_index=turn_index,
            )

        if not self.scenario.strict_json_mode and not json_mode:
            # Buggy path: bloated uncompacted handoff + missing JSON mode yields truncated markdown prose
            broken_output = (
                "```json\n"
                "{\n"
                '  "incident_id": "INC-4091",\n'
                '  "service": "checkout-api",\n'
                '  "severity": "SEV-1",\n'
                '  "summary": "Checkout DB connection pool exhausted after gateway 502 retries...'
            )
            return self._make_response(
                system_instructions=system_instructions,
                tool_definitions=tool_definitions,
                messages=messages,
                text=broken_output,
                reasoning=(
                    "Context window heavily saturated by raw log transcript and retry errors; "
                    "emitting prose-wrapped JSON report without schema enforcement."
                ),
                finish_reason="length",
                turn_index=turn_index,
            )

        # Fixed path: crisp, schema-validated JSON IncidentReport grounded in real workspace evidence
        blast = self._extract_blast_radius(history)
        user_blob = json.dumps(messages)
        commit_match = re.search(r"\b([0-9a-f]{7})\b", user_blob)
        commit_sha = commit_match.group(1) if commit_match else "c91f4a2"

        report = {
            "incident_id": "INC-4091",
            "service": "checkout-api",
            "severity": "SEV-1",
            "root_cause_commit": commit_sha,
            "affected_file": "checkout/payment_retry.py",
            "summary": (
                "Commit c91f4a2 (PR #1842, rel-2026.12.26.4) leaks CheckoutDBPool connections "
                "inside confirm_payment_with_retry() by acquiring a connection prior to upstream "
                "payment gateway retries without releasing it in a finally block on declined early "
                "returns or GatewayTimeoutError exhaustion, exhausting all 20 pool slots within 6 minutes."
            ),
            "blast_radius": blast,
            "rollback_safe": True,
            "recommended_fix": (
                "1) Immediate mitigation: roll back checkout-api from rel-2026.12.26.4 to "
                "rel-2026.12.26.3 (zero schema migrations in c91f4a2). "
                "2) Permanent fix: move gateway_charge() retries outside the DB connection lease "
                "and wrap pool.acquire()/pool.release() in a try/finally context manager with "
                "unit tests covering declined and GatewayTimeoutError paths."
            ),
            "confidence": 0.96,
        }
        return self._make_response(
            system_instructions=system_instructions,
            tool_definitions=tool_definitions,
            messages=messages,
            text=json.dumps(report, ensure_ascii=False, indent=2),
            reasoning=(
                "Confirmed rollback safety via service map, correlated runbook memory hit "
                "(rb-pool-leak-01), and verified root cause commit c91f4a2 in checkout/payment_retry.py."
            ),
            finish_reason="stop",
            turn_index=turn_index,
        )
