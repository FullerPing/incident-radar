"""Typed data models for IncidentRadar messages, tool calls, reports, and metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any


class IncidentReportSchemaError(ValueError):
    """Raised when the PatchVerifierAgent output fails IncidentReport schema validation."""


class MetricQueryError(ValueError):
    """Raised when query_metrics_window receives an invalid or unknown metric identifier."""


class ToolCircuitBreakerError(RuntimeError):
    """Raised when a tool exceeds its consecutive error budget."""


@dataclass
class TokenUsage:
    """OpenTelemetry / Sentry GenAI token usage (cached & reasoning are subsets of totals)."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    reasoning_output_tokens: int = 0

    def __post_init__(self) -> None:
        self.input_tokens = max(0, int(self.input_tokens))
        self.output_tokens = max(0, int(self.output_tokens))
        # Sentry cost gotcha guard: cached & reasoning must never exceed their parent totals.
        self.cache_read_input_tokens = min(
            max(0, int(self.cache_read_input_tokens)),
            self.input_tokens,
        )
        self.reasoning_output_tokens = min(
            max(0, int(self.reasoning_output_tokens)),
            self.output_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            reasoning_output_tokens=self.reasoning_output_tokens + other.reasoning_output_tokens,
        )


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    provider: str
    request_model: str
    response_model: str
    response_id: str
    text: str
    reasoning: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: TokenUsage = field(default_factory=lambda: TokenUsage(0, 0))
    retry_wait_seconds: float = 0.0

    def to_sentry_output_messages(self) -> list[dict[str, Any]]:
        """Serialize assistant turn in Sentry's official `{role, parts}` format."""
        parts: list[dict[str, Any]] = []
        if self.reasoning:
            parts.append({"type": "reasoning", "content": self.reasoning})
        if self.text:
            parts.append({"type": "text", "content": self.text})
        for tc in self.tool_calls:
            parts.append(
                {
                    "type": "tool_call",
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            )
        if not parts:
            parts.append({"type": "text", "content": ""})
        return [{"role": "assistant", "parts": parts}]


@dataclass
class IncidentReport:
    """Validated structured triage output produced by PatchVerifierAgent."""

    incident_id: str
    service: str
    severity: str
    root_cause_commit: str
    affected_file: str
    summary: str
    blast_radius: list[str]
    rollback_safe: bool
    recommended_fix: str
    confidence: float
    status: str = "resolved"

    REQUIRED_KEYS = (
        "incident_id",
        "service",
        "severity",
        "root_cause_commit",
        "affected_file",
        "summary",
        "blast_radius",
        "rollback_safe",
        "recommended_fix",
        "confidence",
    )

    @classmethod
    def parse_strict(cls, raw_text: str) -> "IncidentReport":
        """Parse and validate a strict JSON IncidentReport (raises IncidentReportSchemaError)."""
        candidate = raw_text.strip()
        if candidate.startswith("```"):
            # Only strip clean fenced json if strictly enclosed
            match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", candidate, flags=re.S)
            if not match:
                raise IncidentReportSchemaError(
                    "Truncated or malformed fenced JSON block in PatchVerifierAgent output"
                )
            candidate = match.group(1).strip()

        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise IncidentReportSchemaError(
                f"Invalid JSON in IncidentReport payload: {exc.msg} (pos {exc.pos})"
            ) from exc

        if not isinstance(data, dict):
            raise IncidentReportSchemaError("IncidentReport payload must be a JSON object")

        missing = [k for k in cls.REQUIRED_KEYS if k not in data or data[k] in (None, "")]
        if missing:
            raise IncidentReportSchemaError(
                f"IncidentReport missing required fields: {', '.join(missing)}"
            )

        if not isinstance(data["blast_radius"], list) or not all(
            isinstance(item, str) for item in data["blast_radius"]
        ):
            raise IncidentReportSchemaError("blast_radius must be a list of service name strings")

        if not isinstance(data["rollback_safe"], bool):
            raise IncidentReportSchemaError("rollback_safe must be a boolean")

        try:
            confidence = float(data["confidence"])
        except (TypeError, ValueError) as exc:
            raise IncidentReportSchemaError("confidence must be numeric in [0.0, 1.0]") from exc
        if not (0.0 <= confidence <= 1.0):
            raise IncidentReportSchemaError(f"confidence out of range: {confidence}")

        return cls(
            incident_id=str(data["incident_id"]),
            service=str(data["service"]),
            severity=str(data["severity"]),
            root_cause_commit=str(data["root_cause_commit"]),
            affected_file=str(data["affected_file"]),
            summary=str(data["summary"]),
            blast_radius=list(data["blast_radius"]),
            rollback_safe=bool(data["rollback_safe"]),
            recommended_fix=str(data["recommended_fix"]),
            confidence=confidence,
            status="resolved",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "service": self.service,
            "severity": self.severity,
            "root_cause_commit": self.root_cause_commit,
            "affected_file": self.affected_file,
            "summary": self.summary,
            "blast_radius": self.blast_radius,
            "rollback_safe": self.rollback_safe,
            "recommended_fix": self.recommended_fix,
            "confidence": self.confidence,
            "status": self.status,
        }


@dataclass
class SpanRecord:
    """Local mirror of each emitted Sentry span for CLI summary & HTML waterfall export."""

    span_id: str
    parent_span_id: str | None
    trace_id: str
    op: str
    name: str
    status: str
    start_ms: float
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSummary:
    """Aggregated telemetry & triage outcome for a single scenario execution."""

    scenario: str
    provider: str
    model: str
    incident_id: str
    service: str
    conversation_id: str
    trace_id: str
    status: str  # "resolved" | "degraded"
    report: IncidentReport | None
    error_message: str | None
    duration_ms: float
    llm_calls: int
    tool_calls: int
    tool_errors: int
    memory_hits: int
    memory_writes: int
    usage: TokenUsage
    estimated_cost_usd: float
    spans: list[SpanRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "provider": self.provider,
            "model": self.model,
            "incident_id": self.incident_id,
            "service": self.service,
            "conversation_id": self.conversation_id,
            "trace_id": self.trace_id,
            "status": self.status,
            "report": self.report.to_dict() if self.report else None,
            "error_message": self.error_message,
            "duration_ms": round(self.duration_ms, 2),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "memory_hits": self.memory_hits,
            "memory_writes": self.memory_writes,
            "input_tokens": self.usage.input_tokens,
            "cache_read_input_tokens": self.usage.cache_read_input_tokens,
            "output_tokens": self.usage.output_tokens,
            "reasoning_output_tokens": self.usage.reasoning_output_tokens,
            "total_tokens": self.usage.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "span_count": len(self.spans),
        }
