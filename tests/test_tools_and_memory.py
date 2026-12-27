"""Unit tests for workspace tools, log compaction, circuit breaker, schema parser, and SQLite memory."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from incident_radar.config import DEFAULT_WORKSPACE, ScenarioConfig
from incident_radar.memory import RunbookMemoryStore, RunbookRecord, normalize_memory_query
from incident_radar.models import (
    IncidentReport,
    IncidentReportSchemaError,
    MetricQueryError,
    ToolCircuitBreakerError,
)
from incident_radar.telemetry import LocalTraceRecorder
from incident_radar.tools import WorkspaceToolkit


def test_search_logs_compaction_dramatically_reduces_payload() -> None:
    buggy_kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.buggy())
    fixed_kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.fixed())

    raw_res = buggy_kit.search_logs("checkout-api", level="ALL")
    compact_res = fixed_kit.search_logs("checkout-api", level="WARN_AND_ERROR")

    raw_bytes = len(json.dumps(raw_res))
    compact_bytes = len(json.dumps(compact_res))

    assert raw_res["mode"] == "raw_uncompacted"
    assert raw_res["matched_count"] == 144
    assert compact_res["mode"] == "compacted_digest"
    assert compact_res["unique_signatures"] == 2
    assert compact_bytes < raw_bytes * 0.05  # >95% payload shrinkage!

    by_sig = {g["signature"]: g["count"] for g in compact_res["error_groups"]}
    assert by_sig["PoolExhaustedError"] == 56
    assert by_sig["GatewayTimeoutError"] == 22


def test_query_metrics_window_buggy_rejects_alias_and_fixed_normalizes() -> None:
    buggy_kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.buggy())
    fixed_kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.fixed())

    with pytest.raises(MetricQueryError, match="not found"):
        buggy_kit.query_metrics_window("checkout-api", "db.pool.exhaustion")

    fixed_res = fixed_kit.query_metrics_window("checkout-api", "db.pool.exhaustion")
    assert fixed_res["metric_name"] == "db_pool_exhaustion_rate"
    assert fixed_res["baseline"] == 0.0
    assert fixed_res["peak"] == 64.5
    assert fixed_res["anomaly_started_at"] == "2026-12-26T14:18:00Z"


def test_tool_circuit_breaker_opens_after_consecutive_errors() -> None:
    fixed_kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.fixed())
    recorder = LocalTraceRecorder()

    for _ in range(2):
        with pytest.raises(MetricQueryError):
            fixed_kit.execute(
                agent_name="LogForensicsAgent",
                tool_name="query_metrics_window",
                arguments={"service": "checkout-api", "metric_name": "totally_nonexistent"},
                recorder=recorder,
            )

    with pytest.raises(ToolCircuitBreakerError, match="Circuit breaker open"):
        fixed_kit.execute(
            agent_name="LogForensicsAgent",
            tool_name="query_metrics_window",
            arguments={"service": "checkout-api", "metric_name": "totally_nonexistent"},
            recorder=recorder,
        )


def test_read_source_snippet_blocks_path_traversal() -> None:
    kit = WorkspaceToolkit(DEFAULT_WORKSPACE, ScenarioConfig.fixed())
    ok = kit.read_source_snippet("checkout/payment_retry.py", start_line=30, end_line=45)
    assert "pool.acquire()" in ok["snippet"]

    with pytest.raises(ValueError, match="escapes workspace boundary"):
        kit.read_source_snippet("../../pyproject.toml")


def test_runbook_memory_raw_misses_and_normalized_hits_and_upserts(tmp_path: Path) -> None:
    db_file = tmp_path / "runbooks.sqlite3"
    store = RunbookMemoryStore(DEFAULT_WORKSPACE, db_path=db_file)
    recorder = LocalTraceRecorder()

    noisy_alert = (
        "ALERT INC-4091 [checkout-api] at 2026-12-26T14:20:14Z: "
        "PoolExhaustedError: connection pool exhausted after 2500ms "
        "(active=20/20, idle=0, checkout_id=chk_885200, request_id=req-err-0000-9f3a00d4)"
    )

    normalized = normalize_memory_query(noisy_alert)
    assert "chk_885200" not in normalized
    assert "req-err-0000" not in normalized
    assert "poolexhaustederror" in normalized

    buggy_hits = store.search(
        noisy_alert,
        service="checkout-api",
        normalize=False,
        agent_name="LogForensicsAgent",
        recorder=recorder,
    )
    assert len(buggy_hits) == 0

    fixed_hits = store.search(
        noisy_alert,
        service="checkout-api",
        normalize=True,
        agent_name="LogForensicsAgent",
        recorder=recorder,
    )
    assert len(fixed_hits) >= 1
    assert fixed_hits[0].id == "rb-pool-leak-01"

    store.upsert(
        RunbookRecord(
            id="rb-inc-4091",
            service="checkout-api",
            fingerprint="checkout-api payment_retry c91f4a2",
            title="INC-4091 payment_retry leak",
            content="Wrap pool.acquire() in try/finally",
            score=0.96,
        ),
        agent_name="PatchVerifierAgent",
        recorder=recorder,
    )
    after_upsert = store.search(
        "payment_retry c91f4a2",
        service="checkout-api",
        normalize=True,
        agent_name="PatchVerifierAgent",
        recorder=recorder,
    )
    assert any(r.id == "rb-inc-4091" for r in after_upsert)
    store.close()


def test_incident_report_strict_schema_validation() -> None:
    valid_payload = json.dumps(
        {
            "incident_id": "INC-4091",
            "service": "checkout-api",
            "severity": "SEV-1",
            "root_cause_commit": "c91f4a2",
            "affected_file": "checkout/payment_retry.py",
            "summary": "Unclosed DB connection on retry failure.",
            "blast_radius": ["web-storefront", "billing-ledger"],
            "rollback_safe": True,
            "recommended_fix": "Release connection in finally block.",
            "confidence": 0.95,
        }
    )
    parsed = IncidentReport.parse_strict(valid_payload)
    assert parsed.root_cause_commit == "c91f4a2"
    assert parsed.rollback_safe is True

    # Clean fenced json is accepted
    fenced = f"```json\n{valid_payload}\n```"
    assert IncidentReport.parse_strict(fenced).incident_id == "INC-4091"

    # Truncated fenced json raises IncidentReportSchemaError
    with pytest.raises(IncidentReportSchemaError, match="Truncated or malformed"):
        IncidentReport.parse_strict("```json\n{\"incident_id\": \"INC-4091\"")

    # Missing required fields raises IncidentReportSchemaError
    with pytest.raises(IncidentReportSchemaError, match="missing required fields"):
        IncidentReport.parse_strict(json.dumps({"incident_id": "INC-4091"}))

    # Out-of-range confidence raises IncidentReportSchemaError
    bad_conf = json.loads(valid_payload)
    bad_conf["confidence"] = 1.5
    with pytest.raises(IncidentReportSchemaError, match="out of range"):
        IncidentReport.parse_strict(json.dumps(bad_conf))
