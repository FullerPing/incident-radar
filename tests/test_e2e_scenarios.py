"""End-to-end tests comparing --scenario buggy vs --scenario fixed and CLI/HTML output."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from incident_radar.agents import IncidentTriagePipeline
from incident_radar.cli import main as cli_main
from incident_radar.config import DEFAULT_WORKSPACE, RuntimeConfig, ScenarioConfig
from incident_radar.telemetry import init_sentry


def _make_cfg(scenario_name: str, fast: bool = True) -> RuntimeConfig:
    return RuntimeConfig(
        workspace=DEFAULT_WORKSPACE,
        scenario=ScenarioConfig.from_name(scenario_name),
        provider="mock",
        model="gpt-4o-mini",
        api_key=None,
        sentry_dsn=None,
        sentry_environment="pytest",
        sentry_release="incident-radar@test",
        fast_mode=fast,
    )


def test_buggy_vs_fixed_measurable_improvements_offline() -> None:
    # Verifies offline execution (no SENTRY_DSN) never crashes and shows real before/after gains
    assert init_sentry(dsn=None) is False

    buggy = IncidentTriagePipeline(_make_cfg("buggy", fast=True)).run()
    fixed = IncidentTriagePipeline(_make_cfg("fixed", fast=True)).run()

    # Buggy reproduces all 4 failure modes
    assert buggy.status == "degraded"
    assert buggy.report is None
    assert buggy.error_message and "Truncated or malformed" in buggy.error_message
    assert buggy.tool_errors == 4
    assert buggy.memory_hits == 0
    assert buggy.memory_writes == 0
    assert buggy.usage.cache_read_input_tokens == 0

    # Fixed resolves cleanly with verified root cause commit & zero tool errors
    assert fixed.status == "resolved"
    assert fixed.report is not None
    assert fixed.report.root_cause_commit == "c91f4a2"
    assert fixed.report.affected_file == "checkout/payment_retry.py"
    assert fixed.report.rollback_safe is True
    assert fixed.report.confidence >= 0.9
    assert fixed.tool_errors == 0
    assert fixed.memory_hits >= 1
    assert fixed.memory_writes == 1
    assert fixed.usage.cache_read_input_tokens > 0

    # Measurable token, cost, and LLM-call reductions driven by real log compaction + retry elimination
    token_reduction_pct = (1.0 - (fixed.usage.total_tokens / buggy.usage.total_tokens)) * 100.0
    cost_reduction_pct = (1.0 - (fixed.estimated_cost_usd / buggy.estimated_cost_usd)) * 100.0

    assert token_reduction_pct >= 80.0, f"Expected >=80% token reduction, got {token_reduction_pct:.1f}%"
    assert cost_reduction_pct >= 80.0, f"Expected >=80% cost reduction, got {cost_reduction_pct:.1f}%"
    assert fixed.llm_calls < buggy.llm_calls


def test_ultra_scenario_hits_two_llm_calls_and_over_99pct_token_reduction() -> None:
    buggy = IncidentTriagePipeline(_make_cfg("buggy", fast=True)).run()
    fixed = IncidentTriagePipeline(_make_cfg("fixed", fast=True)).run()
    ultra = IncidentTriagePipeline(_make_cfg("ultra", fast=True)).run()

    assert ultra.status == "resolved"
    assert ultra.report is not None
    assert ultra.report.root_cause_commit == "c91f4a2"
    assert ultra.llm_calls == 2
    assert ultra.tool_calls == 5
    assert ultra.tool_errors == 0
    assert ultra.memory_hits >= 1
    assert ultra.memory_writes == 1
    assert ultra.usage.total_tokens < fixed.usage.total_tokens * 0.5
    reduction_vs_buggy = (1.0 - (ultra.usage.total_tokens / buggy.usage.total_tokens)) * 100.0
    assert reduction_vs_buggy >= 99.0, f"Expected >=99% reduction, got {reduction_vs_buggy:.2f}%"


def test_cli_run_compare_and_html_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SENTRY_DSN", raising=False)

    # 1. `run --scenario buggy --mock --fast --json`
    rc = cli_main(["run", "--scenario", "buggy", "--mock", "--fast", "--json"])
    assert rc == 0
    buggy_json = json.loads(capsys.readouterr().out)
    assert buggy_json["scenario"] == "buggy"
    assert buggy_json["status"] == "degraded"
    assert buggy_json["tool_errors"] == 4

    # 2. `run --scenario fixed --mock --fast --json`
    rc = cli_main(["run", "--scenario", "fixed", "--mock", "--fast", "--json"])
    assert rc == 0
    fixed_json = json.loads(capsys.readouterr().out)
    assert fixed_json["scenario"] == "fixed"
    assert fixed_json["status"] == "resolved"
    assert fixed_json["report"]["root_cause_commit"] == "c91f4a2"

    # 3. `compare --mock --fast --report-out <html_file>`
    html_out = tmp_path / "trace_comparison.html"
    rc = cli_main(["compare", "--mock", "--fast", "--report-out", str(html_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "INCIDENTRADAR BEFORE vs AFTER SCORECARD" in stdout
    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "IncidentRadar — Sentry Agent Tracing Before vs After" in html_text
    assert "gen_ai.invoke_agent" in html_text
    assert "gen_ai.execute_tool" in html_text
    assert "gen_ai.memory.client" in html_text

    # 4. `verify-sentry`
    rc = cli_main(["verify-sentry"])
    assert rc == 0
    verify_out = capsys.readouterr().out
    assert "sentry-sdk version" in verify_out


def test_sample_workspace_payment_retry_reproduces_real_pool_leak() -> None:
    """Prove the embedded sample incident repo actually leaks DB connections until PoolExhaustedError."""
    import sys

    repo_dir = str((DEFAULT_WORKSPACE / "repo").resolve())
    sys.path.insert(0, repo_dir)
    try:
        from checkout.db_pool import CheckoutDBPool, PoolConfig, PoolExhaustedError
        from checkout.payment_retry import GatewayTimeoutError, confirm_payment_with_retry

        pool = CheckoutDBPool(PoolConfig(max_connections=3))

        # Happy path releases cleanly
        res = confirm_payment_with_retry(
            pool=pool,
            gateway_charge=lambda _cid, _amt: {"status": "ok"},
            checkout_id="chk_ok",
            amount_cents=1000,
        )
        assert res.status == "confirmed"
        assert pool.active_count == 0

        # 3 gateway timeouts leak all 3 connections!
        def always_timeout(_cid: str, _amt: int) -> dict:
            raise GatewayTimeoutError("502 upstream timeout")

        for i in range(3):
            with pytest.raises(GatewayTimeoutError):
                confirm_payment_with_retry(
                    pool=pool,
                    gateway_charge=always_timeout,
                    checkout_id=f"chk_fail_{i}",
                    amount_cents=1000,
                    max_attempts=2,
                )
        assert pool.active_count == 3

        # 4th checkout fails immediately with PoolExhaustedError!
        with pytest.raises(PoolExhaustedError, match="connection pool exhausted"):
            confirm_payment_with_retry(
                pool=pool,
                gateway_charge=lambda _cid, _amt: {"status": "ok"},
                checkout_id="chk_exhausted",
                amount_cents=1000,
            )
    finally:
        if repo_dir in sys.path:
            sys.path.remove(repo_dir)


def test_pipeline_works_with_live_http_openai_adapter_via_mock_transport() -> None:
    """Verify real OpenAICompatibleClient plugs end-to-end into IncidentTriagePipeline."""
    import httpx
    from incident_radar.llm.http_clients import OpenAICompatibleClient

    turn = {"n": 0}

    def scripted_openai(_req: httpx.Request) -> httpx.Response:
        turn["n"] += 1
        n = turn["n"]
        if n == 1:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search_logs",
                            "arguments": '{"service":"checkout-api","level":"WARN_AND_ERROR"}',
                        },
                    }
                ],
            }
            finish = "tool_calls"
        elif n == 2:
            msg = {
                "role": "assistant",
                "content": "Root cause is commit c91f4a2 in checkout/payment_retry.py.",
            }
            finish = "stop"
        else:
            # Turn 3: PatchVerifierAgent receives deterministic prefetched blast radius -> 1-shot JSON!
            msg = {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "incident_id": "INC-4091",
                        "service": "checkout-api",
                        "severity": "SEV-1",
                        "root_cause_commit": "c91f4a2",
                        "affected_file": "checkout/payment_retry.py",
                        "summary": "Connection leak in confirm_payment_with_retry.",
                        "blast_radius": ["web-storefront", "billing-ledger"],
                        "rollback_safe": True,
                        "recommended_fix": "Release connection in try/finally.",
                        "confidence": 0.94,
                    }
                ),
            }
            finish = "stop"

        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-script-{n}",
                "model": "gpt-4o-mini-2024-07-18",
                "choices": [{"finish_reason": finish, "message": msg}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 60},
            },
        )

    client = OpenAICompatibleClient(
        provider="openai",
        api_key="sk-scripted",
        model="gpt-4o-mini",
        http_client=httpx.Client(transport=httpx.MockTransport(scripted_openai)),
    )
    cfg = RuntimeConfig(
        workspace=DEFAULT_WORKSPACE,
        scenario=ScenarioConfig.fixed(),
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-scripted",
        sentry_dsn=None,
        sentry_environment="pytest",
        sentry_release="incident-radar@test",
        fast_mode=True,
    )
    summary = IncidentTriagePipeline(cfg, llm_client=client).run()
    assert summary.status == "resolved"
    assert summary.report is not None
    assert summary.report.root_cause_commit == "c91f4a2"
    assert summary.llm_calls == 3
    assert summary.tool_calls == 2
    assert summary.tool_errors == 0

