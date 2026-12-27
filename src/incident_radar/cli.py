"""Command-line entrypoint for IncidentRadar (`run`, `compare`, `verify-sentry`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import sentry_sdk

from incident_radar.agents import IncidentTriagePipeline
from incident_radar.config import (
    DEFAULT_WORKSPACE,
    RuntimeConfig,
    ScenarioConfig,
    load_dotenv,
    resolve_provider,
)
from incident_radar.report import (
    export_html_report,
    render_comparison_table,
    render_run_summary,
)
from incident_radar.telemetry import flush_sentry, init_sentry


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="incident-radar",
        description="Autonomous multi-agent incident triage instrumented with Sentry Agent Tracing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument(
            "--mock",
            action="store_true",
            help="Use deterministic zero-API-key MockLLMClient (still executes real tools & Sentry spans).",
        )
        cmd.add_argument(
            "--provider",
            choices=("auto", "mock", "openai", "openrouter", "gemini"),
            default=None,
            help="LLM provider (defaults to auto: uses configured API key or falls back to mock).",
        )
        cmd.add_argument(
            "--model",
            default=None,
            help="Override model name (e.g. gpt-4o-mini, gemini-3.5-flash-lite).",
        )
        cmd.add_argument(
            "--workspace",
            type=Path,
            default=DEFAULT_WORKSPACE,
            help="Path to incident workspace directory (default: bundled sample_workspace).",
        )
        cmd.add_argument(
            "--fast",
            action="store_true",
            help="Skip realistic demo latency pacing in --mock mode.",
        )
        cmd.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Print structured JSON output instead of human-readable tables.",
        )

    run_cmd = sub.add_parser("run", help="Run a single incident triage scenario (buggy, fixed, or ultra).")
    run_cmd.add_argument(
        "--scenario",
        choices=("buggy", "fixed", "ultra"),
        required=True,
        help="Run buggy, fixed (v2 multi-turn), or ultra (v3 2-call hydrated floor).",
    )
    run_cmd.add_argument(
        "--conversation-id",
        default=None,
        help="Optional explicit gen_ai.conversation.id to group multi-run sessions in Sentry.",
    )
    add_common(run_cmd)

    cmp_cmd = sub.add_parser(
        "compare",
        help="Run BOTH buggy and fixed scenarios back-to-back and print a before/after scorecard.",
    )
    cmp_cmd.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to write a self-contained HTML trace waterfall comparison report.",
    )
    add_common(cmp_cmd)

    sub.add_parser(
        "verify-sentry",
        help="Check SENTRY_DSN configuration and Sentry SDK 3.x readiness.",
    )
    return parser


def _make_runtime_config(args: argparse.Namespace, scenario_name: str) -> RuntimeConfig:
    provider, default_model, api_key = resolve_provider(args.provider, args.mock)
    model = args.model or default_model
    dsn = os.getenv("SENTRY_DSN") or None
    return RuntimeConfig(
        workspace=args.workspace.resolve(),
        scenario=ScenarioConfig.from_name(scenario_name),
        provider=provider,
        model=model,
        api_key=api_key,
        sentry_dsn=dsn,
        sentry_environment=os.getenv("SENTRY_ENVIRONMENT") or "dev-challenge",
        sentry_release=os.getenv("SENTRY_RELEASE") or "incident-radar@0.1.0",
        conversation_id=getattr(args, "conversation_id", None),
        fast_mode=bool(args.fast),
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-sentry":
        dsn = os.getenv("SENTRY_DSN") or ""
        print(f"sentry-sdk version : {sentry_sdk.VERSION}")
        print(f"SENTRY_DSN set     : {'YES' if bool(dsn.strip()) else 'NO (offline mode)'}")
        print(f"SENTRY_ENVIRONMENT : {os.getenv('SENTRY_ENVIRONMENT') or 'dev-challenge'}")
        print(f"SENTRY_RELEASE     : {os.getenv('SENTRY_RELEASE') or 'incident-radar@0.1.0'}")
        if not dsn.strip():
            print("Tip: Copy .env.example -> .env and set SENTRY_DSN to stream live traces to Sentry.")
            return 0
        ok = init_sentry(dsn=dsn)
        print(f"Sentry initialized : {ok}")
        flush_sentry()
        return 0

    if args.command == "run":
        cfg = _make_runtime_config(args, args.scenario)
        sentry_enabled = init_sentry(
            dsn=cfg.sentry_dsn,
            environment=cfg.sentry_environment,
            release=cfg.sentry_release,
        )
        summary = IncidentTriagePipeline(cfg).run()
        flush_sentry()
        if args.as_json:
            print(json.dumps(summary.to_dict(), indent=2))
        else:
            print(render_run_summary(summary))
            if not sentry_enabled:
                print(
                    "Note: SENTRY_DSN is not set — ran in local telemetry mode. "
                    "Set SENTRY_DSN in .env to stream traces to Sentry."
                )
        return 0

    if args.command == "compare":
        buggy_cfg = _make_runtime_config(args, "buggy")
        fixed_cfg = _make_runtime_config(args, "fixed")
        sentry_enabled = init_sentry(
            dsn=buggy_cfg.sentry_dsn,
            environment=buggy_cfg.sentry_environment,
            release=buggy_cfg.sentry_release,
        )
        buggy_summary = IncidentTriagePipeline(buggy_cfg).run()
        fixed_summary = IncidentTriagePipeline(fixed_cfg).run()
        flush_sentry()

        report_path: Path | None = None
        if args.report_out:
            report_path = export_html_report(buggy_summary, fixed_summary, args.report_out)

        if args.as_json:
            print(
                json.dumps(
                    {
                        "buggy": buggy_summary.to_dict(),
                        "fixed": fixed_summary.to_dict(),
                        "html_report": str(report_path) if report_path else None,
                    },
                    indent=2,
                )
            )
        else:
            print(render_run_summary(buggy_summary))
            print(render_run_summary(fixed_summary))
            print(render_comparison_table(buggy_summary, fixed_summary))
            if report_path:
                print(f"HTML waterfall report written to: {report_path}")
            if not sentry_enabled:
                print(
                    "Note: SENTRY_DSN is not set — ran in local telemetry mode. "
                    "Set SENTRY_DSN in .env to stream traces to Sentry."
                )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
