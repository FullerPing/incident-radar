"""Real local workspace inspection tools with buggy vs fixed contract & compaction behavior."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from incident_radar.config import ScenarioConfig
from incident_radar.models import MetricQueryError, ToolCircuitBreakerError
from incident_radar.telemetry import LocalTraceRecorder, execute_tool_span


METRIC_ALIASES: dict[str, str] = {
    "db.pool.exhaustion": "db_pool_exhaustion_rate",
    "db.pool.exhaustion.rate": "db_pool_exhaustion_rate",
    "checkout.db.pool.exhaustion": "db_pool_exhaustion_rate",
    "pool_exhaustion": "db_pool_exhaustion_rate",
    "http.5xx.rate": "http_5xx_rate",
    "5xx_rate": "http_5xx_rate",
    "p99_latency": "checkout_p99_latency_ms",
    "checkout.p99.latency": "checkout_p99_latency_ms",
}

CANONICAL_METRICS = (
    "db_pool_exhaustion_rate",
    "http_5xx_rate",
    "checkout_p99_latency_ms",
)

_ID_SCRUB_RE = re.compile(r"(chk_\d+|req-[a-z0-9-]+|[0-9a-f]{16,32})", re.I)


def _safe_resolve(root: Path, relative_path: str) -> Path:
    """Resolve a path strictly inside `root`, rejecting directory traversal."""
    root_resolved = root.resolve()
    candidate = (root_resolved / relative_path).resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        raise ValueError(f"Path {relative_path!r} escapes workspace boundary")
    return candidate


class WorkspaceToolkit:
    """Executes real log, commit, source-code, metric, and service-map inspections."""

    def __init__(self, workspace: Path, scenario: ScenarioConfig) -> None:
        self.workspace = workspace.resolve()
        self.scenario = scenario
        self._consecutive_errors: dict[str, int] = Counter()
        self.total_tool_calls = 0
        self.total_tool_errors = 0

    def tool_definitions(self, *, agent_role: str) -> list[dict[str, Any]]:
        """Return OpenAI/Sentry-compatible JSON tool definitions for the given agent."""
        if self.scenario.normalize_metric_aliases:
            metric_param = {
                "type": "string",
                "enum": list(CANONICAL_METRICS),
                "description": (
                    "Canonical snake_case metric identifier. Valid values: "
                    "db_pool_exhaustion_rate, http_5xx_rate, checkout_p99_latency_ms."
                ),
            }
        else:
            # Buggy ambiguous schema doc citing dotted Prometheus notation while backend requires snake_case
            metric_param = {
                "type": "string",
                "description": (
                    "Metric name to query from the telemetry window (e.g. 'db.pool.exhaustion' "
                    "or 'http.5xx.rate')."
                ),
            }

        forensics_tools = [
            {
                "name": "search_logs",
                "description": (
                    "Search structured JSONL production logs for a service. "
                    + (
                        "Returns deduplicated error signatures, occurrence counts, and a sample stack trace."
                        if self.scenario.compact_logs
                        else "Returns raw JSON log lines matching the filter."
                    )
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "level": {
                            "type": "string",
                            "description": "Filter by INFO, WARN, ERROR, WARN_AND_ERROR, or ALL.",
                        },
                        "pattern": {"type": "string", "description": "Optional substring/regex filter."},
                    },
                    "required": ["service"],
                },
            },
            {
                "name": "query_metrics_window",
                "description": "Query time-series telemetry (baseline, peak, anomaly start) for a service metric.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "metric_name": metric_param,
                        "window_minutes": {"type": "integer", "default": 30},
                    },
                    "required": ["service", "metric_name"],
                },
            },
            {
                "name": "list_recent_commits",
                "description": "List recent production deployments and commit diffs for a service.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "limit": {"type": "integer", "default": 5},
                    },
                    "required": ["service"],
                },
            },
            {
                "name": "read_source_snippet",
                "description": "Read numbered source lines from a repository file inside the incident workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer", "default": 80},
                    },
                    "required": ["file_path"],
                },
            },
        ]

        verifier_tools = [
            {
                "name": "get_service_blast_radius",
                "description": "Fetch upstream callers, downstream dependencies, and rollback safety playbook.",
                "parameters": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                },
            },
            forensics_tools[3],  # read_source_snippet
        ]

        return forensics_tools if agent_role == "forensics" else verifier_tools

    def _tool_description(self, name: str) -> str:
        for role in ("forensics", "verifier"):
            for spec in self.tool_definitions(agent_role=role):
                if spec["name"] == name:
                    return str(spec["description"])
        return f"Execute tool {name}"

    def execute(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        recorder: LocalTraceRecorder,
    ) -> dict[str, Any]:
        """Execute a tool under an instrumented `gen_ai.execute_tool` Sentry span."""
        self.total_tool_calls += 1
        description = self._tool_description(tool_name)

        with execute_tool_span(
            recorder,
            agent_name=agent_name,
            tool_name=tool_name,
            tool_description=description,
            arguments=arguments,
        ) as (span, attrs):
            if (
                self.scenario.enable_tool_circuit_breaker
                and self._consecutive_errors[tool_name] >= self.scenario.max_consecutive_tool_errors
            ):
                self.total_tool_errors += 1
                raise ToolCircuitBreakerError(
                    f"Circuit breaker open for tool {tool_name!r} after "
                    f"{self._consecutive_errors[tool_name]} consecutive errors."
                )

            try:
                result = self._dispatch(tool_name, arguments)
            except Exception:
                self._consecutive_errors[tool_name] += 1
                self.total_tool_errors += 1
                raise

            self._consecutive_errors[tool_name] = 0
            serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            span.set_attribute("gen_ai.tool.call.result", serialized)
            attrs["incident_radar.tool.result_chars"] = len(serialized)
            return result

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "search_logs":
            return self.search_logs(
                service=str(args.get("service", "checkout-api")),
                level=str(args.get("level", "ERROR")),
                pattern=str(args.get("pattern", "")),
            )
        if tool_name == "query_metrics_window":
            return self.query_metrics_window(
                service=str(args.get("service", "checkout-api")),
                metric_name=str(args.get("metric_name", "")),
                window_minutes=int(args.get("window_minutes", 30)),
            )
        if tool_name == "list_recent_commits":
            return self.list_recent_commits(
                service=str(args.get("service", "checkout-api")),
                limit=int(args.get("limit", 5)),
            )
        if tool_name == "read_source_snippet":
            return self.read_source_snippet(
                file_path=str(args.get("file_path", "")),
                start_line=int(args.get("start_line", 1)),
                end_line=int(args.get("end_line", 80)),
            )
        if tool_name == "get_service_blast_radius":
            return self.get_service_blast_radius(
                service=str(args.get("service", "checkout-api")),
            )
        raise ValueError(f"Unknown tool {tool_name!r}")

    def search_logs(self, service: str, level: str = "ERROR", pattern: str = "") -> dict[str, Any]:
        """Inspect real JSONL logs. Compacts/deduplicates in fixed mode; dumps raw in buggy mode."""
        log_path = _safe_resolve(self.workspace / "logs", f"{service}.jsonl")
        if not log_path.is_file():
            raise FileNotFoundError(f"Log file not found for service {service!r}: {log_path.name}")

        level_upper = level.upper().strip()
        allowed_levels = {
            "ALL": {"INFO", "WARN", "ERROR"},
            "WARN_AND_ERROR": {"WARN", "ERROR"},
            "ERROR": {"ERROR"},
            "WARN": {"WARN"},
            "INFO": {"INFO"},
        }.get(level_upper, {"ERROR", "WARN"})

        compiled = re.compile(pattern, re.I) if pattern else None
        matched: list[dict[str, Any]] = []
        total_lines = 0

        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_lines += 1
            entry = json.loads(line)
            if entry.get("level", "").upper() not in allowed_levels:
                continue
            if compiled and not compiled.search(json.dumps(entry)):
                continue
            matched.append(entry)

        if not self.scenario.compact_logs:
            # Buggy path: dumps raw unfiltered/uncompacted JSON lines including repeated full tracebacks!
            capped = matched[: self.scenario.max_raw_log_lines]
            return {
                "service": service,
                "mode": "raw_uncompacted",
                "total_lines_scanned": total_lines,
                "matched_count": len(capped),
                "entries": capped,
            }

        # Fixed path: group identical signatures, strip ephemeral IDs, preserve one representative stack trace
        groups: dict[tuple[str, str], dict[str, Any]] = {}
        deploy_markers: list[str] = []

        for entry in matched:
            msg = str(entry.get("message", ""))
            lvl = str(entry.get("level", "INFO")).upper()
            if "Booted " in msg:
                deploy_markers.append(f"{entry.get('timestamp')}: {msg}")
                continue

            normalized_msg = _ID_SCRUB_RE.sub("<id>", msg)
            sig_key = (lvl, normalized_msg.split(":")[0].strip())
            bucket = groups.get(sig_key)
            if bucket is None:
                raw_tb = entry.get("stack_trace")
                compact_tb = None
                if isinstance(raw_tb, str) and raw_tb.strip():
                    tb_lines = [ln.strip() for ln in raw_tb.strip().splitlines() if ln.strip()]
                    compact_tb = " | ".join(tb_lines[-3:])[:220]
                groups[sig_key] = {
                    "level": lvl,
                    "signature": sig_key[1],
                    "msg": normalized_msg[:140],
                    "count": 1,
                    "first_seen": entry.get("timestamp"),
                    "last_seen": entry.get("timestamp"),
                    "release": entry.get("release"),
                    "sample_trace": compact_tb,
                }
            else:
                bucket["count"] += 1
                bucket["last_seen"] = entry.get("timestamp")

        # Also extract deploy marker even when level filtered to WARN_AND_ERROR
        if not deploy_markers:
            for line in log_path.read_text(encoding="utf-8").splitlines()[:5]:
                entry = json.loads(line)
                if "Booted " in entry.get("message", ""):
                    deploy_markers.append(f"{entry.get('timestamp')}: {entry.get('message')}")

        grouped_list = sorted(groups.values(), key=lambda g: g["count"], reverse=True)
        return {
            "service": service,
            "mode": "compacted_digest",
            "total_lines_scanned": total_lines,
            "matched_entries_deduped": len(matched),
            "unique_signatures": len(grouped_list),
            "deploy_markers": deploy_markers,
            "error_groups": grouped_list,
        }

    def query_metrics_window(
        self,
        service: str,
        metric_name: str,
        window_minutes: int = 30,
    ) -> dict[str, Any]:
        metrics_file = _safe_resolve(self.workspace / "metadata", "metrics.json")
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        metrics_map: dict[str, Any] = payload.get("metrics", {})

        lookup = metric_name.strip()
        if self.scenario.normalize_metric_aliases:
            lookup = METRIC_ALIASES.get(lookup.lower(), lookup)

        if lookup not in metrics_map:
            if self.scenario.normalize_metric_aliases:
                raise MetricQueryError(
                    f"Unknown metric {metric_name!r} for service {service!r}. "
                    f"Allowed canonical metrics: {', '.join(CANONICAL_METRICS)}"
                )
            # Buggy path: opaque error without hinting the canonical snake_case enum
            raise MetricQueryError(
                f"Metric {metric_name!r} not found in telemetry store for service {service!r}"
            )

        metric = metrics_map[lookup]
        result: dict[str, Any] = {
            "service": service,
            "metric_name": lookup,
            "window_minutes": window_minutes,
            "unit": metric["unit"],
            "baseline": metric["baseline"],
            "peak": metric["peak"],
            "current": metric["current"],
            "anomaly_started_at": metric["anomaly_started_at"],
        }
        if not self.scenario.compact_logs:
            result["requested_metric_name"] = metric_name
            result["series"] = metric["series"]
        return result

    def list_recent_commits(self, service: str, limit: int = 5) -> dict[str, Any]:
        commits_file = _safe_resolve(self.workspace / "metadata", "commits.json")
        commits: list[dict[str, Any]] = json.loads(commits_file.read_text(encoding="utf-8"))
        filtered = [c for c in commits if c.get("service") == service] or commits
        selected = filtered[: max(1, limit)]
        if self.scenario.compact_logs:
            selected = [
                {
                    "sha": c.get("sha"),
                    "pr": c.get("pr"),
                    "release": c.get("release"),
                    "deployed_at": c.get("deployed_at"),
                    "files_changed": c.get("files_changed", []),
                    "title": c.get("title") or c.get("message", "")[:90],
                }
                for c in selected
            ]
        return {
            "service": service,
            "commits": selected,
        }

    def read_source_snippet(
        self,
        file_path: str,
        start_line: int = 1,
        end_line: int = 80,
    ) -> dict[str, Any]:
        repo_root = self.workspace / "repo"
        target = _safe_resolve(repo_root, file_path)
        if not target.is_file():
            raise FileNotFoundError(f"Source file not found: {file_path}")

        lines = target.read_text(encoding="utf-8").splitlines()
        start = max(1, start_line)
        end = min(len(lines), max(start, end_line))
        numbered = [f"{idx:03d}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        return {
            "file_path": file_path,
            "start_line": start,
            "end_line": end,
            "total_lines": len(lines),
            "snippet": "\n".join(numbered),
        }

    def get_service_blast_radius(self, service: str) -> dict[str, Any]:
        map_file = _safe_resolve(self.workspace / "metadata", "service_map.json")
        data = json.loads(map_file.read_text(encoding="utf-8"))
        if service not in data:
            raise KeyError(f"Service {service!r} not found in service_map.json")
        return {"service": service, **data[service]}
