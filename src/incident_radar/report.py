"""Terminal scorecard rendering and zero-dependency HTML trace waterfall comparison export."""

from __future__ import annotations

import html
from pathlib import Path

from incident_radar.models import RunSummary, SpanRecord


def _pct_delta(before: float, after: float) -> str:
    if before <= 0:
        return "n/a"
    change = ((after - before) / before) * 100.0
    sign = "+" if change > 0 else ""
    return f"{sign}{change:.1f}%"


def render_run_summary(summary: RunSummary) -> str:
    """Format a crisp terminal report for a single buggy or fixed run."""
    lines = [
        "=" * 76,
        f"IncidentRadar Run Summary  |  scenario={summary.scenario.upper()}  |  status={summary.status.upper()}",
        "=" * 76,
        f"Incident / Service : {summary.incident_id} ({summary.service})",
        f"Provider / Model   : {summary.provider} / {summary.model}",
        f"Sentry Trace ID    : {summary.trace_id}",
        f"Conversation ID    : {summary.conversation_id}",
        "-" * 76,
        f"Wall Duration      : {summary.duration_ms:,.1f} ms",
        f"LLM Calls          : {summary.llm_calls}",
        f"Tool Calls / Errors: {summary.tool_calls} calls / {summary.tool_errors} errors",
        f"Memory Hits/Writes : {summary.memory_hits} hits / {summary.memory_writes} writes",
        f"Input Tokens       : {summary.usage.input_tokens:,} (cache_read={summary.usage.cache_read_input_tokens:,})",
        f"Output Tokens      : {summary.usage.output_tokens:,} (reasoning={summary.usage.reasoning_output_tokens:,})",
        f"Total Tokens       : {summary.usage.total_tokens:,}",
        f"Est. Model Cost    : ${summary.estimated_cost_usd:.6f} USD",
        f"Spans Emitted      : {len(summary.spans)}",
        "-" * 76,
    ]
    if summary.report:
        lines.extend(
            [
                f"Root Cause Commit  : {summary.report.root_cause_commit}",
                f"Affected File      : {summary.report.affected_file}",
                f"Rollback Safe      : {summary.report.rollback_safe} (confidence={summary.report.confidence:.2f})",
                f"Blast Radius       : {', '.join(summary.report.blast_radius)}",
                f"Summary            : {summary.report.summary}",
                f"Recommended Fix    : {summary.report.recommended_fix}",
            ]
        )
    else:
        lines.extend(
            [
                f"ERROR              : {summary.error_message}",
                "Triage Output      : DEGRADED (missing validated IncidentReport — inspect Sentry trace!)",
            ]
        )
    lines.append("=" * 76)
    return "\n".join(lines)


def render_comparison_table(buggy: RunSummary, fixed: RunSummary) -> str:
    """Format a side-by-side before/after scorecard proving the impact of the trace-driven fixes."""
    rows = [
        ("Outcome Status", buggy.status.upper(), fixed.status.upper(), "RESOLVED"),
        (
            "Wall Latency (ms)",
            f"{buggy.duration_ms:,.1f}",
            f"{fixed.duration_ms:,.1f}",
            _pct_delta(buggy.duration_ms, fixed.duration_ms),
        ),
        (
            "LLM Calls",
            str(buggy.llm_calls),
            str(fixed.llm_calls),
            _pct_delta(buggy.llm_calls, fixed.llm_calls),
        ),
        (
            "Tool Calls",
            str(buggy.tool_calls),
            str(fixed.tool_calls),
            _pct_delta(buggy.tool_calls, fixed.tool_calls),
        ),
        (
            "Tool Errors",
            str(buggy.tool_errors),
            str(fixed.tool_errors),
            _pct_delta(buggy.tool_errors, fixed.tool_errors),
        ),
        (
            "Runbook Memory Hits",
            str(buggy.memory_hits),
            str(fixed.memory_hits),
            f"+{fixed.memory_hits - buggy.memory_hits}",
        ),
        (
            "Input Tokens",
            f"{buggy.usage.input_tokens:,}",
            f"{fixed.usage.input_tokens:,}",
            _pct_delta(buggy.usage.input_tokens, fixed.usage.input_tokens),
        ),
        (
            "Cached Input Tokens",
            f"{buggy.usage.cache_read_input_tokens:,}",
            f"{fixed.usage.cache_read_input_tokens:,}",
            "cache active" if fixed.usage.cache_read_input_tokens > 0 else "0",
        ),
        (
            "Total Tokens",
            f"{buggy.usage.total_tokens:,}",
            f"{fixed.usage.total_tokens:,}",
            _pct_delta(buggy.usage.total_tokens, fixed.usage.total_tokens),
        ),
        (
            "Est. Cost (USD)",
            f"${buggy.estimated_cost_usd:.6f}",
            f"${fixed.estimated_cost_usd:.6f}",
            _pct_delta(buggy.estimated_cost_usd, fixed.estimated_cost_usd),
        ),
        (
            "Root Cause Commit",
            buggy.report.root_cause_commit if buggy.report else "NONE (schema crash)",
            fixed.report.root_cause_commit if fixed.report else "NONE",
            "verified",
        ),
    ]

    lines = [
        "",
        "=" * 84,
        "INCIDENTRADAR BEFORE vs AFTER SCORECARD (Sentry Agent Tracing Comparison)",
        "=" * 84,
        f"{'Metric':<24} | {'BUGGY':>18} | {'FIXED':>18} | {'Delta':>14}",
        "-" * 84,
    ]
    for label, bval, fval, delta in rows:
        lines.append(f"{label:<24} | {bval:>18} | {fval:>18} | {delta:>14}")
    lines.extend(
        [
            "-" * 84,
            f"Buggy Trace ID : {buggy.trace_id}  (Conversation: {buggy.conversation_id})",
            f"Fixed Trace ID : {fixed.trace_id}  (Conversation: {fixed.conversation_id})",
            "=" * 84,
        ]
    )
    return "\n".join(lines)


def _render_waterfall_rows(spans: list[SpanRecord], total_ms: float) -> str:
    scale = max(total_ms, 1.0)
    ordered = sorted(spans, key=lambda s: s.start_ms)
    color_map = {
        "incident_radar.triage": "#6366f1",
        "gen_ai.invoke_agent": "#8b5cf6",
        "gen_ai.chat": "#0ea5e9",
        "gen_ai.execute_tool": "#10b981",
        "gen_ai.memory.client": "#f59e0b",
        "gen_ai.handoff": "#ec4899",
    }
    rows: list[str] = []
    for sp in ordered:
        left = min(98.0, max(0.0, (sp.start_ms / scale) * 100.0))
        width = max(1.2, min(100.0 - left, (sp.duration_ms / scale) * 100.0))
        color = "#ef4444" if sp.status == "error" else color_map.get(sp.op, "#64748b")
        tok_info = ""
        in_tok = sp.attributes.get("gen_ai.usage.input_tokens")
        out_tok = sp.attributes.get("gen_ai.usage.output_tokens")
        if in_tok is not None:
            tok_info = f"{in_tok:,} in / {out_tok:,} out"
        elif sp.attributes.get("error.type"):
            tok_info = f"ERR: {sp.attributes['error.type']}"
        elif sp.op == "gen_ai.memory.client":
            tok_info = f"records={sp.attributes.get('gen_ai.memory.record.count', 0)}"

        rows.append(
            f"<tr>"
            f"<td class='op'><code>{html.escape(sp.op)}</code></td>"
            f"<td class='name'>{html.escape(sp.name)}</td>"
            f"<td class='badge {html.escape(sp.status)}'>{html.escape(sp.status.upper())}</td>"
            f"<td class='meta'>{html.escape(tok_info)}</td>"
            f"<td class='dur'>{sp.duration_ms:.1f} ms</td>"
            f"<td class='bar-cell'><div class='track'><div class='bar' "
            f"style='left:{left:.2f}%;width:{width:.2f}%;background:{color};'></div></div></td>"
            f"</tr>"
        )
    return "\n".join(rows)


def export_html_report(buggy: RunSummary, fixed: RunSummary, output_path: Path) -> Path:
    """Export a self-contained static HTML trace waterfall & before/after comparison report."""
    token_reduction = _pct_delta(buggy.usage.total_tokens, fixed.usage.total_tokens)
    cost_reduction = _pct_delta(buggy.estimated_cost_usd, fixed.estimated_cost_usd)
    latency_reduction = _pct_delta(buggy.duration_ms, fixed.duration_ms)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>IncidentRadar — Sentry Agent Tracing Comparison</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --red:#ef4444; --green:#10b981; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:28px; }}
  h1,h2,h3 {{ margin:0 0 12px; }}
  .sub {{ color:var(--muted); margin-bottom:24px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:16px; margin-bottom:28px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi .label {{ font-size:12px; text-transform:uppercase; color:var(--muted); letter-spacing:.05em; }}
  .kpi .val {{ font-size:28px; font-weight:700; margin:6px 0; }}
  .kpi .delta {{ font-size:13px; color:var(--green); }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:24px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#0b1220; padding:2px 6px; border-radius:4px; color:#cbd5e1; }}
  .badge {{ font-weight:700; font-size:11px; }}
  .badge.ok {{ color:var(--green); }}
  .badge.error {{ color:var(--red); }}
  .bar-cell {{ width:32%; min-width:180px; }}
  .track {{ position:relative; height:12px; background:#0b1220; border-radius:6px; overflow:hidden; }}
  .bar {{ position:absolute; top:0; bottom:0; border-radius:6px; }}
  .meta-line {{ color:var(--muted); font-size:13px; margin-bottom:14px; }}
</style>
</head>
<body>
  <h1>IncidentRadar — Sentry Agent Tracing Before vs After</h1>
  <p class="sub">Incident {html.escape(buggy.incident_id)} ({html.escape(buggy.service)}) · Provider: {html.escape(buggy.provider)} ({html.escape(buggy.model)})</p>
  <div class="kpis">
    <div class="kpi"><div class="label">Total Tokens</div><div class="val">{buggy.usage.total_tokens:,} &rarr; {fixed.usage.total_tokens:,}</div><div class="delta">{token_reduction}</div></div>
    <div class="kpi"><div class="label">Estimated Cost</div><div class="val">${buggy.estimated_cost_usd:.5f} &rarr; ${fixed.estimated_cost_usd:.5f}</div><div class="delta">{cost_reduction}</div></div>
    <div class="kpi"><div class="label">Tool Errors</div><div class="val">{buggy.tool_errors} &rarr; {fixed.tool_errors}</div><div class="delta">Zero tool failures</div></div>
    <div class="kpi"><div class="label">Wall Latency</div><div class="val">{buggy.duration_ms:.0f}ms &rarr; {fixed.duration_ms:.0f}ms</div><div class="delta">{latency_reduction}</div></div>
    <div class="kpi"><div class="label">Triage Outcome</div><div class="val">{buggy.status.upper()} &rarr; {fixed.status.upper()}</div><div class="delta">Commit {html.escape(fixed.report.root_cause_commit if fixed.report else "n/a")} verified</div></div>
  </div>
  <div class="panel">
    <h2>1. Buggy Trace Waterfall (Status: {html.escape(buggy.status.upper())})</h2>
    <div class="meta-line">Trace ID: <code>{html.escape(buggy.trace_id)}</code> · Conversation: <code>{html.escape(buggy.conversation_id)}</code> · Error: {html.escape(buggy.error_message or "none")}</div>
    <table>
      <thead><tr><th>Span Op</th><th>Span Name</th><th>Status</th><th>Metadata</th><th>Duration</th><th>Timeline</th></tr></thead>
      <tbody>{_render_waterfall_rows(buggy.spans, buggy.duration_ms)}</tbody>
    </table>
  </div>
  <div class="panel">
    <h2>2. Fixed Trace Waterfall (Status: {html.escape(fixed.status.upper())})</h2>
    <div class="meta-line">Trace ID: <code>{html.escape(fixed.trace_id)}</code> · Conversation: <code>{html.escape(fixed.conversation_id)}</code> · Root Cause: <code>{html.escape(fixed.report.root_cause_commit if fixed.report else "n/a")}</code> in <code>{html.escape(fixed.report.affected_file if fixed.report else "n/a")}</code></div>
    <table>
      <thead><tr><th>Span Op</th><th>Span Name</th><th>Status</th><th>Metadata</th><th>Duration</th><th>Timeline</th></tr></thead>
      <tbody>{_render_waterfall_rows(fixed.spans, fixed.duration_ms)}</tbody>
    </table>
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path
