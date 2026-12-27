# IncidentRadar — Autonomous Incident Triage Agent with Sentry Agent Tracing

**IncidentRadar** is a runnable, two-agent production incident and PR-regression triage harness built on **Sentry Python SDK 3.x (`sentry-sdk>=3.0.0`)** using Sentry's official **AI Agent Monitoring** semantic conventions (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`, `gen_ai.memory.client`, `gen_ai.handoff`, and **Sentry Conversations**).

It ships with a realistic embedded production incident workspace (`sample_workspace/`: `checkout-api` outage `INC-4091` caused by a real DB connection-pool leak in `checkout/payment_retry.py`, commit `c91f4a2`) and a deterministic **`--scenario buggy` vs `--scenario fixed`** toggle that works in **both** zero-API-key `--mock` mode and live LLM mode (OpenAI, OpenRouter, or Google Gemini).

---

## Architecture & Sentry Span Hierarchy

```mermaid
flowchart TD
    Root["incident_radar.triage (Root Segment Span + gen_ai.conversation.id)"]
    A1["gen_ai.invoke_agent: LogForensicsAgent"]
    M1["gen_ai.memory.client: search_memory (SQLite Runbooks)"]
    C1["gen_ai.chat: LLM Reasoning & Tool Planning"]
    T1["gen_ai.execute_tool: search_logs"]
    T2["gen_ai.execute_tool: query_metrics_window"]
    T3["gen_ai.execute_tool: list_recent_commits"]
    T4["gen_ai.execute_tool: read_source_snippet"]
    HO["gen_ai.handoff: LogForensicsAgent -> PatchVerifierAgent"]
    A2["gen_ai.invoke_agent: PatchVerifierAgent"]
    C2["gen_ai.chat: Verification & Report Synthesis"]
    T5["gen_ai.execute_tool: get_service_blast_radius"]
    M2["gen_ai.memory.client: upsert_memory (Save Verified Fix)"]

    Root --> A1
    Root --> HO
    Root --> A2
    A1 --> M1
    A1 --> C1
    A1 --> T1
    A1 --> T2
    A1 --> T3
    A1 --> T4
    A2 --> C2
    A2 --> T5
    A2 --> M2
```

Every model span (`gen_ai.chat`) ends **before** its requested tool span (`gen_ai.execute_tool`) begins so model latency never wraps tool execution time. All spans share `gen_ai.conversation.id` and `user.*` attribution for Sentry's **Conversations** replay view, and `gen_ai.usage.*` lives strictly on `gen_ai.chat` spans (preventing double-counting on Sentry's Agents Dashboard).

---

## Measured Before vs After

Real calls to `gemini-3.5-flash-lite` on the sample incident. Medians of five runs (`buggy`, `fixed`) and three runs (`ultra`):

| Metric | `buggy` | `fixed` | `ultra` |
| :--- | ---: | ---: | ---: |
| Reports accepted | 0 of 5 | 5 of 5 | 3 of 3 |
| Named the right commit | 5 of 5 | 5 of 5 | 3 of 3 |
| Time, without rate limit waits | 10.3 s | 4.1 s | 2.4 s |
| Model calls | 4 | 4 | 2 |
| Failed tool calls | 1 | 0 | 0 |
| Input tokens | 106,941 | 5,415 | 2,046 |
| Total tokens | 108,765 | 6,351 | 2,662 |
| Cost at list price | $0.0243 | $0.0038 | $0.0022 |

- The weak spots in `buggy` are there on purpose. How the model reacts to them is not scripted.
- `ultra` calls the tools from code with a metric name and line range chosen for this incident, so it shows a lower limit and is not a general agent.
- This is one incident and one model. Results vary between runs.

`--mock` replaces the model with scripted replies and simulated delays, for tests and offline demos. Its token counts, times and costs are **not** measurements, and its spans are labelled `mock/...` in Sentry.

---

## Demo

![A real run of both versions, then their traces in Sentry](docs/demo.gif)

## 1-Command Quickstart

### Windows (PowerShell)

```powershell
# 1. Create venv & install (Python 3.10+)
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"

# 2. (Optional) Configure SENTRY_DSN to stream live traces to Sentry
Copy-Item .env.example .env
# Edit .env and paste your SENTRY_DSN

# 3. Run BOTH buggy and fixed scenarios + export interactive HTML waterfall report
.\.venv\Scripts\incident-radar.exe compare --mock --report-out demo_report.html
```

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env  # paste SENTRY_DSN to send live traces
.venv/bin/incident-radar compare --mock --report-out demo_report.html
```

### Individual Commands

```bash
# Run only the buggy version (scripted model)
incident-radar run --scenario buggy --mock

# Run only the fixed version (scripted model)
incident-radar run --scenario fixed --mock

# Run the ultra version (scripted model)
incident-radar run --scenario ultra --mock

# Group multiple runs into one Sentry Conversation
incident-radar run --scenario buggy --mock --conversation-id inc-4091-demo
incident-radar run --scenario fixed --mock --conversation-id inc-4091-demo

# Run with a REAL LLM (auto-detected from OPENAI_API_KEY / OPENROUTER_API_KEY / GEMINI_API_KEY)
incident-radar compare --provider gemini

# Verify Sentry SDK 3.x & DSN setup
incident-radar verify-sentry

# Run full automated test suite (unit + E2E + real Sentry SDK envelope transport verification)
pytest -v
```

---

## Environment Variables

Copy `.env.example` to `.env` (loaded automatically on CLI startup without extra dependencies):

| Variable | Required? | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `SENTRY_DSN` | For live Sentry UI | *(empty = offline)* | Sentry project DSN (free Developer plan includes Agent Tracing) |
| `SENTRY_ENVIRONMENT` | No | `dev-challenge` | Environment tag attached to spans & events |
| `SENTRY_RELEASE` | No | `incident-radar@0.1.0` | Release version attached to traces |
| `INCIDENT_RADAR_PROVIDER` | No | `auto` | `auto`, `mock`, `openai`, `openrouter`, or `gemini` |
| `OPENAI_API_KEY` | Only for `--provider openai` | *(none)* | OpenAI Chat Completions API key |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Model ID sent to OpenAI / used in `--mock` cost modeling |
| `OPENROUTER_API_KEY` | Only for `--provider openrouter` | *(none)* | OpenRouter API key |
| `OPENROUTER_MODEL` | No | `openai/gpt-4o-mini` | Model ID sent to OpenRouter |
| `GEMINI_API_KEY` | Only for `--provider gemini` | *(none)* | Google Gemini API key |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Model ID sent to Google Gemini |

---

## Weak Spots in the `buggy` Version

1. **Misleading tool description:** `query_metrics_window` gives `db.pool.exhaustion` as an example, but the metric is called `db_pool_exhaustion_rate`.
2. **Raw log dumps:** `search_logs` returns every matching line, and the handoff copies the whole history to the second agent.
3. **Runbook search with raw alert text:** request IDs and timestamps in the query mean that nothing matches.
4. **Loose output prompt:** the prompt asks for markdown and JSON, while the parser accepts only JSON, so the report is rejected with `IncidentReportSchemaError`.

---

## Project Layout

```text
incident-radar/
├── pyproject.toml                # Package metadata, CLI script `incident-radar`, pytest config
├── requirements.txt              # sentry-sdk>=3.0.0, httpx>=0.27.0, pytest>=8.0.0
├── .env.example                  # Sentry DSN + optional LLM provider configuration
├── README.md                     # Architecture, measurements and quickstart
├── sample_workspace/             # Embedded checkout-api INC-4091 logs, repo code, commits, metrics, runbooks
├── src/incident_radar/
│   ├── agents.py                 # Two-agent orchestrator (LogForensicsAgent -> handoff -> PatchVerifierAgent)
│   ├── cli.py                    # `run`, `compare`, `verify-sentry` CLI
│   ├── config.py                 # Buggy vs fixed ScenarioConfig toggles & .env loader
│   ├── memory.py                 # SQLite RunbookMemoryStore with `gen_ai.memory.client` spans
│   ├── models.py                 # Typed models, TokenUsage subset guards, strict IncidentReport validator
│   ├── report.py                 # Terminal scorecard & self-contained HTML waterfall exporter
│   ├── telemetry.py              # Sentry SDK 3.x Agent Tracing wrapper (no deprecated attributes)
│   ├── tools.py                  # Real log/commit/source/metric/blast-radius tools + circuit breaker
│   └── llm/
│       ├── base.py               # Protocol & content-derived token estimator
│       ├── mock_client.py        # Scripted model replies for tests and offline demos
│       └── http_clients.py       # Live OpenAI, OpenRouter, and Google Gemini httpx adapters
└── tests/
    ├── conftest.py               # Real Sentry SDK 3.x Transport capturing streamed span v2 & event envelopes
    ├── test_tools_and_memory.py  # Unit tests for compaction, aliases, circuit breaker, path guard, memory, schema
    ├── test_llm_clients.py       # Unit tests for token/cost math, OpenAI/OpenRouter/Gemini mock HTTP transport
    ├── test_e2e_scenarios.py     # E2E before/after delta assertions, CLI tests, real pool-leak reproducer
    └── test_sentry_telemetry.py  # Deep envelope tests verifying exact span hierarchy, attributes, & linked errors
```
