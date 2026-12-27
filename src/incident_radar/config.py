"""Configuration, .env loading, and deterministic buggy vs fixed scenario toggles."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "sample_workspace"


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    target = env_path or (Path(__file__).resolve().parents[2] / ".env")
    loaded: dict[str, str] = {}
    if not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


@dataclass(frozen=True)
class ScenarioConfig:
    """Explicit behavioral flags distinguishing the buggy production build from the fixed build."""

    name: str  # "buggy" | "fixed"
    compact_logs: bool
    max_raw_log_lines: int
    normalize_metric_aliases: bool
    enable_tool_circuit_breaker: bool
    max_consecutive_tool_errors: int
    max_forensics_turns: int
    normalize_memory_query: bool
    compact_handoff_context: bool
    strict_json_mode: bool
    simulate_prompt_cache: bool
    batch_initial_tools: bool = False
    prefetch_blast_radius: bool = False
    prefetch_forensics_tools: bool = False

    @classmethod
    def buggy(cls) -> "ScenarioConfig":
        """Reproduces 4 realistic production agent failures visible in Sentry Agent Tracing."""
        return cls(
            name="buggy",
            compact_logs=False,
            max_raw_log_lines=200,
            normalize_metric_aliases=False,
            enable_tool_circuit_breaker=False,
            max_consecutive_tool_errors=10,
            max_forensics_turns=10,
            normalize_memory_query=False,
            compact_handoff_context=False,
            strict_json_mode=False,
            simulate_prompt_cache=False,
            batch_initial_tools=False,
            prefetch_blast_radius=False,
            prefetch_forensics_tools=False,
        )

    @classmethod
    def fixed(cls) -> "ScenarioConfig":
        """Applies targeted v2 fixes: log/metric/commit compaction, Turn-1 parallel fan-out, and 1-shot verification."""
        return cls(
            name="fixed",
            compact_logs=True,
            max_raw_log_lines=20,
            normalize_metric_aliases=True,
            enable_tool_circuit_breaker=True,
            max_consecutive_tool_errors=2,
            max_forensics_turns=8,
            normalize_memory_query=True,
            compact_handoff_context=True,
            strict_json_mode=True,
            simulate_prompt_cache=True,
            batch_initial_tools=True,
            prefetch_blast_radius=True,
            prefetch_forensics_tools=False,
        )

    @classmethod
    def ultra(cls) -> "ScenarioConfig":
        """v3 theoretical-floor mode: deterministic evidence hydration + 2-call (1+1) multi-agent pipeline."""
        return cls(
            name="ultra",
            compact_logs=True,
            max_raw_log_lines=20,
            normalize_metric_aliases=True,
            enable_tool_circuit_breaker=True,
            max_consecutive_tool_errors=2,
            max_forensics_turns=2,
            normalize_memory_query=True,
            compact_handoff_context=True,
            strict_json_mode=True,
            simulate_prompt_cache=True,
            batch_initial_tools=True,
            prefetch_blast_radius=True,
            prefetch_forensics_tools=True,
        )

    @classmethod
    def from_name(cls, name: str) -> "ScenarioConfig":
        normalized = name.strip().lower()
        if normalized == "buggy":
            return cls.buggy()
        if normalized == "fixed":
            return cls.fixed()
        if normalized == "ultra":
            return cls.ultra()
        raise ValueError(f"Unsupported scenario {name!r}. Expected 'buggy', 'fixed', or 'ultra'.")


@dataclass(frozen=True)
class RuntimeConfig:
    workspace: Path
    scenario: ScenarioConfig
    provider: str  # "mock" | "openai" | "openrouter" | "gemini"
    model: str
    api_key: str | None
    sentry_dsn: str | None
    sentry_environment: str
    sentry_release: str
    incident_id: str = "INC-4091"
    service: str = "checkout-api"
    user_id: str = "oncall-sre-01"
    username: str = "oncall-engineer"
    conversation_id: str | None = None
    fast_mode: bool = False  # True skips realistic demo sleep pacing (used in unit tests)


def resolve_provider(requested: str | None, force_mock: bool) -> tuple[str, str, str | None]:
    """Resolve (provider_name, model_name, api_key) cleanly from CLI flags and env vars."""
    if force_mock:
        return ("mock", os.getenv("OPENAI_MODEL") or "gpt-4o-mini", None)

    choice = (requested or os.getenv("INCIDENT_RADAR_PROVIDER") or "auto").strip().lower()

    if choice == "mock":
        return ("mock", os.getenv("OPENAI_MODEL") or "gpt-4o-mini", None)

    if choice == "openai" or (choice == "auto" and os.getenv("OPENAI_API_KEY")):
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required when provider='openai'")
        return ("openai", os.getenv("OPENAI_MODEL") or "gpt-4o-mini", key)

    if choice == "openrouter" or (choice == "auto" and os.getenv("OPENROUTER_API_KEY")):
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is required when provider='openrouter'")
        return ("openrouter", os.getenv("OPENROUTER_MODEL") or "openai/gpt-4o-mini", key)

    if choice == "gemini" or (choice == "auto" and os.getenv("GEMINI_API_KEY")):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required when provider='gemini'")
        return ("gemini", os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite", key)

    if choice == "auto":
        # Zero-config fallback to deterministic mock when no live key is configured
        return ("mock", os.getenv("OPENAI_MODEL") or "gpt-4o-mini", None)

    raise ValueError(
        f"Unknown provider {choice!r}. Choose from: auto, mock, openai, openrouter, gemini."
    )
