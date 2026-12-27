"""Shared pytest fixtures including a real Sentry SDK 3.x envelope capture transport."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import sentry_sdk

from incident_radar.config import DEFAULT_WORKSPACE
from incident_radar.telemetry import flush_sentry, init_sentry


def _unwrap_sentry_attr(raw: Any) -> Any:
    """Unwrap Sentry span v2 typed attribute dicts (`{'value': ..., 'type': ...}`)."""
    if isinstance(raw, dict) and set(raw.keys()) == {"value", "type"}:
        return raw["value"]
    return raw


class CapturedSentryStore(sentry_sdk.Transport):
    """Real `sentry_sdk.Transport` capturing streamed spans (v2) & error events in memory."""

    def __init__(self) -> None:
        super().__init__()
        self.envelopes: list[Any] = []
        self.spans: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def capture_envelope(self, envelope: Any) -> None:
        self.envelopes.append(envelope)
        for item in envelope.items:
            raw_bytes = item.get_bytes()
            if not raw_bytes:
                continue
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if item.type == "span":
                for sp in payload.get("items", []):
                    unwrapped = dict(sp)
                    unwrapped["attrs"] = {
                        k: _unwrap_sentry_attr(v)
                        for k, v in (sp.get("attributes") or {}).items()
                    }
                    self.spans.append(unwrapped)
            elif item.type == "event":
                self.events.append(payload)

    def clear(self) -> None:
        self.envelopes.clear()
        self.spans.clear()
        self.events.clear()


@pytest.fixture(autouse=True)
def _block_live_sentry_in_tests(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Prevent pytest from accidentally loading a developer's real .env SENTRY_DSN."""
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    monkeypatch.setattr("incident_radar.cli.load_dotenv", lambda *_a, **_kw: {})
    sentry_sdk.init(dsn="")
    yield
    sentry_sdk.init(dsn="")


@pytest.fixture()
def sentry_capture() -> CapturedSentryStore:
    store = CapturedSentryStore()
    init_sentry(
        dsn="https://testkey@o12345.ingest.sentry.io/67890",
        environment="pytest",
        release="incident-radar@test",
        transport=store,
    )
    yield store
    flush_sentry(timeout=5.0)
    sentry_sdk.init(dsn="")


@pytest.fixture()
def workspace_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "sample_workspace"
    shutil.copytree(DEFAULT_WORKSPACE, dest)
    return dest
