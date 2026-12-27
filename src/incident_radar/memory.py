"""SQLite-backed incident runbook memory store instrumented with Sentry `gen_ai.memory.client`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from incident_radar.telemetry import LocalTraceRecorder, memory_span


_EPHEMERAL_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"),
    re.compile(r"\breq-[a-z0-9-]+\b", re.I),
    re.compile(r"\bchk_\d+\b", re.I),
    re.compile(r"\b[0-9a-f]{16,32}\b", re.I),
    re.compile(r"\b\d+ms\b", re.I),
    re.compile(r"\bactive=\d+/\d+\b", re.I),
    re.compile(r"\bidle=\d+\b", re.I),
)


def normalize_memory_query(raw_query: str) -> str:
    """Strip ephemeral request IDs, timestamps, and counters to produce a stable fingerprint."""
    cleaned = raw_query
    for pattern in _EPHEMERAL_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    tokens = re.findall(r"[a-zA-Z0-9_-]{3,}", cleaned.lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
    return " ".join(seen[:16])


@dataclass(frozen=True)
class RunbookRecord:
    id: str
    service: str
    fingerprint: str
    title: str
    content: str
    score: float = 1.0

    def to_sentry_memory_record(self) -> dict[str, Any]:
        """Follow Sentry's `MemoryRecord` schema (`content` required + `id`, `score`, `metadata`)."""
        return {
            "id": self.id,
            "content": f"{self.title}: {self.content}",
            "score": round(self.score, 3),
            "metadata": {"service": self.service, "fingerprint": self.fingerprint},
        }


class RunbookMemoryStore:
    """Persistent or in-memory SQLite store for historical incident runbooks."""

    def __init__(self, workspace: Path, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_from_workspace(workspace)

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runbooks (
                id TEXT PRIMARY KEY,
                service TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _seed_from_workspace(self, workspace: Path) -> None:
        seed_file = workspace / "seed_runbooks.json"
        if not seed_file.is_file():
            return
        rows = json.loads(seed_file.read_text(encoding="utf-8"))
        for row in rows:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO runbooks (id, service, fingerprint, title, content)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["service"],
                    row["fingerprint"],
                    row["title"],
                    row["content"],
                ),
            )
        self._conn.commit()

    def search(
        self,
        raw_query: str,
        *,
        service: str | None,
        normalize: bool,
        agent_name: str,
        recorder: LocalTraceRecorder,
        top_k: int = 3,
    ) -> list[RunbookRecord]:
        """Search historical runbooks and emit a `gen_ai.memory.client` (`search_memory`) span."""
        effective_query = normalize_memory_query(raw_query) if normalize else raw_query.strip()

        with memory_span(
            recorder,
            agent_name=agent_name,
            operation="search_memory",
            query_text=effective_query,
        ) as (span, attrs):
            if not normalize:
                # Buggy path: raw LIKE substring match fails whenever query includes
                # ephemeral request UUIDs, checkout IDs, or timestamps.
                cursor = self._conn.execute(
                    """
                    SELECT id, service, fingerprint, title, content
                    FROM runbooks
                    WHERE lower(fingerprint) LIKE ? OR lower(content) LIKE ?
                    LIMIT ?
                    """,
                    (f"%{effective_query.lower()}%", f"%{effective_query.lower()}%", top_k),
                )
                matches = [
                    RunbookRecord(
                        id=row["id"],
                        service=row["service"],
                        fingerprint=row["fingerprint"],
                        title=row["title"],
                        content=row["content"],
                        score=1.0,
                    )
                    for row in cursor.fetchall()
                ]
            else:
                query_tokens = set(effective_query.split())
                cursor = self._conn.execute(
                    "SELECT id, service, fingerprint, title, content FROM runbooks"
                )
                scored: list[RunbookRecord] = []
                for row in cursor.fetchall():
                    doc_text = f"{row['service']} {row['fingerprint']} {row['title']} {row['content']}".lower()
                    doc_tokens = set(re.findall(r"[a-zA-Z0-9_-]{3,}", doc_text))
                    if not query_tokens:
                        continue
                    overlap = query_tokens & doc_tokens
                    if not overlap:
                        continue
                    score = len(overlap) / len(query_tokens)
                    if service and row["service"] == service:
                        score = min(0.99, score + 0.25)
                    if score >= 0.35:
                        scored.append(
                            RunbookRecord(
                                id=row["id"],
                                service=row["service"],
                                fingerprint=row["fingerprint"],
                                title=row["title"],
                                content=row["content"],
                                score=score,
                            )
                        )
                scored.sort(key=lambda rec: rec.score, reverse=True)
                matches = scored[:top_k]

            serialized = json.dumps(
                [m.to_sentry_memory_record() for m in matches],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            span.set_attribute("gen_ai.memory.record.count", len(matches))
            span.set_attribute("gen_ai.memory.records", serialized)
            attrs["gen_ai.memory.record.count"] = len(matches)
            return matches

    def upsert(
        self,
        record: RunbookRecord,
        *,
        agent_name: str,
        recorder: LocalTraceRecorder,
    ) -> None:
        """Persist a verified incident resolution into runbook memory (`upsert_memory`)."""
        with memory_span(
            recorder,
            agent_name=agent_name,
            operation="upsert_memory",
            record_id=record.id,
        ) as (span, attrs):
            self._conn.execute(
                """
                INSERT INTO runbooks (id, service, fingerprint, title, content)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    service=excluded.service,
                    fingerprint=excluded.fingerprint,
                    title=excluded.title,
                    content=excluded.content
                """,
                (
                    record.id,
                    record.service,
                    record.fingerprint,
                    record.title,
                    record.content,
                ),
            )
            self._conn.commit()
            serialized = json.dumps(
                [record.to_sentry_memory_record()],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            span.set_attribute("gen_ai.memory.record.count", 1)
            span.set_attribute("gen_ai.memory.records", serialized)
            attrs["gen_ai.memory.record.count"] = 1

    def close(self) -> None:
        self._conn.close()
