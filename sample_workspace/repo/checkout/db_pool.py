"""Connection pool configuration and lightweight pool wrapper for checkout-api."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PoolConfig:
    max_connections: int = 20
    acquire_timeout_ms: int = 2500
    statement_timeout_ms: int = 4000
    leak_detection_threshold_ms: int = 10000


class PoolExhaustedError(RuntimeError):
    """Raised when all database pool connections are leased past acquire_timeout_ms."""


class ConnectionHandle:
    def __init__(self, conn_id: int) -> None:
        self.conn_id = conn_id
        self.closed = False

    def execute(self, sql: str, params: dict) -> dict:
        if self.closed:
            raise RuntimeError("Cannot execute on released connection")
        return {"ok": True, "sql": sql, "params": params}


class CheckoutDBPool:
    def __init__(self, config: PoolConfig | None = None) -> None:
        self.config = config or PoolConfig()
        self._active: set[int] = set()
        self._next_id = 1

    @property
    def active_count(self) -> int:
        return len(self._active)

    def acquire(self) -> ConnectionHandle:
        if len(self._active) >= self.config.max_connections:
            raise PoolExhaustedError(
                f"connection pool exhausted after {self.config.acquire_timeout_ms}ms "
                f"(active={len(self._active)}/{self.config.max_connections}, idle=0)"
            )
        conn_id = self._next_id
        self._next_id += 1
        self._active.add(conn_id)
        return ConnectionHandle(conn_id)

    def release(self, conn: ConnectionHandle) -> None:
        conn.closed = True
        self._active.discard(conn.conn_id)
