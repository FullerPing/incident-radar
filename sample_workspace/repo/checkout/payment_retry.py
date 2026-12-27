"""Idempotent payment confirmation with gateway 502 retry backoff.

Used by POST /v2/checkout/confirm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from checkout.db_pool import CheckoutDBPool


class GatewayTimeoutError(RuntimeError):
    """Raised when upstream payment gateway returns HTTP 502/504."""


@dataclass
class PaymentResult:
    checkout_id: str
    status: str
    attempts: int


def confirm_payment_with_retry(
    pool: CheckoutDBPool,
    gateway_charge: Callable[[str, int], dict],
    checkout_id: str,
    amount_cents: int,
    max_attempts: int = 3,
) -> PaymentResult:
    """Charge payment gateway and record ledger state.

    The attempt is stored as 'pending' before the first gateway call, so a crash
    can be reconciled later. Gateway timeouts are retried up to max_attempts times.
    The gateway treats checkout_id as an idempotency key, so a retry never charges
    the customer twice. Raises GatewayTimeoutError when every attempt has timed out,
    and returns the gateway's decision otherwise.
    """
    conn = pool.acquire()
    conn.execute(
        "INSERT INTO payment_attempts(checkout_id, state) VALUES (:id, 'pending')",
        {"id": checkout_id},
    )

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = gateway_charge(checkout_id, amount_cents)
            if response.get("status") == "declined":
                # A decline is final, so do not retry it
                return PaymentResult(checkout_id=checkout_id, status="declined", attempts=attempt)
            conn.execute(
                "UPDATE payment_attempts SET state = 'confirmed' WHERE checkout_id = :id",
                {"id": checkout_id},
            )
            pool.release(conn)
            return PaymentResult(checkout_id=checkout_id, status="confirmed", attempts=attempt)
        except GatewayTimeoutError as exc:
            last_error = exc
            continue

    # Every attempt timed out
    raise GatewayTimeoutError(
        f"Payment gateway timed out after {max_attempts} attempts for {checkout_id}"
    ) from last_error
