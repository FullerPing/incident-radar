"""Unit tests for payment_retry (note: only tested happy path in PR #1842)."""

from checkout.db_pool import CheckoutDBPool
from checkout.payment_retry import confirm_payment_with_retry


def test_happy_path_releases_connection() -> None:
    pool = CheckoutDBPool()
    result = confirm_payment_with_retry(
        pool=pool,
        gateway_charge=lambda _cid, _amt: {"status": "ok"},
        checkout_id="chk_001",
        amount_cents=4900,
    )
    assert result.status == "confirmed"
    assert pool.active_count == 0
