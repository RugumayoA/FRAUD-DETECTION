"""Unit tests for rules R1-R5: fires / doesn't fire / not evaluated, and boundaries."""
from datetime import timedelta, timezone

import pytest

from conftest import local
from rules import (evaluate, r1_balance_mismatch, r2_burst_to_business, r3_burst_from_payer,
                   r4_odd_hours, r5_small_amount)
from settings import DEFAULTS, settings_for

S = DEFAULTS
T0 = local(2026, 12, 1, 12, 0)


def by_id(results):
    return {r.id: r for r in results}


# ---------------------------------------------------------------- R1 balance mismatch
class TestR1:
    def test_fires_when_balance_change_differs(self, make_payment):
        r = r1_balance_mismatch(make_payment(20000, balance_before=50000, balance_after=68000), S)
        assert r.fired is True and r.weight == "HIGH"
        assert "UGX 18,000" in r.reason and "UGX 20,000" in r.reason

    def test_does_not_fire_when_balance_matches(self, make_payment):
        r = r1_balance_mismatch(make_payment(20000, balance_before=50000, balance_after=70000), S)
        assert r.fired is False

    @pytest.mark.parametrize("before,after", [(None, 70000), (50000, None), (None, None)])
    def test_not_evaluated_when_balance_missing(self, make_payment, before, after):
        r = r1_balance_mismatch(make_payment(20000, balance_before=before, balance_after=after), S)
        assert r.fired is None
        assert "Not checked" in r.reason

    def test_tolerance(self, make_payment):
        p = make_payment(20000, balance_before=50000, balance_after=69950)    # 50 short
        assert r1_balance_mismatch(p, S).fired is True
        assert r1_balance_mismatch(p, settings_for({"balance_tolerance_ugx": 50})).fired is False
        assert r1_balance_mismatch(p, settings_for({"balance_tolerance_ugx": 49})).fired is True

    def test_floating_point_noise_is_not_a_mismatch(self, make_payment):
        # 19833.27 - 8.31 == 19824.960000000003 in floating point
        assert r1_balance_mismatch(make_payment(19824.96, balance_before=8.31, balance_after=19833.27), S).fired is False
        # compared in whole shillings: a 0.33 UGX gap is noise, a 0.7 UGX gap rounds to 1 shilling
        assert r1_balance_mismatch(make_payment(19824.96, balance_before=8.31, balance_after=19833.60), S).fired is False
        assert r1_balance_mismatch(make_payment(19824.96, balance_before=8.31, balance_after=19833.97), S).fired is True

    def test_zero_balance_is_evaluated_not_missing(self, make_payment):
        assert r1_balance_mismatch(make_payment(500, balance_before=0, balance_after=500), S).fired is False


# ---------------------------------------------------------------- R2 burst to business
class TestR2:
    def burst(self, make_payment, n, end=T0, minutes=9):
        """n earlier payments from different payers spread over the last `minutes` minutes."""
        return [make_payment(1000, at=end - timedelta(minutes=minutes * (i + 1) / n), payer=f"p{i}") for i in range(n)]

    def test_fires_above_minimum_with_no_history(self, make_payment):
        p = make_payment(at=T0, payer="new")
        r = r2_burst_to_business(p, self.burst(make_payment, 5), S)   # 5 earlier + this = 6 > 5
        assert r.fired is True and r.weight == "MEDIUM"
        assert r.reason.startswith("6 payments in 10 min; your usual is 0")

    def test_does_not_fire_at_exactly_minimum(self, make_payment):
        r = r2_burst_to_business(make_payment(at=T0), self.burst(make_payment, 4), S)  # 5, not > 5
        assert r.fired is False

    def test_busy_business_has_higher_limit(self, make_payment):
        # 2 payments in every 10-minute window for the last 7 days -> usual 2, limit max(5, 3 x 2) = 6
        hist = []
        t = T0 - timedelta(minutes=10)
        while t > T0 - timedelta(days=7):
            hist += [make_payment(1000, at=t - timedelta(minutes=1), payer="a"),
                     make_payment(1000, at=t - timedelta(minutes=6), payer="b")]
            t -= timedelta(minutes=10)
        p = make_payment(at=T0, payer="c")
        r6 = r2_burst_to_business(p, hist + self.burst(make_payment, 5), S)   # 6 payments
        assert r6.fired is False and "your usual is 2" in r6.reason
        r7 = r2_burst_to_business(p, hist + self.burst(make_payment, 6), S)   # 7 payments
        assert r7.fired is True
        assert r7.reason.startswith("7 payments in 10 min; your usual is 2")

    def test_ignores_payments_at_or_after_current_time(self, make_payment):
        p = make_payment(at=T0)
        later = [make_payment(1000, at=T0, payer=f"same{i}") for i in range(10)]
        later += [make_payment(1000, at=T0 + timedelta(seconds=i + 1), payer=f"after{i}") for i in range(10)]
        assert by_id(evaluate(p, later, S))["R2"].fired is False
        assert by_id(evaluate(p, later, S))["R2"].reason.startswith("1 payments")

    def test_ignores_payments_outside_window_and_other_businesses(self, make_payment):
        p = make_payment(at=T0)
        old = [make_payment(1000, at=T0 - timedelta(minutes=10, seconds=1), payer=f"o{i}") for i in range(10)]
        other = [make_payment(1000, at=T0 - timedelta(minutes=1), payer=f"x{i}", business="other") for i in range(10)]
        assert by_id(evaluate(p, old + other, S))["R2"].fired is False

    def test_window_start_is_inclusive(self, make_payment):
        p = make_payment(at=T0)
        edge = [make_payment(1000, at=T0 - timedelta(minutes=10), payer=f"e{i}") for i in range(5)]
        assert by_id(evaluate(p, edge, S))["R2"].fired is True

    def test_override_minimum(self, make_payment):
        p = make_payment(at=T0)
        hist = self.burst(make_payment, 2)        # 3 payments
        assert by_id(evaluate(p, hist, S))["R2"].fired is False
        assert by_id(evaluate(p, hist, settings_for({"burst_min_payments": 2})))["R2"].fired is True


# ---------------------------------------------------------------- R3 burst from one payer
class TestR3:
    def test_fires_when_same_payer_more_than_k(self, make_payment):
        hist = [make_payment(1000, at=T0 - timedelta(minutes=m), payer="X") for m in (1, 3, 5)]
        r = r3_burst_from_payer(make_payment(at=T0, payer="X"), hist, S)   # 4 > 3
        assert r.fired is True and r.weight == "MEDIUM" and "4 times" in r.reason

    def test_does_not_fire_at_exactly_k(self, make_payment):
        hist = [make_payment(1000, at=T0 - timedelta(minutes=m), payer="X") for m in (1, 3)]
        assert r3_burst_from_payer(make_payment(at=T0, payer="X"), hist, S).fired is False

    def test_other_payers_not_counted(self, make_payment):
        hist = [make_payment(1000, at=T0 - timedelta(minutes=1), payer=f"Y{i}") for i in range(9)]
        assert r3_burst_from_payer(make_payment(at=T0, payer="X"), hist, S).fired is False

    def test_ignores_payments_at_or_after_current_time(self, make_payment):
        p = make_payment(at=T0, payer="X")
        hist = [make_payment(1000, at=T0, payer="X") for _ in range(5)]
        hist += [make_payment(1000, at=T0 + timedelta(minutes=1), payer="X") for _ in range(5)]
        r = by_id(evaluate(p, hist, S))["R3"]
        assert r.fired is False and "1 time " in r.reason

    def test_override_k_and_window(self, make_payment):
        hist = [make_payment(1000, at=T0 - timedelta(minutes=m), payer="X") for m in (2, 25)]
        p = make_payment(at=T0, payer="X")
        assert r3_burst_from_payer(p, [h for h in hist], settings_for({"payer_max_payments": 1})).fired is True
        assert r3_burst_from_payer(p, hist, settings_for({"payer_max_payments": 2})).fired is False
        assert r3_burst_from_payer(p, hist, settings_for({"payer_max_payments": 2, "payer_window_minutes": 30})).fired is True


# ---------------------------------------------------------------- R4 odd hours
class TestR4:
    @pytest.mark.parametrize("h,m,fired", [
        (23, 0, True), (22, 59, False), (0, 0, True), (2, 30, True), (4, 59, True), (5, 0, False), (12, 0, False),
    ])
    def test_boundaries_local_time(self, make_payment, h, m, fired):
        r = r4_odd_hours(make_payment(at=local(2026, 12, 1, h, m)), S)
        assert r.fired is fired and r.weight == "LOW"

    def test_uses_kampala_time_not_utc(self, make_payment):
        at_utc = local(2026, 12, 1, 23, 0).astimezone(timezone.utc)      # 20:00 UTC
        r = r4_odd_hours(make_payment(at=at_utc), S)
        assert r.fired is True and "23:00" in r.reason

    def test_override_window(self, make_payment):
        s = settings_for({"odd_hours_start": "22:00", "odd_hours_end": "06:00"})
        assert r4_odd_hours(make_payment(at=local(2026, 12, 1, 22, 0)), s).fired is True
        assert r4_odd_hours(make_payment(at=local(2026, 12, 1, 5, 30)), s).fired is True
        s2 = settings_for({"odd_hours_start": "01:00", "odd_hours_end": "04:00"})   # not wrapping
        assert r4_odd_hours(make_payment(at=local(2026, 12, 1, 0, 30)), s2).fired is False
        assert r4_odd_hours(make_payment(at=local(2026, 12, 1, 3, 59)), s2).fired is True


# ---------------------------------------------------------------- R5 small amount
class TestR5:
    @pytest.mark.parametrize("amount,fired", [(999.99, True), (1000, False), (1000.01, False), (0, True)])
    def test_boundary(self, make_payment, amount, fired):
        r = r5_small_amount(make_payment(amount), S)
        assert r.fired is fired and r.weight == "LOW"

    def test_override_limit(self, make_payment):
        assert r5_small_amount(make_payment(1500), settings_for({"small_amount_limit_ugx": 2000})).fired is True


def test_evaluate_returns_all_five_rules_with_reasons(make_payment):
    out = evaluate(make_payment(), [], S)
    assert [r.id for r in out] == ["R1", "R2", "R3", "R4", "R5"]
    assert all(r.reason for r in out)
    assert by_id(out)["R1"].fired is None


def test_naive_timestamp_rejected():
    from datetime import datetime
    from rules import Payment
    with pytest.raises(ValueError):
        Payment("shop", 100, datetime(2026, 12, 1, 12), "p")
