"""Tier logic combinations, settings validation and per-business overrides."""
import pytest

from conftest import local
from rules import HIGH_RISK, LEGITIMATE, REVIEW, RuleResult, evaluate, tier_for
from settings import DEFAULTS, settings_for, validate_overrides

W = DEFAULTS.rule_weights


def res(*fired_ids, not_evaluated=()):
    return [RuleResult(i, i, True if i in fired_ids else (None if i in not_evaluated else False), W[i], "")
            for i in ("R1", "R2", "R3", "R4", "R5")]


@pytest.mark.parametrize("fired,expected", [
    ((), LEGITIMATE),
    (("R4",), LEGITIMATE),                  # one LOW: still Legitimate (rule result is kept)
    (("R5",), LEGITIMATE),
    (("R4", "R5"), REVIEW),                 # two LOW
    (("R2",), REVIEW),                      # MEDIUM
    (("R3",), REVIEW),
    (("R2", "R3", "R4", "R5"), REVIEW),
    (("R1",), HIGH_RISK),                   # HIGH
    (("R1", "R4"), HIGH_RISK),
    (("R1", "R2", "R3", "R4", "R5"), HIGH_RISK),
])
def test_tier_combinations(fired, expected):
    assert tier_for(res(*fired)) == expected


def test_not_evaluated_counts_as_nothing():
    assert tier_for(res(not_evaluated=("R1",))) == LEGITIMATE
    assert tier_for(res("R4", not_evaluated=("R1",))) == LEGITIMATE


def test_single_low_rule_is_kept_in_results(make_payment):
    out = evaluate(make_payment(500, at=local(2026, 12, 1, 12)), [], DEFAULTS)
    assert tier_for(out) == LEGITIMATE
    assert [r.id for r in out if r.fired] == ["R5"]


def test_override_low_count_and_weights():
    s = settings_for({"low_rules_for_review": 1})
    assert tier_for(res("R4"), s) == REVIEW
    s2 = settings_for({"rule_weights": {"R4": "HIGH"}})
    assert s2.rule_weights == {**W, "R4": "HIGH"}
    from rules import r4_odd_hours, Payment
    p = Payment("shop", 5000, local(2026, 12, 1, 23, 30), "x")
    assert tier_for([r4_odd_hours(p, s2)], s2) == HIGH_RISK


def test_ml_does_not_change_tier_by_default():
    assert DEFAULTS.use_ml_in_tier is False
    assert tier_for(res(), DEFAULTS, ml_flagged=True) == LEGITIMATE
    assert tier_for(res("R4"), DEFAULTS, ml_flagged=True) == LEGITIMATE


def test_ml_counts_only_when_switched_on():
    s = settings_for({"use_ml_in_tier": True})          # ML flag counts as one LOW
    assert tier_for(res("R4"), s, ml_flagged=True) == REVIEW
    assert tier_for(res("R4"), s, ml_flagged=False) == LEGITIMATE
    assert tier_for(res(), settings_for({"use_ml_in_tier": True, "ml_weight": "HIGH"}), ml_flagged=True) == HIGH_RISK


@pytest.mark.parametrize("bad", [
    {"nope": 1}, {"burst_min_payments": -1}, {"burst_min_payments": 2.5}, {"odd_hours_start": "25:00"},
    {"odd_hours_end": "abc"}, {"rule_weights": {"R1": "EXTREME"}}, {"rule_weights": {"R9": "LOW"}},
    {"use_ml_in_tier": "yes"}, {"burst_window_minutes": 0}, {"timezone": "Mars/Base"}, {"ml_weight": "x"},
])
def test_invalid_overrides_rejected(bad):
    with pytest.raises(ValueError):
        validate_overrides(bad)


def test_overrides_do_not_change_defaults():
    s = settings_for({"small_amount_limit_ugx": 5000})
    assert s.small_amount_limit_ugx == 5000 and DEFAULTS.small_amount_limit_ugx == 1000


def test_per_business_overrides_from_store(store, make_payment):
    from monitor import business_settings, record_payment
    store.save_overrides("strict", {"small_amount_limit_ugx": 50000, "low_rules_for_review": 1})
    assert business_settings(store, "strict").small_amount_limit_ugx == 50000
    assert business_settings(store, "relaxed").small_amount_limit_ugx == 1000
    a = record_payment(store, make_payment(20000, business="strict"), scorer=None)
    b = record_payment(store, make_payment(20000, business="relaxed"), scorer=None)
    assert a["tier"] == REVIEW and b["tier"] == LEGITIMATE
