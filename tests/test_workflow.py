"""Recording, the experimental model signal, confirmation checks, outcomes and export."""
import csv
import io
from datetime import timedelta

import pytest

from conftest import EAT, local
from monitor import export_outcomes_csv, import_csv, record_payment
from storage import OUTCOME_FRAUD, OUTCOME_GENUINE, STATUS_CLOSED, STATUS_NOT_FLAGGED, STATUS_PENDING, Store
from verification import (FAILED, NOT_EVALUATED, PASSED, UNAVAILABLE, ProviderLookup, StubProviderGateway,
                          check_and_store, set_outcome)


@pytest.fixture(scope="module")
def scorer():
    from fraud_service import FraudScorer
    return FraudScorer()


def test_flagged_payment_is_pending_confirmation(store, make_payment):
    r = record_payment(store, make_payment(20000, balance_before=0, balance_after=15000), scorer=None)
    assert r["tier"] == "High risk" and r["status"] == STATUS_PENDING
    legit = record_payment(store, make_payment(20000, at=local(2026, 12, 2), balance_before=0, balance_after=20000),
                           scorer=None)
    assert legit["tier"] == "Legitimate" and legit["status"] == STATUS_NOT_FLAGGED


def test_ml_signal_stored_but_does_not_change_tier(store, make_payment, scorer):
    # A small daytime payment from a new payer: the experimental tree flags it (p >= 0.5),
    # rules give only one LOW (R5) -> tier stays Legitimate.
    r = record_payment(store, make_payment(800, at=local(2026, 12, 1, 14)), scorer=scorer)
    assert r["ml"]["label"] == "experimental model" and r["ml"]["flagged"] is True
    assert r["tier"] == "Legitimate"
    row = store.list_flags(payment_id=r["payment_id"])[0]
    assert row["ml_probability"] == pytest.approx(r["ml"]["probability"])
    assert row["features"]["payer_is_new"] == 1 and row["ml_reasons"]


def test_scorer_uses_unmodified_model_and_earlier_hours_only(scorer, make_payment):
    assert scorer.model.tree_.threshold[0] == pytest.approx(77825.96484375)
    p = make_payment(5000, at=local(2026, 12, 1, 10, 30), payer="X")
    hist = [make_payment(1000, at=local(2026, 12, 1, 8, 0), payer="X"),
            make_payment(3000, at=local(2026, 12, 1, 9, 10), payer="Y"),
            make_payment(9999, at=local(2026, 12, 1, 10, 5), payer="X"),     # same hour: not "earlier"
            make_payment(9999, at=local(2026, 12, 1, 11, 0), payer="X")]     # later
    f = scorer.features_for(p, hist, EAT)
    assert f == {"amount": 5000.0, "hour": 10, "pair_prior_n": 1, "payer_is_new": 0, "amt_vs_payer_avg": 5.0,
                 "hours_since_payer": 2, "rec_prev_hour_txns": 1, "amt_vs_rec_avg": 2.5}


def test_checks_with_stub_provider(store, make_payment):
    record_payment(store, make_payment(20000, at=local(2026, 11, 30), reference="REF1"), scorer=None)
    r = record_payment(store, make_payment(20000, reference="REF1", expected_amount=25000,
                                           balance_before=0, balance_after=20000), scorer=None)
    checks = {c["id"]: c for c in check_and_store(r["flag_id"], store)}
    assert checks["provider_record"]["status"] == UNAVAILABLE and checks["provider_record"]["is_stub"] is True
    assert "STUB" in checks["provider_record"]["detail"]
    assert checks["reference_unused"]["status"] == FAILED
    assert checks["amount_matches_order"]["status"] == FAILED
    assert checks["float_reconciled"]["status"] == PASSED
    assert store.get_flag(r["flag_id"])["checks"] == list(checks.values())


def test_checks_not_evaluated_when_data_missing(store, make_payment):
    r = record_payment(store, make_payment(500), scorer=None)
    checks = {c["id"]: c["status"] for c in check_and_store(r["flag_id"], store)}
    assert checks == {"provider_record": UNAVAILABLE, "reference_unused": NOT_EVALUATED,
                      "amount_matches_order": NOT_EVALUATED, "float_reconciled": NOT_EVALUATED}


def test_real_gateway_can_be_plugged_in(store, make_payment):
    class FakeGateway:
        is_stub = False

        def find_transaction(self, payment):
            return ProviderLookup("found", "found", amount=payment.amount)
    r = record_payment(store, make_payment(500), scorer=None)
    assert check_and_store(r["flag_id"], store, FakeGateway())[0]["status"] == PASSED


@pytest.mark.parametrize("evidence", [[], ["sms"], ["screenshot"], ["sms", "screenshot"]])
def test_sms_or_screenshot_alone_never_confirms_genuine(store, make_payment, evidence):
    r = record_payment(store, make_payment(500, at=local(2026, 12, 1, 23, 30)), scorer=None)
    with pytest.raises(ValueError):
        set_outcome(r["flag_id"], store, OUTCOME_GENUINE, "Owner", evidence)
    assert store.get_flag(r["flag_id"])["status"] == STATUS_PENDING


def test_outcomes_recorded_with_audit_log(store, make_payment):
    r = record_payment(store, make_payment(500, at=local(2026, 12, 1, 23, 30)), scorer=None)
    f = set_outcome(r["flag_id"], store, OUTCOME_GENUINE, "Owner", ["sms", "provider_statement"], "on statement")
    assert f["status"] == STATUS_CLOSED and f["outcome"] == OUTCOME_GENUINE and f["confirmed_by"] == "Owner"
    assert f["evidence"] == ["sms", "provider_statement"] and f["outcome_note"] == "on statement"
    f2 = set_outcome(r["flag_id"], store, OUTCOME_FRAUD, "Owner", ["sms"], "reversed later")   # fraud needs no strong evidence
    assert f2["outcome"] == OUTCOME_FRAUD
    assert [e["event"] for e in store.events(r["flag_id"])] == ["assessed", "outcome_set", "outcome_set"]


@pytest.mark.parametrize("outcome,by", [("Fraud!", "Owner"), (OUTCOME_FRAUD, ""), (OUTCOME_FRAUD, "  ")])
def test_outcome_validation(store, make_payment, outcome, by):
    r = record_payment(store, make_payment(500, at=local(2026, 12, 1, 23, 30)), scorer=None)
    with pytest.raises(ValueError):
        set_outcome(r["flag_id"], store, outcome, by, ["provider_statement"])


def test_unflagged_payment_cannot_be_confirmed(store, make_payment):
    r = record_payment(store, make_payment(20000), scorer=None)
    with pytest.raises(ValueError):
        set_outcome(r["flag_id"], store, OUTCOME_FRAUD, "Owner", ["provider_statement"])


def test_store_has_no_delete_operations():
    assert not [n for n in dir(Store) if "delete" in n.lower() or "remove" in n.lower() or "drop" in n.lower()]


def test_export_contains_only_confirmed_outcomes_with_features(store, make_payment, scorer):
    a = record_payment(store, make_payment(500, at=local(2026, 12, 1, 23, 30), payer="A"), scorer=scorer)
    b = record_payment(store, make_payment(700, at=local(2026, 12, 1, 23, 40), payer="B"), scorer=scorer)
    record_payment(store, make_payment(800, at=local(2026, 12, 1, 23, 50), payer="C"), scorer=scorer)   # stays pending
    set_outcome(a["flag_id"], store, OUTCOME_FRAUD, "Owner", ["provider_statement"])
    set_outcome(b["flag_id"], store, OUTCOME_GENUINE, "Owner", ["float_reconciled"])
    rows = list(csv.DictReader(io.StringIO(export_outcomes_csv(store, "shop"))))
    assert [(r["payer_id"], r["is_fraud"]) for r in rows] == [("A", "1"), ("B", "0")]
    assert rows[0]["rules_fired"] == "R4;R5" and rows[0]["payer_is_new"] == "1" and rows[0]["amount"] == "500.0"


def test_import_csv_oldest_first_and_errors(store):
    text = ("time,amount,payer,reference,balance_before,balance_after\n"
            "2026-12-01 10:09,1000,X,R3,,\n"
            "2026-12-01 10:00,1000,X,R1,0,1000\n"
            "2026-12-01 10:05,1000,X,R2,,\n"
            "2026-12-01 10:07,1000,X,R4,,\n"
            "bad-date,1000,X,R5,,\n"
            "2026-12-01 10:08,-5,X,R6,,\n")
    out = import_csv(store, text, "shop", scorer=None)
    assert out["imported"] == 4 and out["skipped"] == 2
    rows = sorted(store.list_flags(business_id="shop"), key=lambda r: r["timestamp"])
    r3 = {x["id"]: x for x in rows[-1]["rules"]}["R3"]
    assert rows[-1]["reference"] == "R3" and r3["fired"] is True       # 4th payment from X in 10 min
    assert rows[0]["timestamp"].startswith("2026-12-01T07:00")          # 10:00 Kampala = 07:00 UTC


def test_import_requires_columns(store):
    with pytest.raises(ValueError, match="payer_id"):
        import_csv(store, "time,amount\n2026-12-01 10:00,5\n", "shop", scorer=None)
