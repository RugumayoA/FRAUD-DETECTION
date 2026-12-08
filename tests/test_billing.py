"""Plans, limits and counting, trial expiry, read-only downgrade, feature gating, stub payments."""
import io
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

import billing
from billing import (ACTIVE, EXPIRED, PAST_DUE, TRIALING, CallbackRejected, LimitReached, ReadOnlyAccess,
                     StubPaymentProvider, UpgradeRequired, get_entitlements, handle_callback, load_config,
                     release_transactions, require_feature, reserve_transactions, start_checkout)
from conftest import local
from monitor import import_csv, record_payment
from storage import OUTCOME_FRAUD, STATUS_CLOSED

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)
SECRET = "test-secret"


@pytest.fixture
def cfg():
    return load_config()


def with_limits(cfg, **limits):
    """Config copy with smaller monthly limits, e.g. with_limits(cfg, starter=3, business=5)."""
    return replace(cfg, plans={k: replace(p, transactions_per_month=limits.get(k, p.transactions_per_month))
                               for k, p in cfg.plans.items()})


def callback(store, provider, row, status="successful", amount=None, now=T0, cfg=None, sign=True):
    body = json.dumps({"provider_ref": row["provider_ref"], "status": status,
                       "amount_ugx": row["amount_ugx"] if amount is None else amount}).encode()
    headers = {"X-Stub-Signature": provider.sign(body)} if sign else {}
    return handle_callback(store, provider, headers, body, now=now, cfg=cfg)


def pay(store, business, plan, now, cfg, provider=None):
    provider = provider or StubPaymentProvider(SECRET)
    row = start_checkout(store, provider, business, plan, "0772123456", "MTN MoMo", now=now, cfg=cfg)
    return callback(store, provider, row, now=now, cfg=cfg)


# ---------------------------------------------------------------- config
def test_config_matches_the_plan_table(cfg):
    s, b, e = cfg.plan("starter"), cfg.plan("business"), cfg.plan("enterprise")
    assert (s.price_ugx, s.transactions_per_month, s.max_users) == (30000, 5000, 1)
    assert (b.price_ugx, b.transactions_per_month, b.max_users, b.recommended) == (250000, 50000, 10, True)
    assert e.contact_sales and e.transactions_per_month is None and e.max_users is None and "training" in e.note
    assert cfg.trial_plan == "business" and cfg.trial_days == 30 and cfg.lapsed_plan == "starter"
    assert cfg.trial_warning_days == 5 and cfg.usage_warning_percent == 80


def test_starter_values_are_marked_placeholder_in_config():
    text = open(billing.CONFIG_PATH, encoding="utf-8").read()
    for line in ("price_ugx = 30000", "transactions_per_month = 5000"):
        assert "PLACEHOLDER" in next(l for l in text.splitlines() if l.strip().startswith(line))


@pytest.mark.parametrize("bad,match", [
    ('price_ugx = -5', "price_ugx"), ('price_ugx = "free"', "price_ugx"),
    ('transactions_per_month = 0', "transactions_per_month"), ('features = ["teleport"]', "unknown feature"),
])
def test_bad_config_is_rejected(tmp_path, bad, match):
    text = open(billing.CONFIG_PATH, encoding="utf-8").read()
    key = bad.split(" =")[0]
    lines = text.splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("[plans.starter]"))
    j = next(n for n in range(i, len(lines)) if lines[n].startswith(key + " "))
    lines[j] = bad
    p = tmp_path / "plans.toml"
    p.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_config(p)


def test_ugx_formatting():
    assert billing.ugx(250000) == "UGX 250,000" and billing.ugx(30000) == "UGX 30,000"


# ---------------------------------------------------------------- trial
def test_new_organisation_gets_business_trial(store, cfg):
    preview = get_entitlements(store, "shop", T0, cfg, create=False)
    assert not preview.exists and store.get_subscription("shop") is None        # looking stores nothing
    ent = get_entitlements(store, "shop", T0, cfg)
    assert ent.exists and ent.status == TRIALING and ent.plan.id == "business" and ent.trial_days_left == 30
    assert ent.has("csv_import") and ent.limit == 50000 and ent.can_record


def test_trial_days_left_and_warning(store, cfg):
    get_entitlements(store, "shop", T0, cfg)
    assert get_entitlements(store, "shop", T0 + 20 * DAY, cfg).to_dict()["trial_warning"] is False
    late = get_entitlements(store, "shop", T0 + 26 * DAY, cfg)
    assert late.trial_days_left == 4 and late.to_dict()["trial_warning"] is True


def test_trial_expiry_downgrades_to_read_only_starter(store, cfg):
    get_entitlements(store, "shop", T0, cfg)
    assert get_entitlements(store, "shop", T0 + 30 * DAY - timedelta(seconds=1), cfg).status == TRIALING
    ent = get_entitlements(store, "shop", T0 + 30 * DAY, cfg)
    assert ent.status == EXPIRED and ent.read_only and ent.effective_plan.id == "starter"
    assert not ent.has("csv_import") and ent.has("review") and not ent.can_record
    with pytest.raises(ReadOnlyAccess, match="still view your payments and confirm"):
        reserve_transactions(store, "shop", 1, now=T0 + 31 * DAY, cfg=cfg)


# ---------------------------------------------------------------- limits and counting
def test_counting_and_limit(store, cfg):
    small = with_limits(cfg, business=3)
    for _ in range(3):
        reserve_transactions(store, "shop", 1, now=T0, cfg=small)
    ent = get_entitlements(store, "shop", T0, small)
    assert ent.used == 3 and ent.remaining == 0 and ent.usage_level == "limit" and not ent.can_record
    with pytest.raises(LimitReached, match="used all 3 transactions"):
        reserve_transactions(store, "shop", 1, now=T0, cfg=small)
    assert get_entitlements(store, "shop", T0, small).used == 3


def test_batch_over_remaining_counts_nothing(store, cfg):
    small = with_limits(cfg, business=5)
    reserve_transactions(store, "shop", 3, now=T0, cfg=small)
    with pytest.raises(LimitReached, match="only 2 of your 5"):
        reserve_transactions(store, "shop", 3, now=T0, cfg=small)
    assert get_entitlements(store, "shop", T0, small).used == 3


def test_release_gives_reservation_back(store, cfg):
    ent = reserve_transactions(store, "shop", 2, now=T0, cfg=cfg)
    release_transactions(store, ent, 2)
    assert get_entitlements(store, "shop", T0, cfg).used == 0


def test_usage_warning_at_80_percent(store, cfg):
    small = with_limits(cfg, business=10)
    reserve_transactions(store, "shop", 7, now=T0, cfg=small)
    assert get_entitlements(store, "shop", T0, small).usage_level == "ok"
    reserve_transactions(store, "shop", 1, now=T0, cfg=small)
    assert get_entitlements(store, "shop", T0, small).usage_level == "warning"


def test_usage_resets_each_period(store, cfg):
    pay(store, "shop", "starter", T0, cfg)                      # active Starter, period starts T0
    reserve_transactions(store, "shop", 10, now=T0, cfg=cfg)
    pay(store, "shop", "starter", T0 + 5 * DAY, cfg)            # renewal: paid for 60 days
    ent = get_entitlements(store, "shop", T0 + 31 * DAY, cfg)
    assert ent.status == ACTIVE and ent.used == 0 and ent.period_start == T0 + 30 * DAY


def test_enterprise_is_unlimited(store, cfg):
    billing.activate_enterprise(store, "sacco", 365, now=T0, cfg=cfg)
    ent = reserve_transactions(store, "sacco", 10**6, now=T0, cfg=cfg)
    assert ent.limit is None and get_entitlements(store, "sacco", T0, cfg).usage_level == "ok"


def test_record_and_import_count_and_block(store, cfg, make_payment):
    small = with_limits(cfg, business=3)
    text = "time,amount,payer\n2026-12-01 10:00,500,A\n2026-12-01 10:05,600,B\n2026-12-01 10:10,700,C\n"
    hook = lambda n: reserve_transactions(store, "shop", n, feature="csv_import", now=T0, cfg=small)  # noqa: E731
    reserve_transactions(store, "shop", 1, now=T0, cfg=small)
    record_payment(store, make_payment(1000), scorer=None)
    with pytest.raises(LimitReached):
        import_csv(store, text, "shop", scorer=None, before_record=hook)
    assert len(store.list_flags(business_id="shop")) == 1                       # nothing from the file
    import_csv(store, text.rsplit("\n", 2)[0] + "\n", "shop", scorer=None, before_record=hook)   # 2 rows fit
    assert len(store.list_flags(business_id="shop")) == 3


# ---------------------------------------------------------------- feature gating
EXPECTED = {
    "starter": {"rules", "review", "sms_fill", "manual_entry"},
    "business": {"rules", "review", "sms_fill", "manual_entry", "csv_import", "csv_export", "analytics",
                 "custom_thresholds"},
    "enterprise": {"rules", "review", "sms_fill", "manual_entry", "csv_import", "csv_export", "analytics",
                   "custom_thresholds", "advanced_analytics", "priority_support"},
}


@pytest.mark.parametrize("plan_id", list(EXPECTED))
def test_feature_gating_per_plan(store, cfg, plan_id):
    if plan_id == "enterprise":
        billing.activate_enterprise(store, "org", 30, now=T0, cfg=cfg)
    else:
        pay(store, "org", plan_id, T0, cfg)
    ent = get_entitlements(store, "org", T0 + DAY, cfg)
    assert ent.plan.id == plan_id
    for f in cfg.features:
        if f in EXPECTED[plan_id]:
            require_feature(ent, f)
        else:
            with pytest.raises(UpgradeRequired) as e:
                require_feature(ent, f)
            assert e.value.required_plan.order > cfg.plan(plan_id).order
            assert "is available on" in e.value.message


def test_import_on_starter_names_business(store, cfg):
    pay(store, "org", "starter", T0, cfg)
    with pytest.raises(UpgradeRequired, match="Import CSV is available on Business"):
        reserve_transactions(store, "org", 1, feature="csv_import", now=T0, cfg=cfg)


# ---------------------------------------------------------------- stub payment flow
def test_checkout_is_pending_and_changes_nothing(store, cfg):
    provider = StubPaymentProvider(SECRET)
    row = start_checkout(store, provider, "shop", "starter", "0772 123 456", "MTN MoMo", now=T0, cfg=cfg)
    assert row["status"] == "pending" and row["amount_ugx"] == 30000 and row["provider_ref"].startswith("STUB-")
    assert "STUB" in row["detail"]
    ent = get_entitlements(store, "shop", T0, cfg)
    assert ent.status == TRIALING and ent.plan.id == "business"


@pytest.mark.parametrize("plan,phone,network", [
    ("enterprise", "0772123456", "MTN MoMo"), ("nope", "0772123456", "MTN MoMo"),
    ("starter", "12", "MTN MoMo"), ("starter", "0772123456", "Bank"),
])
def test_checkout_validation(store, cfg, plan, phone, network):
    with pytest.raises(ValueError):
        start_checkout(store, StubPaymentProvider(SECRET), "shop", plan, phone, network, now=T0, cfg=cfg)


def test_stub_refuses_all_callbacks_without_secret(store, cfg):
    provider = StubPaymentProvider("")
    row = start_checkout(store, provider, "shop", "starter", "0772123456", "MTN MoMo", now=T0, cfg=cfg)
    with pytest.raises(CallbackRejected, match="no BILLING_STUB_CALLBACK_SECRET"):
        handle_callback(store, provider, {}, json.dumps({"provider_ref": row["provider_ref"], "status": "successful",
                                                         "amount_ugx": 30000}).encode(), now=T0, cfg=cfg)
    assert store.billing_payment(row["id"])["status"] == "pending"


def test_unsigned_or_forged_callback_is_rejected(store, cfg):
    provider = StubPaymentProvider(SECRET)
    row = start_checkout(store, provider, "shop", "starter", "0772123456", "MTN MoMo", now=T0, cfg=cfg)
    with pytest.raises(CallbackRejected):
        callback(store, provider, row, cfg=cfg, sign=False)
    forged = StubPaymentProvider("attacker")
    body = json.dumps({"provider_ref": row["provider_ref"], "status": "successful", "amount_ugx": 30000}).encode()
    with pytest.raises(CallbackRejected):
        handle_callback(store, provider, {"X-Stub-Signature": forged.sign(body)}, body, now=T0, cfg=cfg)
    assert get_entitlements(store, "shop", T0, cfg).plan.id == "business"


def test_confirmed_callback_activates_once(store, cfg):
    provider = StubPaymentProvider(SECRET)
    row = start_checkout(store, provider, "shop", "starter", "0772123456", "MTN MoMo", now=T0, cfg=cfg)
    done = callback(store, provider, row, cfg=cfg)
    assert done["status"] == "confirmed" and done["covers_from"] and done["covers_to"]
    ent = get_entitlements(store, "shop", T0, cfg)
    assert ent.status == ACTIVE and ent.plan.id == "starter" and ent.paid_until == T0 + 30 * DAY
    callback(store, provider, row, cfg=cfg)                                    # provider retries the webhook
    assert get_entitlements(store, "shop", T0, cfg).paid_until == T0 + 30 * DAY


def test_failed_or_wrong_amount_does_not_activate(store, cfg):
    provider = StubPaymentProvider(SECRET)
    a = start_checkout(store, provider, "shop", "starter", "0772123456", "MTN MoMo", now=T0, cfg=cfg)
    b = start_checkout(store, provider, "shop", "starter", "0772123456", "MTN MoMo", now=T0, cfg=cfg)
    assert callback(store, provider, a, status="failed", cfg=cfg)["status"] == "failed"
    assert callback(store, provider, b, amount=100, cfg=cfg)["status"] == "failed"
    assert get_entitlements(store, "shop", T0, cfg).plan.id == "business"


def test_unknown_reference(store, cfg):
    provider = StubPaymentProvider(SECRET)
    with pytest.raises(LookupError):
        callback(store, provider, {"provider_ref": "STUB-NOPE", "amount_ugx": 1}, cfg=cfg)


def test_paying_during_trial_keeps_trial_days(store, cfg):
    get_entitlements(store, "shop", T0, cfg)
    pay(store, "shop", "business", T0 + 10 * DAY, cfg)
    ent = get_entitlements(store, "shop", T0 + 10 * DAY, cfg)
    assert ent.status == ACTIVE and ent.paid_until == T0 + 60 * DAY


def test_renewal_extends_from_paid_until(store, cfg):
    pay(store, "shop", "business", T0, cfg)                                     # trial plan bought on day 0
    pay(store, "shop", "business", T0 + 50 * DAY, cfg)
    assert get_entitlements(store, "shop", T0 + 50 * DAY, cfg).paid_until == T0 + 90 * DAY


def test_lapse_goes_past_due_then_expired_and_payment_restores(store, cfg):
    pay(store, "shop", "starter", T0, cfg)
    assert get_entitlements(store, "shop", T0 + 31 * DAY, cfg).status == PAST_DUE
    assert get_entitlements(store, "shop", T0 + 31 * DAY, cfg).can_record                # grace: still works
    assert get_entitlements(store, "shop", T0 + 33 * DAY, cfg).status == EXPIRED
    pay(store, "shop", "business", T0 + 40 * DAY, cfg)
    ent = get_entitlements(store, "shop", T0 + 40 * DAY, cfg)
    assert ent.status == ACTIVE and ent.plan.id == "business" and ent.paid_until == T0 + 70 * DAY


# ---------------------------------------------------------------- enquiries
def test_enterprise_enquiry_validation(store):
    ok = {"name": "Amina", "organisation": "Kampala SACCO", "phone": "0772123456", "email": "a@sacco.ug",
          "expected_monthly_volume": "120,000"}
    assert billing.submit_enquiry(store, "sacco", ok) > 0
    for bad in ({**ok, "email": "nope"}, {**ok, "name": ""}, {**ok, "expected_monthly_volume": "lots"}):
        with pytest.raises(ValueError):
            billing.submit_enquiry(store, "sacco", bad)


# ---------------------------------------------------------------- through the API
@pytest.fixture
def api(tmp_path, monkeypatch):
    import app as app_module
    from storage import Store
    st = Store(tmp_path / "api.db")
    monkeypatch.setattr(app_module, "STORE", st)
    monkeypatch.setattr(app_module, "PAYMENTS", StubPaymentProvider(SECRET))
    clock = {"now": datetime.now(timezone.utc)}
    monkeypatch.setattr(billing, "utcnow", lambda: clock["now"])
    app_module.app.config["TESTING"] = True
    c = app_module.app.test_client()
    c.clock, c.store, c.module, c.monkeypatch = clock, st, app_module, monkeypatch
    return c


def _flagged_payment(api, biz="shop"):
    r = api.post("/api/payments", json={"business": biz, "amount": 500, "payer_id": "0772000001",
                                        "timestamp": "2026-12-01 23:30", "balance_before": 1000, "balance_after": 1400})
    assert r.status_code == 201
    return r.get_json()


def test_api_lapsed_trial_is_read_only_but_review_still_works(api):
    p = _flagged_payment(api)
    api.clock["now"] += 31 * DAY
    b = api.get("/api/billing?business=shop").get_json()
    assert b["status"] == "expired" and b["read_only"] and b["effective_plan"]["id"] == "starter"
    # records stay visible
    assert len(api.get("/api/payments?business=shop").get_json()["payments"]) == 1
    assert api.get(f"/api/payments/{p['id']}").status_code == 200
    # flags can still be checked and confirmed
    assert api.post(f"/api/flags/{p['flag_id']}/checks").status_code == 200
    r = api.post(f"/api/flags/{p['flag_id']}/outcome",
                 json={"outcome": OUTCOME_FRAUD, "confirmed_by": "Owner", "evidence": ["float_reconciled"]})
    assert r.status_code == 200 and r.get_json()["status"] == STATUS_CLOSED
    # new payments are blocked with a clear message
    r = api.post("/api/payments", json={"business": "shop", "amount": 100, "payer_id": "x"})
    assert r.status_code == 402 and r.get_json()["code"] == "read_only" and "confirm" in r.get_json()["error"]
    data = {"business": "shop", "file": (io.BytesIO(b"time,amount,payer\n2026-12-01 10:00,500,X\n"), "p.csv")}
    assert api.post("/api/payments/import", data=data, content_type="multipart/form-data").status_code == 402
    # Business-only features are locked; resetting thresholds is still allowed
    assert api.get("/api/export/outcomes.csv?business=shop").status_code == 402
    assert api.put("/api/settings", json={"business": "shop", "overrides": {"burst_min_payments": 9}}).status_code == 402
    assert api.put("/api/settings", json={"business": "shop", "overrides": {}}).status_code == 200
    assert api.get("/api/summary?business=shop").get_json()["payments"] == 1          # nothing deleted


def test_api_over_limit_blocks_recording_not_review(api, cfg):
    api.monkeypatch.setattr(billing, "config", lambda: with_limits(cfg, business=1))
    p = _flagged_payment(api)
    r = api.post("/api/payments", json={"business": "shop", "amount": 100, "payer_id": "x"})
    j = r.get_json()
    assert r.status_code == 402 and j["code"] == "limit_reached" and j["upgrade_url"]
    assert "used all 1 transactions" in j["error"]
    assert api.post(f"/api/flags/{p['flag_id']}/outcome", json={
        "outcome": OUTCOME_FRAUD, "confirmed_by": "Owner", "evidence": ["provider_statement"]}).status_code == 200
    assert api.get("/api/billing?business=shop").get_json()["transactions_used_this_period"] == 1


def test_api_bad_payment_does_not_use_allowance(api):
    assert api.post("/api/payments", json={"business": "shop", "amount": -1, "payer_id": "x"}).status_code == 400
    assert api.get("/api/billing?business=shop").get_json()["transactions_used_this_period"] == 0


def test_api_starter_gates_import_with_upgrade_message(api):
    api.post("/api/billing/trial", json={"business": "shop"})
    row = api.post("/api/billing/checkout", json={"business": "shop", "plan": "starter", "phone": "0772123456",
                                                  "network": "Airtel Money"}).get_json()["payment"]
    stored = api.store.billing_payment(row["id"])
    body = json.dumps({"provider_ref": stored["provider_ref"], "status": "successful", "amount_ugx": 30000}).encode()
    sig = api.module.PAYMENTS.sign(body)
    assert api.post("/api/billing/callback/stub", data=body, headers={"X-Stub-Signature": sig}).status_code == 200
    data = {"business": "shop", "file": (io.BytesIO(b"time,amount,payer\n2026-12-01 10:00,500,X\n"), "p.csv")}
    r = api.post("/api/payments/import", data=data, content_type="multipart/form-data")
    assert r.status_code == 402 and r.get_json()["code"] == "upgrade_required"
    assert r.get_json()["required_plan_name"] == "Business"


def test_api_billing_endpoints(api):
    assert api.get("/pricing").status_code == 302
    plans = api.get("/api/plans").get_json()
    assert [p["id"] for p in plans["plans"]] == ["starter", "business", "enterprise"]
    j = api.get("/api/billing?business=newco").get_json()
    assert j["exists"] is False and api.store.get_subscription("newco") is None
    assert api.post("/api/billing/trial", json={"business": "newco"}).status_code == 201
    assert api.post("/api/billing/trial", json={"business": "newco"}).status_code == 409   # one trial only
    r = api.post("/api/billing/checkout", json={"business": "newco", "plan": "business", "phone": "0772123456",
                                                "network": "MTN MoMo"})
    assert r.status_code == 201 and r.get_json()["provider_is_stub"] and r.get_json()["payment"]["phone"] == "•••456"
    hist = api.get("/api/billing?business=newco").get_json()["history"]
    assert hist[0]["status"] == "pending" and hist[0]["phone"] == "•••456"
    assert api.post("/api/billing/checkout", json={"business": "newco", "plan": "enterprise", "phone": "0772123456",
                                                   "network": "MTN MoMo"}).status_code == 400
    assert api.post("/api/billing/callback/stub", data=b"{}").status_code == 401
    assert api.post("/api/billing/callback/mtn", data=b"{}").status_code == 404
    assert api.post("/api/billing/contact", json={"business": "newco", "name": "A", "organisation": "B",
                                                  "phone": "0772123456", "email": "a@b.ug",
                                                  "expected_monthly_volume": 100000}).status_code == 201
    assert api.get("/api/health").get_json()["billing_provider"] == "stub"
