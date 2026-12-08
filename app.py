"""Flask backend for the Mobile Money Fraud Monitor.

Rules (rules.py) FLAG payments; the owner CONFIRMS the outcome (verification.py).
The saved Decision Tree (fraud_service.py) is stored alongside as an "experimental
model" signal and does not change the tier unless use_ml_in_tier is switched on.

Run:
    pip install -r requirements.txt
    python app.py              # then open http://127.0.0.1:5000
    python seed_demo.py        # optional: load MoMTSim demo payments

API (all JSON unless noted; `business` defaults to "default")
    GET  /api/health
    GET  /api/settings?business=            defaults, overrides and effective settings
    PUT  /api/settings                      {"business": .., "overrides": {...}}
    POST /api/payments                      record + assess one payment
    POST /api/payments/import               multipart CSV file -> assess each row, oldest first
    GET  /api/payments?business=&tier=&status=&from=&to=&flagged=1
    GET  /api/payments/<payment_id>         payment, assessment, checks, audit log
    POST /api/flags/<flag_id>/checks        run confirmation checks (provider check is a STUB)
    POST /api/flags/<flag_id>/outcome       {"outcome", "confirmed_by", "evidence": [...], "note"}
    GET  /api/summary?business=
    GET  /api/export/outcomes.csv?business= confirmed outcomes + features (training labels)
    POST /api/parse-sms                     {"text"} -> fields to pre-fill the Record form (stores nothing)
    POST /api/predict                       experimental model only, 8 features in

Plans and billing (billing.py; prices, limits and features in plans.toml)
    GET  /pricing                           -> /#pricing (public pricing page)
    GET  /api/plans                         plan catalogue from plans.toml (public)
    GET  /api/billing?business=             current plan, status, trial, usage, billing history
    POST /api/billing/trial                 {"business"} start the free trial (new organisation)
    POST /api/billing/checkout              {"business","plan","phone","network"} ask the provider to collect
    POST /api/billing/callback/<provider>   provider webhook: the ONLY thing that activates/renews a plan
    POST /api/billing/contact               Enterprise "Contact us" enquiry
Plan restrictions answer 402 with {"error", "code": upgrade_required | read_only | limit_reached,
"feature", "required_plan", "upgrade_url"}. Viewing payments, running checks and confirming
flags are never restricted.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, request, send_from_directory

import billing
from billing import CallbackRejected, PlanRestriction

from fraud_service import default_scorer
from monitor import business_settings, export_outcomes_csv, import_csv, parse_timestamp, record_payment, utc_day_bounds
from rules import Payment
from sms_parse import parse_sms
from settings import DEFAULTS, settings_for, validate_overrides
from storage import Store
from verification import EVIDENCE, OUTCOMES, StubProviderGateway, check_and_store, set_outcome

HERE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
STORE = Store()
GATEWAY = StubProviderGateway()     # STUB: replace with a real MTN MoMo / Airtel Money gateway
PAYMENTS = billing.StubPaymentProvider()   # STUB: subscription payment collection, see billing.py


def _business() -> str:
    b = (request.values.get("business") or (request.get_json(silent=True) or {}).get("business") or "default")
    return str(b).strip() or "default"


def _err(msg, code=400):
    return jsonify(error=str(msg)), code


@app.errorhandler(PlanRestriction)
def plan_restriction(e: PlanRestriction):
    return jsonify(e.to_dict()), 402


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/health")
def health():
    scorer = default_scorer()
    return jsonify(ok=True, db=STORE.path, provider_gateway="stub" if GATEWAY.is_stub else "live",
                   billing_provider="stub" if PAYMENTS.is_stub else PAYMENTS.name,
                   model=scorer.name if scorer else None, model_label="experimental model",
                   model_thresholds=scorer.thresholds if scorer else None,
                   evidence=EVIDENCE, outcomes=OUTCOMES, businesses=STORE.businesses())


# ------------------------------------------------------------------ settings
@app.get("/api/settings")
def get_settings():
    b = _business()
    overrides = STORE.get_overrides(b)
    return jsonify(business=b, defaults=DEFAULTS.to_dict(), overrides=overrides,
                   effective=settings_for(overrides).to_dict())


@app.put("/api/settings")
def put_settings():
    data = request.get_json(silent=True) or {}
    b = _business()
    if data.get("overrides"):           # resetting to the defaults is always allowed
        billing.require_feature(billing.get_entitlements(STORE, b), "custom_thresholds")
    try:
        overrides = validate_overrides(data.get("overrides") or {})
    except ValueError as e:
        return _err(e)
    # store only values that differ from the defaults
    defaults = DEFAULTS.to_dict()
    overrides = {k: v for k, v in overrides.items() if v != defaults[k]}
    STORE.save_overrides(b, overrides)
    return jsonify(business=b, overrides=overrides, effective=settings_for(overrides).to_dict())


# ------------------------------------------------------------------ payments
def _payment_from_json(data: dict, business: str) -> Payment:
    tz = business_settings(STORE, business).tz()
    num = lambda k: None if data.get(k) in (None, "") else float(data[k])  # noqa: E731
    amount = num("amount")
    if amount is None or amount < 0:
        raise ValueError("amount is required and must be 0 or more")
    payer = str(data.get("payer_id") or "").strip()
    if not payer:
        raise ValueError("payer_id is required")
    ts = data.get("timestamp")
    timestamp = parse_timestamp(ts, tz) if ts else datetime.now(tz)
    return Payment(business_id=business, amount=amount, timestamp=timestamp, payer_id=payer,
                   reference=(str(data.get("reference") or "").strip() or None),
                   provider=(str(data.get("provider") or "").strip() or None),
                   expected_amount=num("expected_amount"), balance_before=num("balance_before"),
                   balance_after=num("balance_after"))


@app.post("/api/payments")
def add_payment():
    data = request.get_json(silent=True) or {}
    b = _business()
    try:
        payment = _payment_from_json(data, b)
    except (ValueError, TypeError) as e:
        return _err(e)
    ent = billing.reserve_transactions(STORE, b, 1, feature="manual_entry")
    try:
        result = record_payment(STORE, payment, source="api")
    except Exception:
        billing.release_transactions(STORE, ent, 1)
        raise
    return jsonify(_with_payment(result["payment_id"])), 201


@app.post("/api/payments/import")
def import_payments():
    b = _business()
    ent = billing.get_entitlements(STORE, b)
    if ent.read_only or not ent.has("csv_import"):
        billing.reserve_transactions(STORE, b, 0, feature="csv_import")     # raises the right message
    f = request.files.get("file")
    if not f:
        return _err("upload a CSV file in the 'file' field")
    reserved: list = []

    def reserve(n: int) -> None:
        reserved.append((billing.reserve_transactions(STORE, b, n, feature="csv_import"), n))
    try:
        text = f.read().decode("utf-8-sig")
        return jsonify(import_csv(STORE, text, b, source=f"csv:{f.filename}", before_record=reserve))
    except (ValueError, UnicodeDecodeError) as e:
        return _err(e)
    except PlanRestriction:
        raise
    except Exception:
        for r, n in reserved:
            billing.release_transactions(STORE, r, n)
        raise


@app.get("/api/payments")
def list_payments():
    b = _business()
    tz = business_settings(STORE, b).tz()
    try:
        f, t = utc_day_bounds(request.args.get("from"), request.args.get("to"), tz)
    except ValueError:
        return _err("dates must be YYYY-MM-DD")
    rows = STORE.list_flags(business_id=b, tier=request.args.get("tier"), status=request.args.get("status"),
                            date_from=f, date_to=t, flagged_only=request.args.get("flagged") == "1",
                            limit=min(int(request.args.get("limit", 2000)), 10000))
    return jsonify(business=b, payments=rows)


def _with_payment(payment_id: int) -> dict | None:
    rows = STORE.list_flags(payment_id=payment_id)
    if not rows:
        return None
    row = rows[0]
    row["events"] = STORE.events(row["flag_id"])
    return row


@app.get("/api/payments/<int:payment_id>")
def get_payment(payment_id):
    row = _with_payment(payment_id)
    return jsonify(row) if row else _err("payment not found", 404)


# ------------------------------------------------------------------ confirmation
@app.post("/api/flags/<int:flag_id>/checks")
def run_checks(flag_id):
    flag = STORE.get_flag(flag_id)
    if not flag:
        return _err("flag not found", 404)
    checks = check_and_store(flag_id, STORE, GATEWAY, business_settings(STORE, flag["business_id"]))
    return jsonify(checks=checks, payment=_with_payment(flag["id"]))


@app.post("/api/flags/<int:flag_id>/outcome")
def outcome(flag_id):
    data = request.get_json(silent=True) or {}
    try:
        flag = set_outcome(flag_id, STORE, data.get("outcome"), data.get("confirmed_by"),
                           data.get("evidence") or [], data.get("note"))
    except LookupError as e:
        return _err(e, 404)
    except ValueError as e:
        return _err(e)
    return jsonify(_with_payment(flag["id"]))


# ------------------------------------------------------------------ reports
@app.get("/api/summary")
def summary():
    return jsonify(business=_business(), **STORE.summary(_business()))


@app.get("/api/export/outcomes.csv")
def export_outcomes():
    b = _business()
    billing.require_feature(billing.get_entitlements(STORE, b), "csv_export")
    return Response(export_outcomes_csv(STORE, b), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=confirmed_outcomes_{b}.csv"})


# ------------------------------------------------------------------ SMS helper
@app.post("/api/parse-sms")
def parse_sms_route():
    """Pre-fill only. Nothing is stored and an SMS never counts as proof of payment."""
    text = str((request.get_json(silent=True) or {}).get("text") or "")
    if len(text) > 2000:
        return _err("message is too long")
    return jsonify(parse_sms(text))


# ------------------------------------------------------------------ experimental model
@app.post("/api/predict")
def predict():
    scorer = default_scorer()
    if scorer is None:
        return _err("model file could not be loaded", 503)
    try:
        return jsonify(scorer.score(request.get_json(silent=True) or {}))
    except (ValueError, TypeError) as e:
        return _err(e)


# ------------------------------------------------------------------ plans and billing
@app.get("/pricing")
def pricing():
    return redirect("/#pricing")


@app.get("/api/plans")
def plans():
    return jsonify(billing.config().to_dict())


def _billing_view(b: str, create: bool = False) -> dict:
    ent = billing.get_entitlements(STORE, b, create=create)
    history = [{k: v for k, v in r.items() if k != "phone"} | {"phone": "•••" + r["phone"][-3:]}
               for r in STORE.billing_payments(b)]
    return {**ent.to_dict(), "history": history, "provider": PAYMENTS.name, "provider_is_stub": PAYMENTS.is_stub}


@app.get("/api/billing")
def billing_status():
    # Looking does not start a trial; the trial starts on first use or with POST /api/billing/trial.
    return jsonify(_billing_view(_business()))


@app.post("/api/billing/trial")
def start_trial():
    b = _business()
    if STORE.get_subscription(b) is not None:
        return _err(f'"{b}" already has an account, so its free trial has already been used.', 409)
    return jsonify(_billing_view(b, create=True)), 201


@app.post("/api/billing/checkout")
def checkout():
    data = request.get_json(silent=True) or {}
    try:
        row = billing.start_checkout(STORE, PAYMENTS, _business(), str(data.get("plan") or ""),
                                     str(data.get("phone") or ""), str(data.get("network") or ""))
    except ValueError as e:
        return _err(e)
    row = {**row, "phone": "•••" + row["phone"][-3:]}
    return jsonify(payment=row, provider_is_stub=PAYMENTS.is_stub), 201


@app.post("/api/billing/callback/<provider>")
def billing_callback(provider):
    if provider != PAYMENTS.name:
        return _err("unknown provider", 404)
    try:
        row = billing.handle_callback(STORE, PAYMENTS, dict(request.headers), request.get_data())
    except CallbackRejected as e:
        return _err(e, 401)
    except LookupError as e:
        return _err(e, 404)
    return jsonify(ok=True, reference=row["reference"], status=row["status"])


@app.post("/api/billing/contact")
def contact_sales():
    data = request.get_json(silent=True) or {}
    try:
        eid = billing.submit_enquiry(STORE, _business(), data)
    except ValueError as e:
        return _err(e)
    return jsonify(ok=True, id=eid), 201


if __name__ == "__main__":
    app.run(debug=True)
