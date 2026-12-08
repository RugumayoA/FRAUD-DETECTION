"""Assess a payment and record the result.

  payment -> rules (tier)  +  experimental model (informational)  -> payments + flags tables

Flagged payments (tier != Legitimate) get status "Pending confirmation". A flag is a
prompt to check the payment, never a finding of fraud.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta
from typing import Callable, Optional

from fraud_service import FraudScorer, default_scorer
from rules import LEGITIMATE, Payment, evaluate, tier_for
from settings import Settings, settings_for
from storage import STATUS_NOT_FLAGGED, STATUS_PENDING, Store

# How much history to load: enough for R2's baseline and the model's history features.
HISTORY_DAYS_MIN = 30


def business_settings(store: Store, business_id: str) -> Settings:
    return settings_for(store.get_overrides(business_id))


def assess(payment: Payment, history: list[Payment], settings: Settings,
           scorer: Optional[FraudScorer]) -> dict:
    """Pure assessment, nothing stored."""
    results = evaluate(payment, history, settings)
    ml = None
    if scorer is not None:
        try:
            ml = scorer.score_payment(payment, history, settings.tz())
        except Exception as e:  # noqa: BLE001 - the model is optional; rules still decide
            ml = {"error": str(e)}
    ml_ok = ml if ml and "error" not in ml else None
    tier = tier_for(results, settings, ml_flagged=ml_ok["flagged"] if ml_ok else None)
    return {"tier": tier, "rules": [r.to_dict() for r in results], "ml": ml_ok,
            "ml_error": ml.get("error") if ml and "error" in ml else None,
            "ml_in_tier": settings.use_ml_in_tier,
            "status": STATUS_NOT_FLAGGED if tier == LEGITIMATE else STATUS_PENDING}


def record_payment(store: Store, payment: Payment, source: str = "api",
                   scorer: Optional[FraudScorer] = "default") -> dict:  # type: ignore[assignment]
    if scorer == "default":
        scorer = default_scorer()
    settings = business_settings(store, payment.business_id)
    days = max(HISTORY_DAYS_MIN, settings.burst_baseline_days + 1)
    history = store.history(payment.business_id, before=payment.timestamp, days=days)
    result = assess(payment, history, settings, scorer)
    payment.id = store.add_payment(payment, source)
    ml = result["ml"]
    flag_id = store.add_flag(payment.id, result["tier"], result["rules"], result["status"],
                             ml["features"] if ml else None, ml, settings.to_dict())
    return {"payment_id": payment.id, "flag_id": flag_id, **result}


# ------------------------------------------------------------------ CSV import
COLUMNS = {
    "timestamp": ["timestamp", "time", "datetime", "date", "transaction_time"],
    "amount": ["amount", "amount_ugx", "value"],
    "payer_id": ["payer", "payer_id", "payer_phone", "phone", "customer", "customer_id", "msisdn", "sender"],
    "reference": ["reference", "ref", "transaction_id", "txn_id", "transaction_reference"],
    "provider": ["provider", "network"],
    "expected_amount": ["expected_amount", "order_amount", "expected"],
    "balance_before": ["balance_before", "float_before", "wallet_before"],
    "balance_after": ["balance_after", "float_after", "wallet_after"],
}
REQUIRED = ("timestamp", "amount", "payer_id")


def parse_timestamp(value: str, tz) -> datetime:
    """ISO-8601, 'YYYY-MM-DD HH:MM[:SS]' or 'DD/MM/YYYY HH:MM[:SS]'. Naive times are local (Kampala)."""
    v = value.strip()
    dt = None
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y"):
            try:
                dt = datetime.strptime(v, fmt)
                break
            except ValueError:
                pass
    if dt is None:
        raise ValueError(f"unrecognised time: {value!r}")
    return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt


def _num(v: Optional[str]) -> Optional[float]:
    if v is None or str(v).strip() == "":
        return None
    return float(str(v).replace(",", "").replace("UGX", "").strip())


def import_csv(store: Store, text: str, business_id: str, scorer="default", source: str = "csv",
               before_record: Optional[Callable[[int], None]] = None) -> dict:
    """Import payments from CSV, oldest first, so each one is assessed against its own past.

    before_record(n) is called with the number of valid rows before anything is stored; if it
    raises (e.g. the plan's monthly limit), nothing is imported.
    """
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("The file has no header row.")
    head = {h.strip().lower().replace(" ", "_"): h for h in reader.fieldnames}
    col = {k: next((head[a] for a in names if a in head), None) for k, names in COLUMNS.items()}
    missing = [k for k in REQUIRED if col[k] is None]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    tz = business_settings(store, business_id).tz()
    payments, errors = [], []
    for i, row in enumerate(reader, start=2):
        try:
            get = lambda k: row.get(col[k]) if col[k] else None  # noqa: E731
            amount = _num(get("amount"))
            if amount is None or amount < 0:
                raise ValueError("amount must be a number of 0 or more")
            payer = (get("payer_id") or "").strip()
            if not payer:
                raise ValueError("payer is empty")
            payments.append(Payment(business_id=business_id, amount=amount,
                                    timestamp=parse_timestamp(get("timestamp") or "", tz), payer_id=payer,
                                    reference=(get("reference") or "").strip() or None,
                                    provider=(get("provider") or "").strip() or None,
                                    expected_amount=_num(get("expected_amount")),
                                    balance_before=_num(get("balance_before")),
                                    balance_after=_num(get("balance_after"))))
        except (ValueError, TypeError) as e:
            errors.append({"line": i, "error": str(e)})
    payments.sort(key=lambda p: p.timestamp)
    if before_record is not None:
        before_record(len(payments))
    if scorer == "default":
        scorer = default_scorer()
    tiers: dict = {}
    for p in payments:
        r = record_payment(store, p, source=source, scorer=scorer)
        tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
    return {"imported": len(payments), "skipped": len(errors), "errors": errors[:50], "tiers": tiers}


# ------------------------------------------------------------------ export
EXPORT_FEATURES = ["amount", "hour", "pair_prior_n", "payer_is_new", "amt_vs_payer_avg",
                   "hours_since_payer", "rec_prev_hour_txns", "amt_vs_rec_avg"]


def export_outcomes_csv(store: Store, business_id: Optional[str] = None) -> str:
    """Confirmed outcomes plus the features at flag time: training labels for retraining."""
    rows = [r for r in store.list_flags(business_id=business_id, limit=10**9) if r["outcome"]]
    rows.sort(key=lambda r: r["timestamp"])
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["payment_id", "business_id", "timestamp_utc", "amount", "payer_id", "reference", "provider",
                "expected_amount", "balance_before", "balance_after", "tier", "rules_fired",
                *EXPORT_FEATURES, "ml_probability", "outcome", "is_fraud", "evidence", "confirmed_by",
                "confirmed_at", "outcome_note"])
    for r in rows:
        feats = r["features"] or {}
        w.writerow([r["id"], r["business_id"], r["timestamp"], r["amount"], r["payer_id"], r["reference"] or "",
                    r["provider"] or "", r["expected_amount"] if r["expected_amount"] is not None else "",
                    r["balance_before"] if r["balance_before"] is not None else "",
                    r["balance_after"] if r["balance_after"] is not None else "", r["tier"],
                    ";".join(x["id"] for x in r["rules"] if x["fired"] is True),
                    *[feats.get(k, "") for k in EXPORT_FEATURES],
                    "" if r["ml_probability"] is None else round(r["ml_probability"], 4), r["outcome"],
                    1 if r["outcome"] == "Confirmed fraud" else 0, ";".join(r["evidence"] or []),
                    r["confirmed_by"] or "", r["confirmed_at"] or "", r["outcome_note"] or ""])
    return out.getvalue()


def utc_day_bounds(date_from: Optional[str], date_to: Optional[str], tz) -> tuple[Optional[str], Optional[str]]:
    """Local calendar dates (YYYY-MM-DD) -> UTC ISO bounds; `to` is inclusive of that whole day."""
    from storage import to_iso
    f = to_iso(datetime.fromisoformat(date_from).replace(tzinfo=tz)) if date_from else None
    t = to_iso(datetime.fromisoformat(date_to).replace(tzinfo=tz) + timedelta(days=1)) if date_to else None
    return f, t
