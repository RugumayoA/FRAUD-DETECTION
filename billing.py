"""Subscription plans, entitlements, monthly limits and subscription payments.

Everything a plan IS (price, limit, features, trial length, warning levels) comes from
plans.toml; nothing in this module hard-codes a price or a limit.

Subscription status (one row per organisation = business_id, table `subscriptions`),
worked out from the dates every time it is read:

  trialing   new organisation, on the trial plan (Business) until trial_end
  active     a confirmed payment covers now (now < paid_until)
  past_due   the paid period ended less than grace_days ago: the plan still works
  expired    trial or paid time has lapsed: READ-ONLY access at lapsed_plan (Starter) level.
             Every record stays visible and flagged payments can still be checked and
             confirmed. Only recording new payments (and features above Starter) is blocked.
             Nothing is ever deleted because of non-payment.

Usage: every payment recorded or imported counts against the plan's monthly limit.
The usage period is period_days long and rolls over (counter back to 0) on its own.

Payments for a plan go through a PaymentProvider. The only implementation in this
project is StubPaymentProvider (>>> STUB <<<): MTN MoMo / Airtel Money collection is
not integrated yet. A plan is activated or renewed ONLY in handle_callback(), after the
provider has verified its own callback, never from anything a user types, pastes (an
SMS) or uploads (a screenshot).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import tomllib
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional, Protocol

from settings import DEFAULTS
from storage import Store, from_iso, to_iso

HERE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("PLANS_CONFIG", HERE / "plans.toml"))

TRIALING, ACTIVE, PAST_DUE, EXPIRED = "trialing", "active", "past_due", "expired"
PAY_PENDING, PAY_CONFIRMED, PAY_FAILED = "pending", "confirmed", "failed"
NETWORKS = ("MTN MoMo", "Airtel Money")
UNLIMITED = "unlimited"
UPGRADE_URL = "/#billing"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ugx(n: float) -> str:
    return f"UGX {n:,.0f}"


def _local_date(dt: datetime) -> str:
    return dt.astimezone(DEFAULTS.tz()).strftime("%d %b %Y").lstrip("0")


# ====================================================================== config
@dataclass(frozen=True)
class Plan:
    id: str
    name: str
    order: int
    target: str
    price_ugx: Optional[int]                 # None = negotiable ("Contact us"), no checkout
    transactions_per_month: Optional[int]    # None = unlimited
    max_users: Optional[int]                 # None = unlimited (not enforced: no user accounts yet)
    features: tuple
    recommended: bool = False
    note: str = ""

    @property
    def contact_sales(self) -> bool:
        return self.price_ugx is None

    def to_dict(self) -> dict:
        return {**asdict(self), "features": list(self.features), "contact_sales": self.contact_sales}


@dataclass(frozen=True)
class BillingConfig:
    plans: dict
    features: dict
    period_days: int
    trial_plan: str
    trial_days: int
    trial_warning_days: int
    usage_warning_percent: int
    grace_days: int
    lapsed_plan: str

    def plan(self, plan_id: str) -> Plan:
        try:
            return self.plans[plan_id]
        except KeyError:
            raise ValueError(f"unknown plan: {plan_id}") from None

    def ordered(self) -> list[Plan]:
        return sorted(self.plans.values(), key=lambda p: p.order)

    def required_plan(self, feature: str) -> Optional[Plan]:
        """The cheapest plan that includes the feature."""
        return next((p for p in self.ordered() if feature in p.features), None)

    def to_dict(self) -> dict:
        return {"plans": [p.to_dict() for p in self.ordered()], "features": self.features,
                "period_days": self.period_days, "trial_plan": self.trial_plan, "trial_days": self.trial_days,
                "trial_warning_days": self.trial_warning_days, "usage_warning_percent": self.usage_warning_percent,
                "grace_days": self.grace_days, "lapsed_plan": self.lapsed_plan, "currency": "UGX"}


def _count(value, where: str, allow_unlimited: bool) -> Optional[int]:
    if allow_unlimited and value == UNLIMITED:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where} must be a whole number of 1 or more" + (' or "unlimited"' if allow_unlimited else ""))
    return value


def load_config(path: Path | str = CONFIG_PATH) -> BillingConfig:
    """Read and check plans.toml. Raises ValueError naming the bad entry."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    b, features = raw.get("billing", {}), dict(raw.get("features", {}))
    plans = {}
    for pid, p in (raw.get("plans") or {}).items():
        price = p.get("price_ugx")
        price = None if price == "contact" else _count(price, f"plans.{pid}.price_ugx", False)
        feats = tuple(p.get("features", []))
        unknown = set(feats) - set(features)
        if unknown:
            raise ValueError(f"plans.{pid}.features: unknown feature(s) {sorted(unknown)}")
        plans[pid] = Plan(id=pid, name=str(p["name"]), order=int(p["order"]), target=str(p.get("target", "")),
                          price_ugx=price,
                          transactions_per_month=_count(p.get("transactions_per_month"),
                                                        f"plans.{pid}.transactions_per_month", True),
                          max_users=_count(p.get("max_users"), f"plans.{pid}.max_users", True),
                          features=feats, recommended=bool(p.get("recommended", False)), note=str(p.get("note", "")))
    if not plans:
        raise ValueError("plans.toml defines no plans")
    cfg = BillingConfig(plans=plans, features=features,
                        period_days=_count(b.get("period_days", 30), "billing.period_days", False),
                        trial_plan=str(b.get("trial_plan", "")), trial_days=_count(b.get("trial_days", 30), "billing.trial_days", False),
                        trial_warning_days=int(b.get("trial_warning_days", 5)),
                        usage_warning_percent=int(b.get("usage_warning_percent", 80)),
                        grace_days=int(b.get("grace_days", 0)), lapsed_plan=str(b.get("lapsed_plan", "")))
    cfg.plan(cfg.trial_plan)
    cfg.plan(cfg.lapsed_plan)
    if not 0 < cfg.usage_warning_percent < 100:
        raise ValueError("billing.usage_warning_percent must be between 1 and 99")
    if cfg.grace_days < 0 or cfg.trial_warning_days < 0:
        raise ValueError("billing.grace_days and billing.trial_warning_days must be 0 or more")
    return cfg


@lru_cache(maxsize=1)
def config() -> BillingConfig:
    return load_config()


# ====================================================================== subscription state
def _new_subscription(business_id: str, cfg: BillingConfig, now: datetime) -> dict:
    return {"business_id": business_id, "plan": cfg.trial_plan, "status": TRIALING,
            "trial_end": to_iso(now + timedelta(days=cfg.trial_days)), "paid_until": None,
            "current_period_start": to_iso(now), "current_period_end": to_iso(now + timedelta(days=cfg.period_days)),
            "transactions_used_this_period": 0}


def advance(sub: dict, cfg: BillingConfig, now: datetime) -> dict:
    """Pure: roll the usage period forward and work out the status at `now`."""
    s = dict(sub)
    period = timedelta(days=cfg.period_days)
    end = from_iso(s["current_period_end"])
    if now >= end:
        skipped = (now - end) // period                    # whole periods with no activity at all
        start = end + skipped * period
        s.update(current_period_start=to_iso(start), current_period_end=to_iso(start + period),
                 transactions_used_this_period=0)
    paid_until = from_iso(s["paid_until"]) if s["paid_until"] else None
    trial_end = from_iso(s["trial_end"]) if s["trial_end"] else None
    if paid_until and now < paid_until:
        s["status"] = ACTIVE
    elif paid_until and now < paid_until + timedelta(days=cfg.grace_days):
        s["status"] = PAST_DUE
    elif not paid_until and trial_end and now < trial_end:
        s["status"] = TRIALING
    else:
        s["status"] = EXPIRED
    return s


@dataclass
class Entitlements:
    """What one organisation may do right now."""
    business_id: str
    exists: bool                 # False: no subscription yet (a trial starts on first use)
    status: str
    plan: Plan                   # the plan subscribed to (or trialing)
    effective_plan: Plan         # the plan whose features apply now (lapsed_plan when expired)
    trial_end: Optional[datetime]
    paid_until: Optional[datetime]
    period_start: datetime
    period_end: datetime
    used: int
    now: datetime
    cfg: BillingConfig

    @property
    def read_only(self) -> bool:
        return self.status == EXPIRED

    @property
    def limit(self) -> Optional[int]:
        return self.effective_plan.transactions_per_month

    @property
    def remaining(self) -> Optional[int]:
        return None if self.limit is None else max(0, self.limit - self.used)

    def has(self, feature: str) -> bool:
        return feature in self.effective_plan.features

    @property
    def can_record(self) -> bool:
        return not self.read_only and self.has("manual_entry") and (self.remaining is None or self.remaining > 0)

    @property
    def usage_percent(self) -> Optional[float]:
        return None if self.limit is None else round(100 * self.used / self.limit, 1)

    @property
    def usage_level(self) -> str:
        """ok / warning (>= usage_warning_percent) / limit (100%)."""
        if self.limit is None:
            return "ok"
        if self.used >= self.limit:
            return "limit"
        return "warning" if self.usage_percent >= self.cfg.usage_warning_percent else "ok"

    @property
    def trial_days_left(self) -> Optional[int]:
        if self.status != TRIALING or not self.trial_end:
            return None
        return max(0, math.ceil((self.trial_end - self.now).total_seconds() / 86400))

    @property
    def renewal_date(self) -> Optional[datetime]:
        return self.trial_end if self.status == TRIALING else self.paid_until

    def to_dict(self) -> dict:
        iso = lambda d: to_iso(d) if d else None  # noqa: E731
        return {"business": self.business_id, "exists": self.exists, "status": self.status,
                "plan": self.plan.to_dict(), "effective_plan": self.effective_plan.to_dict(),
                "read_only": self.read_only, "can_record": self.can_record,
                "features": list(self.effective_plan.features),
                "trial_end": iso(self.trial_end), "trial_days_left": self.trial_days_left,
                "trial_warning": self.trial_days_left is not None and self.trial_days_left <= self.cfg.trial_warning_days,
                "paid_until": iso(self.paid_until), "renewal_date": iso(self.renewal_date),
                "current_period_start": iso(self.period_start), "current_period_end": iso(self.period_end),
                "transactions_used_this_period": self.used, "transactions_limit": self.limit,
                "transactions_remaining": self.remaining, "usage_percent": self.usage_percent,
                "usage_level": self.usage_level}


def _entitlements(sub: dict, cfg: BillingConfig, now: datetime, exists: bool) -> Entitlements:
    plan = cfg.plan(sub["plan"])
    return Entitlements(
        business_id=sub["business_id"], exists=exists, status=sub["status"], plan=plan,
        effective_plan=cfg.plan(cfg.lapsed_plan) if sub["status"] == EXPIRED else plan,
        trial_end=from_iso(sub["trial_end"]) if sub["trial_end"] else None,
        paid_until=from_iso(sub["paid_until"]) if sub["paid_until"] else None,
        period_start=from_iso(sub["current_period_start"]), period_end=from_iso(sub["current_period_end"]),
        used=int(sub["transactions_used_this_period"]), now=now, cfg=cfg)


def get_entitlements(store: Store, business_id: str, now: Optional[datetime] = None,
                     cfg: Optional[BillingConfig] = None, create: bool = True) -> Entitlements:
    """The organisation's current entitlements. With create=True a new organisation gets its
    free trial here; with create=False it is only previewed (nothing stored)."""
    now, cfg = now or utcnow(), cfg or config()
    sub = store.get_subscription(business_id)
    if sub is None:
        if not create:
            return _entitlements(_new_subscription(business_id, cfg, now), cfg, now, exists=False)
        store.create_subscription(_new_subscription(business_id, cfg, now))
        sub = store.get_subscription(business_id)
    new = advance(sub, cfg, now)
    if any(new[k] != sub[k] for k in new):
        store.save_subscription(new)
    return _entitlements(new, cfg, now, exists=True)


# ====================================================================== restrictions
class PlanRestriction(Exception):
    """Something the current plan does not allow. Shown to the user with an upgrade link."""
    code = "plan_restriction"

    def __init__(self, message: str, feature: Optional[str] = None, required_plan: Optional[Plan] = None):
        super().__init__(message)
        self.message, self.feature, self.required_plan = message, feature, required_plan

    def to_dict(self) -> dict:
        return {"error": self.message, "code": self.code, "feature": self.feature,
                "required_plan": self.required_plan.id if self.required_plan else None,
                "required_plan_name": self.required_plan.name if self.required_plan else None,
                "upgrade_url": UPGRADE_URL}


class UpgradeRequired(PlanRestriction):
    code = "upgrade_required"


class ReadOnlyAccess(PlanRestriction):
    code = "read_only"


class LimitReached(PlanRestriction):
    code = "limit_reached"


def require_feature(ent: Entitlements, feature: str) -> None:
    if ent.has(feature):
        return
    req = ent.cfg.required_plan(feature)
    label = ent.cfg.features.get(feature, feature)
    raise UpgradeRequired(f"{label} is available on {req.name if req else 'a higher plan'}. "
                          f"Upgrade to use it.", feature=feature, required_plan=req)


def _read_only_message(ent: Entitlements) -> str:
    what = f"Your {ent.plan.name} trial" if ent.paid_until is None else f"Your {ent.plan.name} subscription"
    return (f"{what} has ended, so new payments can't be recorded. You can still view your payments "
            f"and confirm flagged ones. Choose a plan to start recording again.")


def _next_plan(ent: Entitlements) -> Optional[Plan]:
    return next((p for p in ent.cfg.ordered() if p.order > ent.effective_plan.order), None)


def _limit_message(ent: Entitlements, n: int) -> str:
    up = _next_plan(ent)
    tail = f" Upgrade to {up.name} to keep recording." if up else ""
    resets = _local_date(ent.period_end)
    if ent.remaining == 0:
        return (f"You've used all {ent.limit:,} transactions in your {ent.effective_plan.name} plan this month, "
                f"so new payments can't be recorded until {resets}. You can still view payments and "
                f"confirm flagged ones.{tail}")
    return (f"This needs {n:,} transactions but only {ent.remaining:,} of your {ent.limit:,} are left this month "
            f"on {ent.effective_plan.name}. Nothing was recorded. The limit resets on {resets}.{tail}")


def reserve_transactions(store: Store, business_id: str, n: int, feature: str = "manual_entry",
                         now: Optional[datetime] = None, cfg: Optional[BillingConfig] = None) -> Entitlements:
    """Check the organisation may record n new payments and count them against the limit.

    Raises ReadOnlyAccess, UpgradeRequired or LimitReached. Call release_transactions() if the
    payments are then not recorded. Reviewing or confirming flags never goes through here.
    """
    ent = get_entitlements(store, business_id, now, cfg)
    if ent.read_only:
        raise ReadOnlyAccess(_read_only_message(ent), feature=feature, required_plan=_next_plan(ent))
    require_feature(ent, feature)
    if n > 0 and not store.reserve_usage(business_id, to_iso(ent.period_start), n, ent.limit):
        ent = get_entitlements(store, business_id, now, cfg)
        raise LimitReached(_limit_message(ent, n), feature=feature, required_plan=_next_plan(ent))
    return ent


def release_transactions(store: Store, ent: Entitlements, n: int) -> None:
    if n > 0:
        store.release_usage(ent.business_id, to_iso(ent.period_start), n)


# ====================================================================== payment provider
@dataclass
class CollectionRequest:
    provider_ref: str
    status: str                  # "pending" (the customer is asked to approve) or "failed"
    message: str


@dataclass
class PaymentConfirmation:
    provider_ref: str
    status: str                  # "successful" or "failed"
    amount_ugx: int
    detail: str = ""


class CallbackRejected(Exception):
    """The callback could not be verified as coming from the provider."""


class PaymentProvider(Protocol):
    """Collects subscription payments from a mobile-money wallet.

    request_payment()  ask the provider to collect amount_ugx from phone (the customer
                       approves on their phone). Returns at once; the result comes later
                       through the provider's callback.
    verify_callback()  check that a callback really came from the provider (signature etc.,
                       as the provider documents it) and read the result. Must raise
                       CallbackRejected for anything it cannot verify.
    """
    name: str
    is_stub: bool

    def request_payment(self, *, reference: str, amount_ugx: int, phone: str, network: str,
                        description: str) -> CollectionRequest: ...

    def verify_callback(self, headers: Mapping[str, str], body: bytes) -> PaymentConfirmation: ...


class StubPaymentProvider:
    """>>> STUB <<<  No MTN MoMo or Airtel Money collection is integrated yet.

    request_payment() sends nothing and charges nothing. It returns a "pending" request with
    provider_ref "STUB-<reference>", so the request shows in the billing history as pending.

    verify_callback() stands in for the provider's webhook so that the activation path can be
    built and tested. It accepts only a JSON body
        {"provider_ref": "...", "status": "successful" | "failed", "amount_ugx": 250000}
    signed with HMAC-SHA256 using the secret in the BILLING_STUB_CALLBACK_SECRET environment
    variable (hex digest in the X-Stub-Signature header). With no secret set, EVERY callback
    is refused, so a deployment running this stub can never activate a plan.

    To go live, write a class with the same two methods for each provider, using the endpoints,
    credentials and callback verification from that provider's own documentation (none are
    invented here), and pass it to the app instead of this one.
    """
    name = "stub"
    is_stub = True
    SIGNATURE_HEADER = "X-Stub-Signature"

    def __init__(self, callback_secret: Optional[str] = None):
        self.callback_secret = callback_secret if callback_secret is not None \
            else os.environ.get("BILLING_STUB_CALLBACK_SECRET", "")

    def request_payment(self, *, reference: str, amount_ugx: int, phone: str, network: str,
                        description: str) -> CollectionRequest:
        return CollectionRequest(provider_ref=f"STUB-{reference}", status=PAY_PENDING,
                                 message="STUB: payment collection is not connected yet. No prompt was sent "
                                         "and nothing was charged.")

    def sign(self, body: bytes) -> str:
        return hmac.new(self.callback_secret.encode(), body, hashlib.sha256).hexdigest()

    def verify_callback(self, headers: Mapping[str, str], body: bytes) -> PaymentConfirmation:
        if not self.callback_secret:
            raise CallbackRejected("Stub provider: no BILLING_STUB_CALLBACK_SECRET is set, so callbacks are refused.")
        given = next((v for k, v in headers.items() if k.lower() == self.SIGNATURE_HEADER.lower()), "")
        if not given or not hmac.compare_digest(str(given), self.sign(body)):
            raise CallbackRejected("Callback signature is missing or wrong.")
        try:
            data = json.loads(body)
            ref, status, amount = str(data["provider_ref"]), str(data["status"]), data["amount_ugx"]
        except (ValueError, KeyError, TypeError):
            raise CallbackRejected("Callback body is not valid.") from None
        if status not in ("successful", "failed") or isinstance(amount, bool) or not isinstance(amount, int):
            raise CallbackRejected("Callback body is not valid.")
        return PaymentConfirmation(provider_ref=ref, status=status, amount_ugx=amount, detail=str(data.get("detail", "")))


# ====================================================================== checkout and activation
PHONE_RE = re.compile(r"^\+?\d{9,15}$")


def start_checkout(store: Store, provider: PaymentProvider, business_id: str, plan_id: str, phone: str,
                   network: str, now: Optional[datetime] = None, cfg: Optional[BillingConfig] = None) -> dict:
    """Ask the provider to collect the plan price. Changes NOTHING about the plan: that only
    happens when the provider's verified callback confirms the payment (handle_callback)."""
    now, cfg = now or utcnow(), cfg or config()
    plan = cfg.plan(plan_id)
    if plan.contact_sales:
        raise ValueError(f"{plan.name} has no online checkout. Use Contact us.")
    phone = re.sub(r"[\s\-()]", "", str(phone or ""))
    if not PHONE_RE.match(phone):
        raise ValueError("Enter the mobile money number to charge, for example 0772123456.")
    if network not in NETWORKS:
        raise ValueError(f"network must be one of: {', '.join(NETWORKS)}")
    get_entitlements(store, business_id, now, cfg)          # a first-time organisation gets its record
    reference = "MMM-" + secrets.token_hex(6).upper()
    pid = store.add_billing_payment({"business_id": business_id, "plan": plan.id, "amount_ugx": plan.price_ugx,
                                     "phone": phone, "network": network, "reference": reference,
                                     "provider": provider.name, "status": PAY_PENDING})
    try:
        req = provider.request_payment(reference=reference, amount_ugx=plan.price_ugx, phone=phone, network=network,
                                       description=f"Mobile Money Monitor {plan.name} plan")
    except Exception as e:  # noqa: BLE001 - recorded on the payment row and shown to the user
        store.update_billing_payment(pid, status=PAY_FAILED, detail=f"Could not request the payment: {e}")
        return store.billing_payment(pid)
    store.update_billing_payment(pid, provider_ref=req.provider_ref,
                                 status=PAY_FAILED if req.status == PAY_FAILED else PAY_PENDING, detail=req.message)
    return store.billing_payment(pid)


def _apply_paid_period(store: Store, business_id: str, plan: Plan, now: datetime, cfg: BillingConfig,
                       days: int) -> tuple[datetime, datetime]:
    """Extend or start paid time. Internal: only after a provider-confirmed payment (or an
    operator-recorded Enterprise contract). Returns (covers_from, covers_to)."""
    ent = get_entitlements(store, business_id, now, cfg)
    sub = store.get_subscription(business_id)
    span = timedelta(days=days)
    if sub["plan"] == plan.id and ent.status in (ACTIVE, PAST_DUE):          # renewal: no gap, no double time
        start = ent.paid_until
    elif sub["plan"] == plan.id and ent.status == TRIALING:                   # paying during the trial keeps the trial days
        start = ent.trial_end
    else:                                                                     # new plan, or back after expiry: starts now
        start = now
        sub.update(current_period_start=to_iso(now), current_period_end=to_iso(now + timedelta(days=cfg.period_days)),
                   transactions_used_this_period=0)
    sub.update(plan=plan.id, paid_until=to_iso(start + span))
    store.save_subscription(advance(sub, cfg, now))
    return start, start + span


def handle_callback(store: Store, provider: PaymentProvider, headers: Mapping[str, str], body: bytes,
                    now: Optional[datetime] = None, cfg: Optional[BillingConfig] = None) -> dict:
    """The ONLY way a plan is activated or renewed by payment.

    Raises CallbackRejected (not verified) or LookupError (unknown reference). A repeated
    callback for an already-handled payment changes nothing.
    """
    now, cfg = now or utcnow(), cfg or config()
    conf = provider.verify_callback(headers, body)
    row = store.billing_payment_by_provider_ref(provider.name, conf.provider_ref)
    if row is None:
        raise LookupError("unknown payment reference")
    if row["status"] != PAY_PENDING:
        return row
    if conf.status != "successful":
        store.update_billing_payment(row["id"], status=PAY_FAILED, detail=conf.detail or "The provider reported the payment failed.")
        return store.billing_payment(row["id"])
    if conf.amount_ugx != row["amount_ugx"]:
        store.update_billing_payment(row["id"], status=PAY_FAILED,
                                     detail=f"Provider confirmed {ugx(conf.amount_ugx)} but {ugx(row['amount_ugx'])} "
                                            f"was due. The plan was not changed.")
        return store.billing_payment(row["id"])
    if not store.claim_pending_billing_payment(row["id"]):                  # a concurrent callback got there first
        return store.billing_payment(row["id"])
    start, end = _apply_paid_period(store, row["business_id"], cfg.plan(row["plan"]), now, cfg, cfg.period_days)
    store.update_billing_payment(row["id"], covers_from=to_iso(start), covers_to=to_iso(end),
                                 detail=conf.detail or "Payment confirmed by the provider.")
    return store.billing_payment(row["id"])


def activate_enterprise(store: Store, business_id: str, days: int, now: Optional[datetime] = None,
                        cfg: Optional[BillingConfig] = None, plan_id: str = "enterprise") -> Entitlements:
    """OPERATOR USE ONLY (not exposed over HTTP): record a signed Enterprise contract, which is
    invoiced outside the app. Not a substitute for provider confirmation of self-serve plans."""
    now, cfg = now or utcnow(), cfg or config()
    plan = cfg.plan(plan_id)
    if not plan.contact_sales:
        raise ValueError(f"{plan.name} is a self-serve plan: it is activated by a confirmed payment.")
    _apply_paid_period(store, business_id, plan, now, cfg, days)
    return get_entitlements(store, business_id, now, cfg)


# ====================================================================== enterprise enquiries
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def submit_enquiry(store: Store, business_id: Optional[str], data: dict) -> int:
    get = lambda k: str(data.get(k) or "").strip()  # noqa: E731
    missing = [label for k, label in (("name", "name"), ("organisation", "organisation"), ("phone", "phone"),
                                      ("email", "email"), ("expected_monthly_volume", "expected monthly volume"))
               if not get(k)]
    if missing:
        raise ValueError("Please fill in: " + ", ".join(missing))
    if not EMAIL_RE.match(get("email")):
        raise ValueError("Enter a valid email address.")
    if not PHONE_RE.match(re.sub(r"[\s\-()]", "", get("phone"))):
        raise ValueError("Enter a valid phone number, for example 0772123456.")
    try:
        volume = int(get("expected_monthly_volume").replace(",", ""))
        if volume < 0:
            raise ValueError
    except ValueError:
        raise ValueError("Expected monthly volume must be a whole number of transactions.") from None
    if any(len(get(k)) > 200 for k in ("name", "organisation", "phone", "email")) or len(get("message")) > 2000:
        raise ValueError("One of the fields is too long.")
    return store.add_enquiry({"business_id": business_id, "name": get("name"), "organisation": get("organisation"),
                              "phone": get("phone"), "email": get("email"), "expected_monthly_volume": volume,
                              "message": get("message") or None})
