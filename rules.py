"""Rule-based payment flagging.

Rules only FLAG a payment for confirmation; they never decide that it is fraud.
Every rule uses data the business itself holds: the payment (amount, time, payer,
reference), the business's own float balance before and after, and the business's
own earlier payments. Customers' balances or account data are never used.

Each rule returns a RuleResult:
    fired = True   the pattern was found
    fired = False  checked, pattern not found
    fired = None   could not be checked (data missing) - "not evaluated", never "passed"
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from settings import DEFAULTS, Settings, minutes_of

LEGITIMATE, REVIEW, HIGH_RISK = "Legitimate", "Flag for review", "High risk"


@dataclass
class Payment:
    business_id: str
    amount: float
    timestamp: datetime                 # timezone-aware
    payer_id: str
    reference: Optional[str] = None
    expected_amount: Optional[float] = None
    balance_before: Optional[float] = None   # the business's OWN float/wallet balance
    balance_after: Optional[float] = None
    provider: Optional[str] = None
    id: Optional[int] = None

    def __post_init__(self):
        if self.timestamp.tzinfo is None:
            raise ValueError("payment timestamp must be timezone-aware")


@dataclass
class RuleResult:
    id: str
    name: str
    fired: Optional[bool]
    weight: str
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def differs(a: float, b: float, tolerance: float) -> bool:
    """True if a and b differ by more than `tolerance`, compared in whole shillings
    (UGX has no smaller unit in use), so floating-point noise such as
    19833.27 - 8.31 = 19824.960000000003 never counts as a mismatch."""
    return round(abs(a - b)) > tolerance


def ugx(v: float) -> str:
    return f"UGX {v:,.0f}"


def _earlier(payment: Payment, history: Iterable[Payment]) -> list[Payment]:
    """Only the same business's payments strictly before this one."""
    return [h for h in history
            if h.business_id == payment.business_id and h.timestamp < payment.timestamp
            and (payment.id is None or h.id != payment.id)]


def _fmt_rate(x: float) -> str:
    return f"{x:.0f}" if x >= 10 or x == int(x) else f"{x:.1f}"


# ---------------------------------------------------------------- rules
def r1_balance_mismatch(p: Payment, s: Settings) -> RuleResult:
    w = s.rule_weights["R1"]
    if p.balance_before is None or p.balance_after is None:
        return RuleResult("R1", "Float/balance mismatch", None, w,
                          "Not checked: your balance before and after the payment was not provided.")
    change = p.balance_after - p.balance_before
    gap = change - p.amount
    if differs(change, p.amount, s.balance_tolerance_ugx):
        return RuleResult("R1", "Float/balance mismatch", True, w,
                          f"Your balance changed by {ugx(change)}, but the payment says {ugx(p.amount)} "
                          f"(difference {ugx(abs(gap))}).")
    return RuleResult("R1", "Float/balance mismatch", False, w,
                      f"Your balance went up by {ugx(change)}, matching the payment.")


def r2_burst_to_business(p: Payment, earlier: list[Payment], s: Settings) -> RuleResult:
    w, m = s.rule_weights["R2"], s.burst_window_minutes
    window_start = p.timestamp - timedelta(minutes=m)
    count = 1 + sum(1 for h in earlier if h.timestamp >= window_start)   # includes this payment
    # "Usual": average payments per M-minute window over the baseline period before the window.
    base_start = p.timestamp - timedelta(days=s.burst_baseline_days)
    base_minutes = s.burst_baseline_days * 24 * 60 - m
    in_base = sum(1 for h in earlier if base_start <= h.timestamp < window_start)
    usual = in_base / (base_minutes / m) if base_minutes > 0 else 0.0
    limit = max(s.burst_min_payments, s.burst_multiplier * usual)
    fired = count > limit
    text = f"{count} payments in {m} min; your usual is {_fmt_rate(usual)}"
    return RuleResult("R2", "Burst of payments to you", fired, w,
                      text + (f" (limit {_fmt_rate(limit)})." if not fired else f", above the limit of {_fmt_rate(limit)}."))


def r3_burst_from_payer(p: Payment, earlier: list[Payment], s: Settings) -> RuleResult:
    w, m, k = s.rule_weights["R3"], s.payer_window_minutes, s.payer_max_payments
    window_start = p.timestamp - timedelta(minutes=m)
    count = 1 + sum(1 for h in earlier if h.payer_id == p.payer_id and h.timestamp >= window_start)
    fired = count > k
    return RuleResult("R3", "Repeated payments from one payer", fired, w,
                      f"This payer paid you {count} time{'s' if count != 1 else ''} in {m} min "
                      f"({'more than' if fired else 'limit'} {k}).")


def r4_odd_hours(p: Payment, s: Settings) -> RuleResult:
    w = s.rule_weights["R4"]
    local = p.timestamp.astimezone(s.tz())
    now_min, start, end = local.hour * 60 + local.minute, minutes_of(s.odd_hours_start), minutes_of(s.odd_hours_end)
    inside = (start <= now_min < end) if start < end else (now_min >= start or now_min < end)
    return RuleResult("R4", "Odd hours", inside, w,
                      f"Received at {local:%H:%M} local time, "
                      f"{'inside' if inside else 'outside'} {s.odd_hours_start}-{s.odd_hours_end}.")


def r5_small_amount(p: Payment, s: Settings) -> RuleResult:
    w, lim = s.rule_weights["R5"], s.small_amount_limit_ugx
    fired = p.amount < lim
    return RuleResult("R5", "Small amount", fired, w,
                      f"{ugx(p.amount)} is {'below' if fired else 'not below'} {ugx(lim)}.")


def evaluate(payment: Payment, history: Iterable[Payment], settings: Settings = DEFAULTS) -> list[RuleResult]:
    """Run every rule. `history` may contain anything; only earlier payments are used."""
    earlier = _earlier(payment, history)
    return [r1_balance_mismatch(payment, settings),
            r2_burst_to_business(payment, earlier, settings),
            r3_burst_from_payer(payment, earlier, settings),
            r4_odd_hours(payment, settings),
            r5_small_amount(payment, settings)]


def tier_for(results: list[RuleResult], settings: Settings = DEFAULTS,
             ml_flagged: Optional[bool] = None) -> str:
    """Any HIGH -> High risk; else any MEDIUM or >= N LOW -> Flag for review; else Legitimate.

    `ml_flagged` is only counted when settings.use_ml_in_tier is True, with weight
    settings.ml_weight.
    """
    weights = [r.weight for r in results if r.fired is True]
    if settings.use_ml_in_tier and ml_flagged:
        weights.append(settings.ml_weight)
    if "HIGH" in weights:
        return HIGH_RISK
    if "MEDIUM" in weights or weights.count("LOW") >= settings.low_rules_for_review:
        return REVIEW
    return LEGITIMATE


def utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc)
