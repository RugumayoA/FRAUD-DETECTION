"""Confirmation workflow for flagged payments.

A rule flag only means "check this". The owner confirms the outcome after checks:

  provider_record      Does MTN MoMo / Airtel Money have a record of this transaction?
                       >>> STUB <<<  No provider integration exists yet. StubProviderGateway
                       always answers "unavailable"; it never pretends a record was found.
                       Replace it with a real gateway that implements ProviderGateway.
  reference_unused     Has this business already recorded this reference? (real: local data)
  amount_matches_order Does the amount equal the expected order amount? (real, if given)
  float_reconciled     Did the business's own balance rise by exactly the amount? (real, if given)

Outcomes are set by the owner. An SMS or screenshot alone can never confirm a payment as
genuine: they are easy to fake, so at least one independent piece of evidence is required.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Protocol

from rules import Payment, differs, ugx
from settings import DEFAULTS, Settings
from storage import OUTCOME_FRAUD, OUTCOME_GENUINE, STATUS_PENDING, Store

PASSED, FAILED, NOT_EVALUATED, UNAVAILABLE = "passed", "failed", "not evaluated", "unavailable"

# Evidence the owner can cite when setting an outcome
EVIDENCE = {
    "provider_statement": "Checked the provider statement / app transaction history",
    "provider_record": "Provider confirmed the transaction (API or call centre)",
    "float_reconciled": "My float balance went up by the amount",
    "sms": "SMS message",
    "screenshot": "Screenshot from the customer",
}
WEAK_EVIDENCE = {"sms", "screenshot"}           # never enough on their own
OUTCOMES = (OUTCOME_GENUINE, OUTCOME_FRAUD)


@dataclass
class CheckResult:
    id: str
    name: str
    status: str            # passed / failed / not evaluated / unavailable
    detail: str
    is_stub: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProviderLookup:
    status: str            # "found" / "not_found" / "unavailable"
    detail: str
    amount: Optional[float] = None


class ProviderGateway(Protocol):
    """Look up a transaction with the mobile-money provider."""
    is_stub: bool

    def find_transaction(self, payment: Payment) -> ProviderLookup: ...


class StubProviderGateway:
    """STUB. There is no MTN MoMo or Airtel Money integration in this project yet.

    It does not guess or simulate provider behaviour: it always reports that the
    lookup is unavailable, so the check can never pass or fail on made-up data.
    """
    is_stub = True

    def find_transaction(self, payment: Payment) -> ProviderLookup:
        return ProviderLookup("unavailable",
                              "STUB: no provider integration yet. Check the transaction in your "
                              "MTN MoMo / Airtel Money statement or app.")


def run_checks(payment: Payment, store: Store, gateway: ProviderGateway | None = None,
               settings: Settings = DEFAULTS) -> list[CheckResult]:
    gateway = gateway or StubProviderGateway()
    out = []

    look = gateway.find_transaction(payment)
    status = {"found": PASSED, "not_found": FAILED}.get(look.status, UNAVAILABLE)
    if status == PASSED and look.amount is not None and differs(look.amount, payment.amount, settings.balance_tolerance_ugx):
        status = FAILED
        look.detail += f" Provider amount {ugx(look.amount)} differs from {ugx(payment.amount)}."
    out.append(CheckResult("provider_record", "Provider record exists", status, look.detail,
                           is_stub=getattr(gateway, "is_stub", False)))

    if not payment.reference:
        out.append(CheckResult("reference_unused", "Reference not used before", NOT_EVALUATED,
                               "No transaction reference was recorded."))
    else:
        others = store.reference_used_elsewhere(payment.business_id, payment.reference, payment.id)
        out.append(CheckResult("reference_unused", "Reference not used before", FAILED if others else PASSED,
                               f"Reference {payment.reference} was already used on payment(s) {', '.join(map(str, others))}."
                               if others else f"Reference {payment.reference} has not been used before."))

    if payment.expected_amount is None:
        out.append(CheckResult("amount_matches_order", "Amount matches order", NOT_EVALUATED,
                               "No expected order amount was recorded."))
    else:
        ok = not differs(payment.amount, payment.expected_amount, settings.balance_tolerance_ugx)
        out.append(CheckResult("amount_matches_order", "Amount matches order", PASSED if ok else FAILED,
                               f"Paid {ugx(payment.amount)}, order was {ugx(payment.expected_amount)}."))

    if payment.balance_before is None or payment.balance_after is None:
        out.append(CheckResult("float_reconciled", "Float balance reconciled", NOT_EVALUATED,
                               "Balance before/after was not recorded."))
    else:
        change = payment.balance_after - payment.balance_before
        ok = not differs(change, payment.amount, settings.balance_tolerance_ugx)
        out.append(CheckResult("float_reconciled", "Float balance reconciled", PASSED if ok else FAILED,
                               f"Your balance changed by {ugx(change)} for a payment of {ugx(payment.amount)}."))
    return out


def check_and_store(flag_id: int, store: Store, gateway: ProviderGateway | None = None,
                    settings: Settings = DEFAULTS) -> list[dict]:
    flag = store.get_flag(flag_id)
    if not flag:
        raise LookupError("flag not found")
    payment = store.get_payment(flag["id"])
    results = [r.to_dict() for r in run_checks(payment, store, gateway, settings)]
    store.save_checks(flag_id, results)
    return results


def validate_outcome(outcome: str, evidence: list[str], confirmed_by: str) -> None:
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of: {', '.join(OUTCOMES)}")
    if not confirmed_by or not str(confirmed_by).strip():
        raise ValueError("confirmed_by is required")
    unknown = set(evidence) - set(EVIDENCE)
    if unknown:
        raise ValueError(f"unknown evidence: {', '.join(sorted(unknown))}")
    if outcome == OUTCOME_GENUINE and not (set(evidence) - WEAK_EVIDENCE):
        raise ValueError("An SMS or screenshot alone cannot confirm a payment as genuine. "
                         "Check your provider statement or float balance first.")


def set_outcome(flag_id: int, store: Store, outcome: str, confirmed_by: str,
                evidence: list[str] | None = None, note: str | None = None) -> dict:
    evidence = list(dict.fromkeys(evidence or []))
    validate_outcome(outcome, evidence, confirmed_by)
    flag = store.get_flag(flag_id)
    if not flag:
        raise LookupError("flag not found")
    if flag["tier"] == "Legitimate" and flag["status"] != STATUS_PENDING:
        raise ValueError("This payment was not flagged; there is nothing to confirm.")
    store.set_outcome(flag_id, outcome, (note or "").strip() or None, str(confirmed_by).strip(), evidence)
    return store.get_flag(flag_id)
