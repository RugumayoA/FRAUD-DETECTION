"""Read the details out of a mobile-money SMS so the owner does not have to retype them.

This only FILLS IN THE FORM. An SMS is never evidence that a payment is real: fake SMS
messages are a common trick and can quote any amount, ID or balance. In particular the
balance quoted in the message is returned for display only and is never used as the
business's own balance (the owner must check that themselves, e.g. *165# or the app).

Parsing is keyword-based, not tied to one exact template, because provider wording varies
and changes. It was written against a real MTN "You have sent ..." message; the
"received ... from" wording is handled generically and has not been checked against real
received-payment messages yet. Anything not found is returned as None.
"""
from __future__ import annotations

import re
from typing import Optional

_MONEY = r"(?:UGX|USh|Ushs?|Shs?)\.?\s*([\d,]+(?:\.\d+)?)"
_RECEIVED = re.compile(r"\b(received|receive|credited|deposited to your)\b", re.I)
_SENT = re.compile(r"\b(sent|paid|transferred|withdrawn|you have bought|debited)\b", re.I)
_FEE = re.compile(r"\bfee\b\s*(?:is|of|:)?\s*" + _MONEY, re.I)
_BALANCE = re.compile(r"\bbal(?:ance)?\b[^\d]{0,40}?" + _MONEY, re.I)
_TXN = re.compile(r"\b(?:transaction\s*id|trans(?:action)?\.?\s*id|txn\s*id|tid|financial\s*transaction\s*id|ref(?:erence)?)"
                  r"\s*(?:is|no\.?|:)?\s*([A-Z0-9][A-Z0-9.\-]{4,})", re.I)
_PHONE = re.compile(r"(?<!\d)(?:\+?256|0)(7\d{8})(?!\d)")
_NAME_AFTER_PHONE = re.compile(r"(?:\+?256|0)7\d{8}\s*[,(]?\s*([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)*)")
_NAME_AFTER_FROM = re.compile(r"\bfrom\s+([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)*)")
_DATETIME = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}:\d{2})|(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\s+(\d{1,2}:\d{2})")
_STOPWORDS = {"Fee", "Transaction", "Your", "Thank", "Reason", "Message", "Ref", "Reference", "ID", "Balance", "New"}


def _num(s: Optional[str]) -> Optional[float]:
    return float(s.replace(",", "")) if s else None


def _clean_name(n: Optional[str]) -> Optional[str]:
    if not n:
        return None
    words = []
    for w in n.split():
        if w in _STOPWORDS:
            break
        words.append(w)
    return " ".join(words) or None


def parse_sms(text: str) -> dict:
    text = " ".join((text or "").split())
    out = {"direction": "unknown", "amount": None, "fee": None, "balance_in_sms": None,
           "reference": None, "provider": None, "phone": None, "name": None,
           "timestamp": None, "warnings": []}
    if not text:
        out["warnings"].append("The message is empty.")
        return out

    low = text.lower()
    if "airtel" in low:
        out["provider"] = "Airtel Money"
    elif "mtn" in low or "momo" in low or "y'ello" in low or "yello" in low:
        out["provider"] = "MTN MoMo"

    rec, sent = _RECEIVED.search(text), _SENT.search(text)
    first = min((m for m in (rec, sent) if m), key=lambda m: m.start(), default=None)
    if first is rec and rec:
        out["direction"] = "received"
    elif first is sent and sent:
        out["direction"] = "sent"

    # Amount: the first money figure after the direction word that is not the fee or balance.
    skip = {m.start(1) for m in _FEE.finditer(text)} | {m.start(1) for m in _BALANCE.finditer(text)}
    start = first.start() if first else 0
    for m in re.finditer(_MONEY, text, re.I):
        if m.start() >= start and m.start(1) not in skip:
            out["amount"] = _num(m.group(1))
            break

    fee = _FEE.search(text)
    out["fee"] = _num(fee.group(1)) if fee else None
    bal = _BALANCE.search(text)
    out["balance_in_sms"] = _num(bal.group(1)) if bal else None
    txn = _TXN.search(text)
    out["reference"] = txn.group(1).rstrip(".") if txn else None

    ph = _PHONE.search(text)
    if ph:
        out["phone"] = "0" + ph.group(1)      # one local format, so the same payer always matches
    nm = _NAME_AFTER_PHONE.search(text) or (_NAME_AFTER_FROM.search(text) if out["direction"] == "received" else None)
    out["name"] = _clean_name(nm.group(1)) if nm else None

    dt = _DATETIME.search(text)
    if dt:
        if dt.group(1):
            out["timestamp"] = f"{dt.group(1)}T{int(dt.group(2).split(':')[0]):02d}:{dt.group(2).split(':')[1]}"
        else:
            d, mo, y, hm = dt.group(3), dt.group(4), dt.group(5), dt.group(6)
            y = ("20" + y) if len(y) == 2 else y
            h, mi = hm.split(":")
            out["timestamp"] = f"{y}-{int(mo):02d}-{int(d):02d}T{int(h):02d}:{mi}"

    if out["direction"] == "sent":
        out["warnings"].append("This is money you sent, not a payment you received.")
    elif out["direction"] == "unknown":
        out["warnings"].append("Could not tell whether this money was received or sent.")
    if out["amount"] is None:
        out["warnings"].append("No amount found.")
    if not out["phone"]:
        out["warnings"].append("No phone number found; enter the payer yourself.")
    return out
