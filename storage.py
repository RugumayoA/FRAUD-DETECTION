"""Storage: PostgreSQL when DATABASE_URL is set (e.g. on Render), otherwise SQLite.

No ORM. Queries are written once with "?" placeholders and portable SQL; the Postgres
adapter below converts the placeholders and the schema types.

Tables
  payments           one row per payment received
  flags              the assessment of each payment: tier, rule results, ML signal,
                     confirmation status/outcome. One row per payment.
  flag_events        append-only audit log of everything done to a flag
  business_settings  per-business threshold overrides (JSON)
  subscriptions      one row per organisation (business_id): plan, status, trial/paid dates,
                     usage this period. See billing.py.
  billing_payments   subscription payments requested from the payment provider (billing history)
  enterprise_enquiries  "Contact us" requests for the Enterprise plan

The schema is only ever CREATED (IF NOT EXISTS); nothing is dropped or altered.
There are deliberately no delete functions: flagged payments are kept forever.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from rules import Payment

DATABASE_URL = os.environ.get("DATABASE_URL") or None
DEFAULT_DB = Path(os.environ.get("FRAUD_DB", Path(__file__).resolve().parent / "fraud_monitor.db"))

STATUS_PENDING = "Pending confirmation"
STATUS_NOT_FLAGGED = "Not flagged"
STATUS_CLOSED = "Closed"
OUTCOME_GENUINE = "Confirmed genuine"
OUTCOME_FRAUD = "Confirmed fraud"

SCHEMA = """
CREATE TABLE IF NOT EXISTS payments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    business_id     TEXT NOT NULL,
    amount          REAL NOT NULL CHECK (amount >= 0),
    timestamp       TEXT NOT NULL,          -- UTC ISO-8601
    payer_id        TEXT NOT NULL,
    reference       TEXT,
    provider        TEXT,
    expected_amount REAL,
    balance_before  REAL,                   -- the business's own float/wallet balance
    balance_after   REAL,
    source          TEXT NOT NULL DEFAULT 'api',
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_payments_business_time ON payments (business_id, timestamp);
CREATE INDEX IF NOT EXISTS ix_payments_reference ON payments (business_id, reference);

CREATE TABLE IF NOT EXISTS flags (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    payment_id      INTEGER NOT NULL UNIQUE REFERENCES payments(id),
    tier            TEXT NOT NULL,
    rules           TEXT NOT NULL,          -- JSON: every rule result with reason
    features        TEXT,                   -- JSON: the 8 model features at flag time
    ml_probability  REAL,                   -- experimental model, nullable
    ml_reasons      TEXT,                   -- JSON, nullable
    settings        TEXT,                   -- JSON: thresholds used for this assessment
    created_at      TEXT NOT NULL,
    status          TEXT NOT NULL,          -- Pending confirmation / Not flagged / Closed
    outcome         TEXT,                   -- Confirmed genuine / Confirmed fraud
    outcome_note    TEXT,
    evidence        TEXT,                   -- JSON list of evidence types the owner relied on
    confirmed_by    TEXT,
    confirmed_at    TEXT,
    checks          TEXT,                   -- JSON: latest confirmation-check results
    checks_at       TEXT
);
CREATE INDEX IF NOT EXISTS ix_flags_status ON flags (status, tier);

CREATE TABLE IF NOT EXISTS flag_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    flag_id  INTEGER NOT NULL REFERENCES flags(id),
    event    TEXT NOT NULL,
    detail   TEXT,
    at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS business_settings (
    business_id TEXT PRIMARY KEY,
    overrides   TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    business_id                   TEXT PRIMARY KEY,
    plan                          TEXT NOT NULL,          -- plan id from plans.toml
    status                        TEXT NOT NULL,          -- trialing / active / past_due / expired
    trial_end                     TEXT,                   -- UTC ISO
    paid_until                    TEXT,                   -- UTC ISO; NULL until a payment is confirmed
    current_period_start          TEXT NOT NULL,          -- usage period (monthly limit)
    current_period_end            TEXT NOT NULL,
    transactions_used_this_period INTEGER NOT NULL DEFAULT 0,
    created_at                    TEXT NOT NULL,
    updated_at                    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS billing_payments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    business_id   TEXT NOT NULL,
    plan          TEXT NOT NULL,
    amount_ugx    INTEGER NOT NULL,
    phone         TEXT NOT NULL,
    network       TEXT NOT NULL,
    reference     TEXT NOT NULL UNIQUE,                  -- ours, sent to the provider
    provider      TEXT NOT NULL,
    provider_ref  TEXT,                                  -- the provider's id for the request
    status        TEXT NOT NULL,                         -- pending / confirmed / failed
    detail        TEXT,
    created_at    TEXT NOT NULL,
    confirmed_at  TEXT,
    covers_from   TEXT,
    covers_to     TEXT
);
CREATE INDEX IF NOT EXISTS ix_billing_payments_business ON billing_payments (business_id, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS ux_billing_payments_provider_ref ON billing_payments (provider, provider_ref);

CREATE TABLE IF NOT EXISTS enterprise_enquiries (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    business_id      TEXT,
    name             TEXT NOT NULL,
    organisation     TEXT NOT NULL,
    phone            TEXT NOT NULL,
    email            TEXT NOT NULL,
    expected_monthly_volume INTEGER NOT NULL,
    message          TEXT,
    created_at       TEXT NOT NULL
);
"""

SUBSCRIPTION_STATE = ("plan", "status", "trial_end", "paid_until", "current_period_start",
                      "current_period_end", "transactions_used_this_period")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def from_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _pg_schema(schema: str) -> str:
    schema = schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
    return re.sub(r"\bREAL\b", "DOUBLE PRECISION", schema)   # Postgres REAL is only single precision


class _Conn:
    """One open connection: runs "?"-style SQL on SQLite or Postgres."""

    def __init__(self, raw, pg: bool):
        self.raw, self.pg = raw, pg

    def execute(self, sql: str, args=()):
        if self.pg:
            return self.raw.execute(sql.replace("?", "%s"), tuple(args))
        return self.raw.execute(sql, args)

    def insert(self, sql: str, args=()) -> int:
        """Run an INSERT and return the new row's id."""
        if self.pg:
            return self.execute(sql + " RETURNING id", args).fetchone()["id"]
        return self.execute(sql, args).lastrowid


class Store:
    def __init__(self, path: Path | str | None = None, url: str | None = None):
        """Store(path) always uses that SQLite file. Store() uses DATABASE_URL if set, else FRAUD_DB."""
        if path is None and url is None:
            url = DATABASE_URL
        self.url = url
        self._pool = None
        self._pool_pid = None
        self._mem = None
        if url:
            import psycopg
            self.path = "postgres (DATABASE_URL)"          # never expose the URL: it holds the password
            # Create the schema over a plain connection. The pool is NOT opened here: gunicorn
            # (with --preload, as on Render) imports the app in a parent process and then forks
            # workers, and a pool's background threads do not survive a fork. See _get_pool().
            with psycopg.connect(url) as raw:
                raw.execute("SELECT pg_advisory_xact_lock(4678255812)")   # one process creates the schema at a time
                raw.execute(_pg_schema(SCHEMA))                          # several statements, no parameters
        else:
            self.path = str(path if path is not None else DEFAULT_DB)
            if self.path == ":memory:":
                self._mem = sqlite3.connect(":memory:", check_same_thread=False)
            with self.conn() as c:
                c.raw.executescript(SCHEMA)

    def _get_pool(self):
        """The connection pool of THIS process, opened on first use (one per gunicorn worker)."""
        if self._pool is None or self._pool_pid != os.getpid():
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
            # check=: test each connection before use, so one the server closed while idle is replaced
            self._pool = ConnectionPool(self.url, min_size=1, max_size=5, kwargs={"row_factory": dict_row},
                                        check=ConnectionPool.check_connection, max_idle=300, open=True)
            self._pool_pid = os.getpid()
        return self._pool

    @contextmanager
    def conn(self):
        if self.url:
            with self._get_pool().connection() as raw:   # commits on success, rolls back on error
                yield _Conn(raw, pg=True)
            return
        c = self._mem or sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield _Conn(c, pg=False)
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            if self._mem is None:
                c.close()

    # ------------------------------------------------------------ payments
    def add_payment(self, p: Payment, source: str = "api") -> int:
        with self.conn() as c:
            return c.insert(
                "INSERT INTO payments (business_id, amount, timestamp, payer_id, reference, provider, "
                "expected_amount, balance_before, balance_after, source, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (p.business_id, p.amount, to_iso(p.timestamp), p.payer_id, p.reference, p.provider,
                 p.expected_amount, p.balance_before, p.balance_after, source, now_iso()))

    @staticmethod
    def _payment(row) -> Payment:
        return Payment(business_id=row["business_id"], amount=row["amount"], timestamp=from_iso(row["timestamp"]),
                       payer_id=row["payer_id"], reference=row["reference"], expected_amount=row["expected_amount"],
                       balance_before=row["balance_before"], balance_after=row["balance_after"],
                       provider=row["provider"], id=row["id"])

    def get_payment(self, payment_id: int) -> Optional[Payment]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM payments WHERE id = ?", (payment_id,)).fetchone()
        return self._payment(row) if row else None

    def history(self, business_id: str, before: datetime, days: Optional[float] = None) -> list[Payment]:
        """The business's payments strictly before `before` (optionally only the last `days`)."""
        sql, args = "SELECT * FROM payments WHERE business_id = ? AND timestamp < ?", [business_id, to_iso(before)]
        if days is not None:
            from datetime import timedelta
            sql += " AND timestamp >= ?"
            args.append(to_iso(before - timedelta(days=days)))
        with self.conn() as c:
            return [self._payment(r) for r in c.execute(sql + " ORDER BY timestamp", args)]

    def reference_used_elsewhere(self, business_id: str, reference: str, exclude_payment_id: int) -> list[int]:
        with self.conn() as c:
            return [r["id"] for r in c.execute(
                "SELECT id FROM payments WHERE business_id = ? AND reference = ? AND id != ? ORDER BY id",
                (business_id, reference, exclude_payment_id))]

    # ------------------------------------------------------------ flags
    def add_flag(self, payment_id: int, tier: str, rules: list, status: str, features: Optional[dict],
                 ml: Optional[dict], settings: dict) -> int:
        with self.conn() as c:
            fid = c.insert(
                "INSERT INTO flags (payment_id, tier, rules, features, ml_probability, ml_reasons, settings, "
                "created_at, status) VALUES (?,?,?,?,?,?,?,?,?)",
                (payment_id, tier, json.dumps(rules), json.dumps(features) if features is not None else None,
                 ml["probability"] if ml else None, json.dumps(ml["reasons"]) if ml else None,
                 json.dumps(settings), now_iso(), status))
            c.execute("INSERT INTO flag_events (flag_id, event, detail, at) VALUES (?,?,?,?)",
                      (fid, "assessed", json.dumps({"tier": tier, "status": status}), now_iso()))
            return fid

    def get_flag(self, flag_id: int) -> Optional[dict]:
        rows = self.list_flags(flag_id=flag_id)
        return rows[0] if rows else None

    def list_flags(self, business_id: Optional[str] = None, tier: Optional[str] = None,
                   status: Optional[str] = None, date_from: Optional[str] = None, date_to: Optional[str] = None,
                   flagged_only: bool = False, flag_id: Optional[int] = None, payment_id: Optional[int] = None,
                   limit: int = 5000) -> list[dict]:
        """Payments joined with their assessment. date_from/date_to are UTC ISO bounds (to is exclusive)."""
        sql = ("SELECT p.*, f.id AS flag_id, f.tier, f.rules, f.features, f.ml_probability, f.ml_reasons, "
               "f.created_at AS flagged_at, f.status, f.outcome, f.outcome_note, f.evidence, f.confirmed_by, "
               "f.confirmed_at, f.checks, f.checks_at FROM payments p JOIN flags f ON f.payment_id = p.id WHERE 1=1")
        args: list = []
        for cond, val in (("p.business_id = ?", business_id), ("f.tier = ?", tier), ("f.status = ?", status),
                          ("p.timestamp >= ?", date_from), ("p.timestamp < ?", date_to), ("f.id = ?", flag_id),
                          ("p.id = ?", payment_id)):
            if val is not None and val != "":
                sql += f" AND {cond}"
                args.append(val)
        if flagged_only:
            sql += " AND f.tier != 'Legitimate'"
        sql += " ORDER BY p.timestamp DESC, p.id DESC LIMIT ?"
        args.append(limit)
        with self.conn() as c:
            rows = c.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("rules", "features", "ml_reasons", "evidence", "checks"):
                d[k] = json.loads(d[k]) if d[k] else None
            out.append(d)
        return out

    def save_checks(self, flag_id: int, checks: list[dict]) -> None:
        with self.conn() as c:
            c.execute("UPDATE flags SET checks = ?, checks_at = ? WHERE id = ?", (json.dumps(checks), now_iso(), flag_id))
            c.execute("INSERT INTO flag_events (flag_id, event, detail, at) VALUES (?,?,?,?)",
                      (flag_id, "checks_run", json.dumps(checks), now_iso()))

    def set_outcome(self, flag_id: int, outcome: str, note: Optional[str], confirmed_by: str, evidence: list[str]) -> None:
        with self.conn() as c:
            c.execute("UPDATE flags SET status = ?, outcome = ?, outcome_note = ?, evidence = ?, confirmed_by = ?, "
                      "confirmed_at = ? WHERE id = ?",
                      (STATUS_CLOSED, outcome, note, json.dumps(evidence), confirmed_by, now_iso(), flag_id))
            c.execute("INSERT INTO flag_events (flag_id, event, detail, at) VALUES (?,?,?,?)",
                      (flag_id, "outcome_set", json.dumps({"outcome": outcome, "note": note, "by": confirmed_by,
                                                           "evidence": evidence}), now_iso()))

    def events(self, flag_id: int) -> list[dict]:
        with self.conn() as c:
            return [{**dict(r), "detail": json.loads(r["detail"]) if r["detail"] else None}
                    for r in c.execute("SELECT * FROM flag_events WHERE flag_id = ? ORDER BY id", (flag_id,))]

    def summary(self, business_id: str) -> dict:
        with self.conn() as c:
            row = c.execute(
                "SELECT COUNT(*) AS payments, "
                "SUM(CASE WHEN f.tier != 'Legitimate' THEN 1 ELSE 0 END) AS flagged, "
                "SUM(CASE WHEN f.tier = 'High risk' THEN 1 ELSE 0 END) AS high, "
                "SUM(CASE WHEN f.status = ? THEN 1 ELSE 0 END) AS pending, "
                "SUM(CASE WHEN f.outcome = ? THEN 1 ELSE 0 END) AS fraud, "
                "SUM(CASE WHEN f.outcome = ? THEN 1 ELSE 0 END) AS genuine "
                "FROM payments p JOIN flags f ON f.payment_id = p.id WHERE p.business_id = ?",
                (STATUS_PENDING, OUTCOME_FRAUD, OUTCOME_GENUINE, business_id)).fetchone()
        return {k: int(row[k] or 0) for k in row.keys()}

    # ------------------------------------------------------------ settings
    def get_overrides(self, business_id: str) -> dict:
        with self.conn() as c:
            row = c.execute("SELECT overrides FROM business_settings WHERE business_id = ?", (business_id,)).fetchone()
        return json.loads(row["overrides"]) if row else {}

    def save_overrides(self, business_id: str, overrides: dict) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO business_settings (business_id, overrides, updated_at) VALUES (?,?,?) "
                      "ON CONFLICT(business_id) DO UPDATE SET overrides = excluded.overrides, updated_at = excluded.updated_at",
                      (business_id, json.dumps(overrides), now_iso()))

    def businesses(self) -> list[str]:
        with self.conn() as c:
            return [r["business_id"] for r in c.execute("SELECT DISTINCT business_id FROM payments ORDER BY business_id")]

    # ------------------------------------------------------------ subscriptions (see billing.py)
    def get_subscription(self, business_id: str) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM subscriptions WHERE business_id = ?", (business_id,)).fetchone()
        return dict(row) if row else None

    def create_subscription(self, sub: dict) -> None:
        """Insert if the organisation has none yet (a concurrent first request is harmless)."""
        with self.conn() as c:
            c.execute("INSERT INTO subscriptions (business_id, " + ", ".join(SUBSCRIPTION_STATE) +
                      ", created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT (business_id) DO NOTHING",
                      (sub["business_id"], *[sub[k] for k in SUBSCRIPTION_STATE], now_iso(), now_iso()))

    def save_subscription(self, sub: dict) -> None:
        with self.conn() as c:
            c.execute("UPDATE subscriptions SET " + ", ".join(f"{k} = ?" for k in SUBSCRIPTION_STATE) +
                      ", updated_at = ? WHERE business_id = ?",
                      (*[sub[k] for k in SUBSCRIPTION_STATE], now_iso(), sub["business_id"]))

    def reserve_usage(self, business_id: str, period_start: str, n: int, limit: Optional[int]) -> bool:
        """Atomically add n to this period's usage if it stays within limit (None = unlimited)."""
        sql = ("UPDATE subscriptions SET transactions_used_this_period = transactions_used_this_period + ?, "
               "updated_at = ? WHERE business_id = ? AND current_period_start = ?")
        args: list = [n, now_iso(), business_id, period_start]
        if limit is not None:
            sql += " AND transactions_used_this_period + ? <= ?"
            args += [n, limit]
        with self.conn() as c:
            return c.execute(sql, args).rowcount == 1

    def release_usage(self, business_id: str, period_start: str, n: int) -> None:
        """Give back a reservation whose payments were not recorded."""
        with self.conn() as c:
            c.execute("UPDATE subscriptions SET transactions_used_this_period = "
                      "CASE WHEN transactions_used_this_period > ? THEN transactions_used_this_period - ? ELSE 0 END, "
                      "updated_at = ? "
                      "WHERE business_id = ? AND current_period_start = ?",
                      (n, n, now_iso(), business_id, period_start))

    # ------------------------------------------------------------ billing payments
    def add_billing_payment(self, row: dict) -> int:
        cols = ("business_id", "plan", "amount_ugx", "phone", "network", "reference", "provider", "status", "detail")
        with self.conn() as c:
            return c.insert(f"INSERT INTO billing_payments ({', '.join(cols)}, created_at) VALUES ({','.join('?' * len(cols))},?)",
                            (*[row.get(k) for k in cols], now_iso()))

    def update_billing_payment(self, payment_id: int, **fields) -> None:
        allowed = {"provider_ref", "status", "detail", "confirmed_at", "covers_from", "covers_to"}
        if set(fields) - allowed:
            raise ValueError(f"cannot update: {sorted(set(fields) - allowed)}")
        with self.conn() as c:
            c.execute(f"UPDATE billing_payments SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                      (*fields.values(), payment_id))

    def claim_pending_billing_payment(self, payment_id: int) -> bool:
        """pending -> confirmed exactly once, so a repeated callback can never activate twice."""
        with self.conn() as c:
            cur = c.execute("UPDATE billing_payments SET status = 'confirmed', confirmed_at = ? "
                            "WHERE id = ? AND status = 'pending'", (now_iso(), payment_id))
            return cur.rowcount == 1

    def billing_payment(self, payment_id: int) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM billing_payments WHERE id = ?", (payment_id,)).fetchone()
        return dict(row) if row else None

    def billing_payment_by_provider_ref(self, provider: str, provider_ref: str) -> Optional[dict]:
        with self.conn() as c:
            row = c.execute("SELECT * FROM billing_payments WHERE provider = ? AND provider_ref = ?",
                            (provider, provider_ref)).fetchone()
        return dict(row) if row else None

    def billing_payments(self, business_id: str, limit: int = 100) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM billing_payments WHERE business_id = ? ORDER BY id DESC LIMIT ?", (business_id, limit))]

    # ------------------------------------------------------------ enterprise enquiries
    def add_enquiry(self, row: dict) -> int:
        cols = ("business_id", "name", "organisation", "phone", "email", "expected_monthly_volume", "message")
        with self.conn() as c:
            return c.insert(f"INSERT INTO enterprise_enquiries ({', '.join(cols)}, created_at) "
                            f"VALUES ({','.join('?' * len(cols))},?)", (*[row.get(k) for k in cols], now_iso()))
