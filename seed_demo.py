"""Load demo payments from MoMTSim into the database.

Uses data/agent_4678255812357278.csv: every transfer received by one MoMTSim account,
treated as one business. MoMTSim has no dates, only `step` (1 step = 1 hour), so the
times are SIMULATED: steps are laid out hour by hour ending yesterday, and payments in
the same step are spread evenly across that hour. The business's own balance before and
after comes from the dataset's recipient balance columns (oldBalRecipient/newBalRecipient).
References are generated (MoMTSim has none). The dataset's isFraud label is NOT loaded:
outcomes are set by the owner through the confirmation workflow.

Usage:
    python seed_demo.py                       # business "demo-agent"
    python seed_demo.py --business my-shop --csv path/to/momtsim_rows.csv
Refuses to load into a business that already has payments (nothing is ever deleted).
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from monitor import business_settings, record_payment
from rules import Payment
from storage import Store

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--business", default="demo-agent")
    ap.add_argument("--csv", default=str(HERE / "data" / "agent_4678255812357278.csv"))
    args = ap.parse_args()

    store = Store()
    if store.list_flags(business_id=args.business, limit=1):
        raise SystemExit(f"Business '{args.business}' already has payments; choose another --business name.")

    with open(args.csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["transactionType"] == "TRANSFER"]
    if not rows:
        raise SystemExit("No TRANSFER rows in the file.")
    tz = business_settings(store, args.business).tz()
    last_step = max(int(r["step"]) for r in rows)
    start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=math.ceil((last_step + 1) / 24))
    by_step = defaultdict(list)
    for r in rows:
        by_step[int(r["step"])].append(r)

    tiers = defaultdict(int)
    for step in sorted(by_step):
        group = by_step[step]
        for i, r in enumerate(group):
            ts = start + timedelta(hours=step, minutes=60 * i / len(group))
            p = Payment(business_id=args.business, amount=float(r["amount"]), timestamp=ts,
                        payer_id=r["initiator"], reference=f"MS{step:03d}-{i + 1:02d}",
                        provider="MoMTSim (synthetic)",
                        balance_before=float(r["oldBalRecipient"]), balance_after=float(r["newBalRecipient"]))
            tiers[record_payment(store, p, source="seed:momtsim")["tier"]] += 1
    print(f"Loaded {len(rows)} payments into business '{args.business}' ({store.path}).")
    print("Tiers:", dict(tiers))
    print("Times are simulated from MoMTSim steps; see the docstring.")


if __name__ == "__main__":
    main()
