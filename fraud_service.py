"""Experimental ML signal: the saved Decision Tree (momtsim_business_tree_v4.pkl).

FraudScorer computes the 8 history features the tree was trained on (notebook
cell 10 method) from the business's OWN earlier payments, and scores them.

The model is informational only. On the MoMTSim benchmark it performed at chance
level (test ROC-AUC 0.539), so its output is stored next to the rule result as
"experimental model" and does not change the tier unless USE_ML_IN_TIER is on.
The model is loaded unmodified: no thresholds are edited here.
"""
from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from rules import Payment  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE / "momtsim_business_tree_v4.pkl"
MODEL_LABEL = "experimental model"

FEATURE_TEXT = {
    "amount": "amount", "hour": "hour of day", "pair_prior_n": "earlier payments from this payer",
    "payer_is_new": "payer is new", "amt_vs_payer_avg": "amount vs this payer's average",
    "hours_since_payer": "hours since this payer last paid", "rec_prev_hour_txns": "your payments in the previous hour",
    "amt_vs_rec_avg": "amount vs your average payment",
}


def _hour_no(dt: datetime, tz) -> int:
    """Whole-hour index in local time, so 'earlier hours only' matches the notebook's steps."""
    local = dt.astimezone(tz)
    return int((local.replace(tzinfo=None) - datetime(1970, 1, 1)).total_seconds() // 3600)


def _ratio(amount: float, total: float, n: int) -> float:
    if not n:
        return -1.0
    avg = total / n
    if avg == 0:
        return -1.0
    return round(amount / avg, 4)


class FraudScorer:
    def __init__(self, bundle_path: Path | str = DEFAULT_BUNDLE):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # sklearn version warning: saved with 1.6.1
            bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.features: list[str] = bundle["features"]
        self.thresholds: dict = bundle["thresholds"]
        self.name = Path(bundle_path).stem
        self.sklearn_version = bundle.get("sklearn_version")

    # ------------------------------------------------------------ features
    @staticmethod
    def features_for(payment: Payment, history: Iterable[Payment], tz) -> dict:
        """The 8 model inputs, from this business's payments in earlier hours only.

        -1 means "no history", as in training.
        """
        b = _hour_no(payment.timestamp, tz)
        earlier = [h for h in history if h.business_id == payment.business_id
                   and _hour_no(h.timestamp, tz) < b and (payment.id is None or h.id != payment.id)]
        mine = [h for h in earlier if h.payer_id == payment.payer_id]
        last = max((_hour_no(h.timestamp, tz) for h in mine), default=None)
        return {
            "amount": float(payment.amount),
            "hour": payment.timestamp.astimezone(tz).hour,
            "pair_prior_n": len(mine),
            "payer_is_new": 0 if mine else 1,
            "amt_vs_payer_avg": _ratio(payment.amount, sum(h.amount for h in mine), len(mine)),
            "hours_since_payer": -1 if last is None else b - last,
            "rec_prev_hour_txns": sum(1 for h in earlier if _hour_no(h.timestamp, tz) == b - 1),
            "amt_vs_rec_avg": _ratio(payment.amount, sum(h.amount for h in earlier), len(earlier)),
        }

    # ------------------------------------------------------------ scoring
    def score(self, features: dict) -> dict:
        missing = [f for f in self.features if f not in features]
        if missing:
            raise ValueError(f"missing features: {missing}")
        row = {f: float(features[f]) for f in self.features}
        X = np.array([[row[f] for f in self.features]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")     # fitted on a DataFrame; an array is equivalent
            p = float(self.model.predict_proba(X)[0, 1])
            leaf = int(self.model.apply(X)[0])
            nodes = self.model.decision_path(X).indices
        tree = self.model.tree_
        path, reasons = [], []
        for node in nodes:
            if node == leaf:
                continue
            name = self.features[tree.feature[node]]
            thr = float(tree.threshold[node])
            op = "<=" if row[name] <= thr else ">"
            path.append({"feature": name, "value": row[name], "op": op, "threshold": thr})
            reasons.append(f"{FEATURE_TEXT.get(name, name)} {row[name]:g} {'≤' if op == '<=' else '>'} {thr:,.2f}")
        tier = ("high" if p >= self.thresholds["high_risk"] else
                "review" if p >= self.thresholds["flag"] else "legit")
        return {"model": self.name, "label": MODEL_LABEL, "probability": p,
                "flagged": p >= self.thresholds["flag"], "tier": tier, "leaf": leaf,
                "training_rows_in_leaf": int(tree.n_node_samples[leaf]),
                "path": path, "reasons": reasons}

    def score_payment(self, payment: Payment, history: Iterable[Payment], tz) -> dict:
        features = self.features_for(payment, list(history), tz)
        return {**self.score(features), "features": features}


_default: Optional[FraudScorer] = None


def default_scorer() -> Optional[FraudScorer]:
    """Shared scorer, or None if the model file cannot be loaded (the rules still work)."""
    global _default
    if _default is None:
        try:
            _default = FraudScorer()
        except Exception:  # noqa: BLE001 - the ML signal is optional
            return None
    return _default
