"""Retrain the fraud decision tree WITHOUT customer features (v5).

Same method as mobile_money_fraud_benchmark_v4.ipynb, with one change: the model only
sees `amount` and `hour`. The customer-history features (pair_prior_n, payer_is_new,
amt_vs_payer_avg, hours_since_payer) and the recipient-history features are dropped.

Steps copied from the notebook:
  cell 8   clean: drop exact duplicates, rows missing essentials, negative amounts
  cell 10  hour = step % 24
  cell 12  keep TRANSFER rows only
  cell 17  split by step: first 65% of steps train, next 17% validation, rest test
  cell 21  max_depth: smallest depth within 0.002 of the best validation ROC-AUC
  cell 23  leaf/split/class_weight grid: within 0.0005 of best AUC, largest leaf, best F1
  cell 38  flag threshold 0.5; high-risk = lowest leaf score reaching 95% precision,
           else the highest leaf score

Run:  python train_v5.py
Writes momtsim_amount_hour_tree_v5.pkl and model_v5_nodes.json (the tree for index.html).
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
RANDOM_STATE = 42
FEATURES = ["amount", "hour"]
TARGET = "isFraud"

# load + clean without pandas (same rules as the notebook)
seen, rows = set(), []
with open(HERE / "synthetic_mobile_money_transaction_dataset.csv", newline="") as fh:
    rd = csv.reader(fh)
    head = next(rd)
    ix = {h: i for i, h in enumerate(head)}
    for r in rd:
        key = tuple(r)
        if key in seen:                               # drop exact duplicates
            continue
        seen.add(key)
        if any(r[ix[c]] == "" for c in ["step", "transactionType", "amount", "initiator", "recipient", TARGET]):
            continue
        if r[ix["transactionType"]] != "TRANSFER" or r[ix[TARGET]] not in ("0", "1"):
            continue
        amt = float(r[ix["amount"]])
        if amt < 0:
            continue
        rows.append((int(float(r[ix["step"]])), amt, int(r[ix[TARGET]])))
del seen
arr = np.array(rows, dtype=float)
del rows
arr = arr[np.argsort(arr[:, 0], kind="stable")]
step, amount, y_all = arr[:, 0].astype(int), arr[:, 1], arr[:, 2].astype(int)
X_all = np.column_stack([amount, step % 24])
print(f"TRANSFER rows: {len(y_all):,} | fraud rate {y_all.mean():.2%}")

steps = np.sort(np.unique(step))
train_end, val_end = steps[int(len(steps) * 0.65)], steps[int(len(steps) * 0.82)]
parts = {"train": step <= train_end, "val": (step > train_end) & (step <= val_end), "test": step > val_end}
X = {k: X_all[m] for k, m in parts.items()}
Y = {k: y_all[m] for k, m in parts.items()}
for k, m in parts.items():
    print(f"{k:5} rows={m.sum():,} fraud={Y[k].mean():.2%} steps {step[m].min()}-{step[m].max()}")

def auc(m, k):
    return roc_auc_score(Y[k], m.predict_proba(X[k])[:, 1])

def fit(depth, leaf, split=2, weight="balanced"):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, min_samples_split=split,
                                  class_weight=weight, random_state=RANDOM_STATE).fit(X["train"], Y["train"])

# depth (cell 21)
depth_rows = [(d, auc(fit(d, 100), "val")) for d in [1, 2, 3, 4, 5, 6, 8, 10, 14, 20]]
best = max(a for _, a in depth_rows)
depth = min(d for d, a in depth_rows if a >= best - 0.002)
print("validation AUC by depth:", ", ".join(f"{d}:{a:.4f}" for d, a in depth_rows), "-> depth", depth)

# leaf / split / class weight (cell 23)
grid = []
for leaf in [10, 100, 1000, 5000, 20000]:
    for split in [2, 1000]:
        for weight in [None, "balanced"]:
            m = fit(depth, leaf, split, weight)
            grid.append(dict(leaf=leaf, split=split, weight=weight, auc=auc(m, "val"),
                             f1=f1_score(Y["val"], m.predict(X["val"]))))
top = max(r["auc"] for r in grid)
ok = sorted([r for r in grid if r["auc"] >= top - 0.0005], key=lambda r: (-r["leaf"], -r["f1"]))[0]
leaf, split, weight = ok["leaf"], ok["split"], ok["weight"]
print(f"chosen: depth={depth} leaf={leaf} split={split} class_weight={weight}")

model = fit(depth, leaf, split, weight)

# thresholds on validation (cell 38)
FLAG = 0.5
val_prob = model.predict_proba(X["val"])[:, 1]
high = None
for t in np.sort(np.unique(val_prob)):
    if t < FLAG:
        continue
    flagged = val_prob >= t
    if flagged.sum() and precision_score(Y["val"], flagged.astype(int), zero_division=0) >= 0.95:
        high = float(t)
        break
if high is None:
    high = float(val_prob.max())
    print("95% precision not reached on validation; high risk = highest leaf score")

# test, used once
test_prob = model.predict_proba(X["test"])[:, 1]
test_pred = (test_prob >= FLAG).astype(int)
print(f"\nTEST  ROC-AUC {roc_auc_score(Y["test"], test_prob):.3f} | PR-AUC "
      f"{average_precision_score(Y["test"], test_prob):.3f} | precision "
      f"{precision_score(Y["test"], test_pred, zero_division=0):.3f} | recall "
      f"{recall_score(Y["test"], test_pred, zero_division=0):.3f} | flagged {test_pred.mean():.1%} "
      f"| fraud rate {Y["test"].mean():.1%}")
print(f"thresholds: flag {FLAG} | high risk {high:.4f}")
print("importance:", dict(zip(FEATURES, np.round(model.feature_importances_, 3))))
print(export_text(model, feature_names=FEATURES, show_weights=False))

bundle = {
    "model": model, "features": FEATURES,
    "params": {"max_depth": depth, "min_samples_leaf": leaf, "min_samples_split": split,
               "class_weight": weight, "random_state": RANDOM_STATE},
    "thresholds": {"flag": FLAG, "high_risk": high},
    "labels": {0: "Legitimate", 1: "Fraud"},
    "feature_notes": {"hour": "step % 24 (one step = one hour)",
                      "excluded": "customer history, recipient history, balances, IDs, raw step"},
    "scope": "MoMTSim TRANSFER rows. Retrained without customer features. A flag prompts review.",
    "sklearn_version": sklearn.__version__,
}
joblib.dump(bundle, HERE / "momtsim_amount_hour_tree_v5.pkl")

t = model.tree_
nodes = []
for i in range(t.node_count):
    if t.children_left[i] == -1:
        v = t.value[i][0]
        nodes.append({"p": float(v[1] / v.sum()), "n": int(t.n_node_samples[i])})
    else:
        nodes.append({"f": int(t.feature[i]), "t": float(t.threshold[i]),
                      "l": int(t.children_left[i]), "r": int(t.children_right[i])})
(HERE / "model_v5_nodes.json").write_text(json.dumps({"features": FEATURES, "nodes": nodes,
                                                       "thresholds": {"flag": FLAG, "high": high}}))
print("saved momtsim_amount_hour_tree_v5.pkl and model_v5_nodes.json")
