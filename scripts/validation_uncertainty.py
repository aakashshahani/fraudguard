"""How sure is the validation PR-AUC, and is the model as good on cards it has never seen?

* 95% interval: resample whole cards, not single transactions. Frauds on one card come
  together, so resampling rows would pretend there is more independent evidence than there is.
* new versus returning: the same frozen scores, split by whether the client (card, address
  and account age, see src/uid_features.py) had any earlier transaction.

Validation only. The test split was scored once and is not read here (load_Xy refuses it),
so this says nothing new about the test score. Validation also chose the model and the
threshold, so its score is a little optimistic to begin with.

    python scripts/validation_uncertainty.py      # writes docs/validation_uncertainty.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_prep import PROCESSED_DIR  # noqa: E402
from src.feature_engineering import FEATURES_PARQUET  # noqa: E402
from src.modeling import TARGET, load_Xy  # noqa: E402

RESAMPLES = 1000


def average_precision(y: np.ndarray, p: np.ndarray, weight: np.ndarray | None = None) -> float:
    """PR-AUC as scikit-learn computes it, tied scores counted together, with row weights."""
    w = np.ones(len(y)) if weight is None else weight
    order = np.argsort(-p, kind="mergesort")
    return _ap_sorted(y[order], w[order], _last_of_each_score(p[order]))


def _last_of_each_score(sorted_p: np.ndarray) -> np.ndarray:
    return np.r_[np.flatnonzero(np.diff(sorted_p)), len(sorted_p) - 1]


def _ap_sorted(y: np.ndarray, w: np.ndarray, ends: np.ndarray) -> float:
    tp = np.cumsum(w * y)[ends]
    seen = np.cumsum(w)[ends]
    if tp[-1] == 0:
        return float("nan")
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    return float(np.sum(np.diff(tp, prepend=0.0) * precision) / tp[-1])


def card_bootstrap(y: np.ndarray, p: np.ndarray, card: np.ndarray, resamples: int = RESAMPLES,
                   seed: int = 0) -> tuple[float, float]:
    """95% percentile interval for PR-AUC, drawing cards with replacement."""
    order = np.argsort(-p, kind="mergesort")
    ends = _last_of_each_score(p[order])
    _, member = np.unique(card, return_inverse=True)
    y, member, n = y[order].astype(float), member[order], member.max() + 1
    rng = np.random.default_rng(seed)
    scores = [_ap_sorted(y, np.bincount(rng.integers(0, n, n), minlength=n)[member].astype(float), ends)
              for _ in range(resamples)]
    low, high = np.nanpercentile(scores, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    from src.serving.api import load_booster

    X, y = load_Xy("val")
    booster = load_booster()
    booster.set_param({"nthread": 0})
    p = booster.inplace_predict(X.to_numpy(dtype=np.float32))
    ids = pd.read_parquet(FEATURES_PARQUET, columns=["TransactionID", "uid_prior_count", TARGET],
                          filters=[("split", "==", "val")])
    assert (ids[TARGET].to_numpy() == y).all(), "rows out of step with the scores"
    # features.parquet holds card1 as a frequency; the raw number identifies the card
    raw = pd.read_parquet(PROCESSED_DIR / "train_merged.parquet", columns=["TransactionID", "card1"])
    ids = ids.merge(raw, on="TransactionID", how="left", validate="one_to_one")
    card = ids["card1"].to_numpy()

    prior = ids["uid_prior_count"].to_numpy()
    groups = {"All validation": np.ones(len(y), bool), "New client (no earlier transaction)": prior == 0,
              "Returning client": prior > 0}
    lines = ["| Group | Transactions | Frauds | Fraud rate | PR-AUC | 95% interval "
             "| Times better than chance |",
             "|---|---|---|---|---|---|---|"]
    for name, m in groups.items():
        ap, (low, high) = average_precision(y[m], p[m]), card_bootstrap(y[m], p[m], card[m])
        lines.append(f"| {name} | {m.sum():,} | {y[m].sum():,} | {y[m].mean():.1%} | {ap:.3f} | "
                     f"{low:.3f} to {high:.3f} | {ap / y[m].mean():.0f} |")
    table = "\n".join(lines)
    print(table)
    (ROOT / "docs" / "validation_uncertainty.md").write_text(
        "# How sure is the validation score?\n\n"
        "Written by `scripts/validation_uncertainty.py` from the frozen model's validation scores. "
        "The test split is not read.\n\n" + table + "\n\n"
        f"Intervals come from {RESAMPLES:,} resamples of whole cards ({len(np.unique(card)):,} cards), "
        "because frauds on one card come together. They cover which cards happened to be "
        "in the month, not drift into later months. PR-AUC depends on "
        "the fraud rate, so compare groups by the last column as well.\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
