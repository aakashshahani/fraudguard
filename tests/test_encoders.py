"""
Leakage tests on the real encoder entry points and the cost sweep.

The tests in test_temporal_split.py call the fit/apply primitives directly, so
they would still pass if encode_categoricals or fit_encoders fitted on every
row. These tests go through the functions the pipeline actually calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import best_operating_point, cost_sweep
from src.feature_engineering import UNKNOWN_LABEL, encode_categoricals, fit_encoders


def _frame() -> pd.DataFrame:
    """8 rows; category "X" appears only in val/test, in a frequency and a label column."""
    return pd.DataFrame(
        {
            "split": ["train", "train", "train", "train", "train", "train", "val", "test"],
            "card4": ["visa", "visa", "visa", "amex", "amex", "visa", "X", "X"],
            "ProductCD": ["W", "W", "C", "C", "W", "H", "X", "X"],
        }
    )


def test_encode_categoricals_fits_on_train_rows_only():
    df, maps = encode_categoricals(_frame())

    assert "X" not in maps["frequency"]["card4"]
    assert "X" not in maps["label"]["ProductCD"]
    # train counts, not all-row counts
    assert maps["frequency"]["card4"] == {"visa": 4, "amex": 2}

    # the val/test-only category encodes as unseen
    assert df["card4"].tolist()[-2:] == [0, 0]
    assert df["ProductCD"].tolist()[-2:] == [UNKNOWN_LABEL, UNKNOWN_LABEL]
    assert (df["ProductCD"].iloc[:6] >= 0).all()


def test_fit_encoders_fits_on_train_rows_only():
    maps = fit_encoders(_frame())

    assert "X" not in maps["frequency"]["card4"]
    assert "X" not in maps["label"]["ProductCD"]
    assert maps["frequency"]["card4"] == {"visa": 4, "amex": 2}
    assert set(maps["label"]["ProductCD"]) == {"C", "H", "W"}


def _brute_force(y: np.ndarray, prob: np.ndarray, thr: float, fn_ratio: int) -> dict:
    pred = prob >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "cost": (fn_ratio * fn + fp) / len(y)}


def test_cost_sweep_handles_tied_probabilities_like_a_threshold_rule():
    # three tied scores with mixed labels: a sweep that cut inside the tie
    # would report an operating point no threshold can produce
    prob = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1])
    y = np.array([1, 0, 1, 0, 1, 0])
    fn_ratio = 5

    sweep = cost_sweep(y, prob, fn_ratio=fn_ratio)

    assert sweep["threshold"].is_unique
    assert sorted(sweep["threshold"]) == sorted(set(prob))
    for row in sweep.itertuples():
        expected = _brute_force(y, prob, row.threshold, fn_ratio)
        assert (row.tp, row.fp, row.fn) == (expected["tp"], expected["fp"], expected["fn"])
        assert np.isclose(row.cost, expected["cost"])

    brute_min = min(_brute_force(y, prob, t, fn_ratio)["cost"] for t in set(prob))
    assert np.isclose(best_operating_point(sweep)["cost"], brute_min)
