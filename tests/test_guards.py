"""
Tests that run in CI without the Kaggle data: drift metrics, feature order,
the train/val-only loaders on a small parquet, and SMOTE inside the real
modeling pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.adversarial_validation as av
import src.modeling as modeling
import src.monitoring as monitoring
from src.adversarial_validation import univariate_adversarial_auc
from src.feature_engineering import build_features
from src.monitoring import compute_psi

# --------------------------------------------------------------------------- #
# PSI and single-feature adversarial AUC
# --------------------------------------------------------------------------- #


def test_psi_is_zero_for_identical_distributions():
    x = pd.Series(np.arange(1000, dtype=float))
    assert compute_psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_counts_a_shift_in_missingness():
    # many distinct values, so the quantile-binned branch is used
    expected = pd.Series(np.arange(1000, dtype=float))
    actual = expected.copy()
    actual.iloc[::2] = np.nan  # half the values go missing
    eps = 1e-6
    # ten deciles drop from 0.10 to 0.05 each; the NaN bin goes from 0 (eps) to 0.5
    by_hand = 10 * (0.05 - 0.10) * np.log(0.05 / 0.10) + (0.5 - eps) * np.log(0.5 / eps)
    assert compute_psi(expected, actual, eps=eps) == pytest.approx(by_hand, rel=1e-6)


def test_psi_is_zero_for_a_constant_feature():
    assert compute_psi(pd.Series([3.0] * 50), pd.Series([3.0] * 50)) == 0.0


def test_psi_categorical_branch_detects_a_shift_and_a_new_category():
    expected = pd.Series(["a"] * 50 + ["b"] * 50)
    shifted = pd.Series(["a"] * 90 + ["b"] * 10)
    unseen = pd.Series(["c"] * 100)
    assert compute_psi(expected, expected) == pytest.approx(0.0, abs=1e-9)
    assert compute_psi(expected, shifted) > 0.25
    assert compute_psi(expected, unseen) > 0.25  # "c" lands in the other bin


def test_univariate_auc_is_direction_agnostic():
    y = np.array([0] * 50 + [1] * 50)
    rising = pd.Series(np.arange(100, dtype=float))
    assert univariate_adversarial_auc(rising, y) == pytest.approx(1.0)
    assert univariate_adversarial_auc(-rising, y) == pytest.approx(1.0)
    assert univariate_adversarial_auc(pd.Series([1.0] * 100), y) == 0.5


# --------------------------------------------------------------------------- #
# build_features runs its steps in the order the leakage rules need
# --------------------------------------------------------------------------- #


def test_build_features_counts_missing_v_before_filling_and_counts_raw_cards():
    df = pd.DataFrame(
        {
            "TransactionID": range(6),
            "TransactionDT": [100, 200, 300, 400, 500, 600],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "D1": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            # cards 1 and 2 have the same train frequency, as do 5 and 6, so
            # counting history on frequency-encoded cards would merge them
            "card1": [1, 2, 1, 2, 5, 6],
            "P_emaildomain": ["x.com"] * 6,
            "V1": [np.nan, 1.0, np.nan, 1.0, 1.0, np.nan],
            "V2": [np.nan, np.nan, 1.0, 1.0, 1.0, np.nan],
            "split": ["train", "train", "train", "train", "val", "test"],
        }
    )
    out, _ = build_features(df)

    assert out["v_missing_count"].tolist() == [2, 1, 1, 0, 0, 2]
    assert (out[["V1", "V2"]].notna()).all().all()  # sentinels filled afterwards
    assert out["card1_prior_count"].tolist() == [0, 0, 1, 1, 0, 0]


# --------------------------------------------------------------------------- #
# Train/val-only loaders, run against a small parquet with all three splits
# --------------------------------------------------------------------------- #


@pytest.fixture
def small_features(tmp_path, monkeypatch):
    path = tmp_path / "features.parquet"
    pd.DataFrame(
        {
            "TransactionID": range(9),
            "TransactionDT": range(9),
            "V1": np.arange(9, dtype=float),
            "card1_prior_count": [0] * 9,
            "isFraud": [0, 1, 0] * 3,
            "split": ["train"] * 3 + ["val"] * 3 + ["test"] * 3,
        }
    ).to_parquet(path)
    for module in (av, modeling, monitoring):
        monkeypatch.setattr(module, "FEATURES_PARQUET", path)
    return path


def test_adversarial_loader_never_returns_test_rows(small_features):
    df = av.load_train_val(columns=["split"])
    assert set(df["split"]) == {"train", "val"}
    assert len(df) == 6


def test_modeling_loader_never_returns_test_rows(small_features):
    df = modeling._read_modeling_data(["train", "val"], columns=["split", "isFraud"])
    assert set(df["split"]) == {"train", "val"}


def test_drift_loader_reads_val_and_test_features_but_never_the_label(small_features):
    X, y, split = monitoring.load_val_test_features()
    assert set(split) == {"val", "test"}
    assert y.tolist() == [0, 0, 0, 1, 1, 1]
    assert "isFraud" not in X.columns and "split" not in X.columns


# --------------------------------------------------------------------------- #
# SMOTE inside the real Phase 4 pipeline
# --------------------------------------------------------------------------- #


def test_smote_in_build_model_sees_only_the_training_rows(monkeypatch):
    """build_model + run_condition: SMOTE runs once per seed, on train rows only."""
    from imblearn.over_sampling import SMOTE

    seen: list[int] = []

    class SpySMOTE(SMOTE):
        def fit_resample(self, X, y):
            seen.append(len(X))
            return super().fit_resample(X, y)

    monkeypatch.setattr(modeling, "SMOTE", SpySMOTE)
    monkeypatch.setattr(modeling, "wandb", None)

    rng = np.random.default_rng(0)
    n_tr, n_val = 300, 120
    X_tr = pd.DataFrame(rng.normal(size=(n_tr, 4)), columns=list("abcd"))
    y_tr = np.r_[np.ones(60, int), np.zeros(240, int)]
    X_val = pd.DataFrame(rng.normal(size=(n_val, 4)), columns=list("abcd"))
    y_val = np.r_[np.ones(20, int), np.zeros(100, int)]

    assert "smote" in modeling.build_model(
        "logreg", 42, class_weight=False, smote=True, spw_value=1.0).named_steps

    res = modeling.run_condition("test", "logreg", "smote", X_tr, y_tr, X_val, y_val,
                                 class_weight=False, smote=True, spw_value=1.0)

    assert seen == [n_tr] * len(modeling.SEEDS)
    assert res is not None
