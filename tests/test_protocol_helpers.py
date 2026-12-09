"""The identity join, the Stage-1 tie-break and the site's threshold table, on small inputs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_prep import merge_transaction_identity
from src.modeling import _pick_family


def test_identity_join_keeps_every_transaction():
    tx = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionAmt": [5.0, 6.0, 7.0]})
    ident = pd.DataFrame({"TransactionID": [2], "id_01": [-5.0]})
    merged = merge_transaction_identity(tx, ident)
    assert merged["TransactionID"].tolist() == [1, 2, 3]
    assert merged["id_01"].isna().tolist() == [True, False, True]


def test_identity_join_refuses_a_duplicated_identity_key():
    tx = pd.DataFrame({"TransactionID": [1, 2], "TransactionAmt": [5.0, 6.0]})
    ident = pd.DataFrame({"TransactionID": [2, 2], "id_01": [-5.0, -6.0]})
    with pytest.raises(pd.errors.MergeError):
        merge_transaction_identity(tx, ident)


def _fam(family, mean, std):
    return {"family": family, "pr_auc_mean": mean, "pr_auc_std": std}


def test_pick_family_prefers_the_simpler_family_within_one_std():
    # rf's upper band reaches xgboost's lower band, so the simpler rf wins
    chosen, note = _pick_family([_fam("xgboost", 0.550, 0.004), _fam("rf", 0.545, 0.002),
                                 _fam("logreg", 0.360, 0.0)])
    assert chosen == "rf" and "tie-break" in note


def test_pick_family_keeps_the_best_when_bands_do_not_overlap():
    # the recorded Stage-1 numbers: 0.5406 + 0.0020 < 0.5446 - 0.0011
    chosen, note = _pick_family([_fam("xgboost", 0.5446, 0.0011), _fam("rf", 0.5406, 0.0020),
                                 _fam("logreg", 0.3623, 0.0)])
    assert chosen == "xgboost" and note == ""


def _export_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_site_data.py"
    spec = importlib.util.spec_from_file_location("export_site_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_site_threshold_table_matches_a_brute_force_count():
    rng = np.random.default_rng(1)
    p = np.round(rng.random(500), 3)          # rounding makes plenty of ties
    y = (rng.random(500) < p).astype(int)
    table = _export_module()._threshold_table(y, p)

    assert table["positives"] == int(y.sum()) and table["n"] == 500
    for t, tp, fp in zip(table["thresholds"], table["tp"], table["fp"], strict=True):
        pred = p >= t
        assert tp == int((pred & (y == 1)).sum()), t
        assert fp == int((pred & (y == 0)).sum()), t
