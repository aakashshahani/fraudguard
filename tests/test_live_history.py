"""Payments recorded while the service runs count in later scores exactly as offline ones do."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.artifacts import WINNER_BOOSTER_JSON
from src.serving.feature_store import UID_AGG_COLS, FeatureStore
from src.uid_features import UID_SENTINEL, compute_uid_features

_SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "feature_store_snapshot.json"


def _payments(seed: int, n: int = 120) -> pd.DataFrame:
    """A few clients, many payments in the same second."""
    rng = random.Random(seed)
    return pd.DataFrame({
        "uid": [rng.choice("abc") for _ in range(n)],
        "TransactionDT": [rng.randrange(40) for _ in range(n)],
        "TransactionAmt": [round(rng.uniform(1, 500), 2) for _ in range(n)],
    })


def _history(store: FeatureStore, df: pd.DataFrame) -> np.ndarray:
    return np.array([[store.lookup_uid(r.uid, r.TransactionDT)[c] for c in UID_AGG_COLS]
                     for r in df.itertuples()], dtype=np.float64)


@pytest.mark.parametrize("seed", range(5))
def test_history_matches_the_offline_features_in_any_order_of_arrival(seed):
    df = _payments(seed)
    store = FeatureStore({}, {})
    for r in df.itertuples():      # not sorted: many of these arrive late
        assert store.record(r.Index, r.uid, 7, r.TransactionDT, r.TransactionAmt)
    offline = compute_uid_features(df).to_numpy(dtype=np.float64)
    np.testing.assert_allclose(_history(store, df), offline, rtol=1e-4)
    for t in range(41):
        assert store.lookup_card1(7, t) == (df["TransactionDT"] < t).sum()


def test_payments_add_to_the_history_the_store_was_built_with():
    df = _payments(9)
    before, after = df[df["TransactionDT"] < 20], df[df["TransactionDT"] >= 20]
    store = FeatureStore._build(before.assign(card1=7))
    for r in after.itertuples():
        store.record(r.Index, r.uid, 7, r.TransactionDT, r.TransactionAmt)
    offline = compute_uid_features(df).loc[after.index].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(_history(store, after), offline, rtol=1e-4)
    assert store.lookup_card1(7, 41) == len(df)


def test_a_payment_does_not_see_itself_or_one_in_the_same_second():
    store = FeatureStore({}, {})
    store.record(1, "a", 7, 100, 20.0)
    assert store.lookup_uid("a", 100)["uid_prior_count"] == 0
    assert not store.has_uid("a", 100) and store.lookup_card1(7, 100) == 0
    assert store.lookup_uid("a", 101) == {
        "uid_prior_count": 1, "uid_amt_expanding_mean": 20.0, "uid_amt_expanding_std": float(UID_SENTINEL)}


def test_the_same_payment_sent_from_many_threads_counts_once():
    store = FeatureStore({}, {})
    with ThreadPoolExecutor(8) as pool:
        added = list(pool.map(lambda i: store.record(i % 50, "a", 7, i % 50, 1.0), range(400)))
    assert sum(added) == store.recorded == 50
    assert store.lookup_uid("a", 1000)["uid_prior_count"] == store.lookup_card1(7, 1000) == 50


@pytest.fixture
def client(monkeypatch):
    if not (_SNAPSHOT.exists() and WINNER_BOOSTER_JSON.exists()):
        pytest.skip("feature-store snapshot / model artifact not built")
    monkeypatch.setenv("FRAUDGUARD_STORE", "snapshot")
    from fastapi.testclient import TestClient

    from src.serving.api import app

    with TestClient(app) as c:
        yield c


PAYMENT = {"card1": 10000, "TransactionAmt": 100.0, "TransactionDT": 15_000_000, "D1": 14, "addr1": 315,
           "ProductCD": "W"}


def test_the_api_scores_the_next_payment_knowing_about_the_last(client):
    from src.serving.api import STATE

    later = {**PAYMENT, "TransactionDT": PAYMENT["TransactionDT"] + 60}
    assert client.post("/predict", json=later).json()["uid_known"] is False
    assert client.post("/predict", json=later).json()["uid_known"] is False  # scoring records nothing

    assert client.post("/transactions", json={**PAYMENT, "TransactionID": 1}).json() == {"recorded": True}
    assert client.post("/transactions", json={**PAYMENT, "TransactionID": 1}).json() == {"recorded": False}
    assert client.post("/predict", json=later).json()["uid_known"] is True
    assert client.get("/health").json()["recorded"] == 1

    asm = STATE["assembler"]
    vector = dict(zip(asm.manifest, asm.vector(later)[0], strict=True))
    assert vector["uid_prior_count"] == 1 and vector["uid_amt_expanding_mean"] == 100.0


@pytest.mark.parametrize("change", [
    {"TransactionID": None}, {"TransactionID": -1}, {"TransactionID": "x"},
    {"TransactionID": 2, "TransactionAmt": -5}, {"TransactionID": 2, "typo": 1}])
def test_a_malformed_payment_never_enters_the_history(client, change):
    assert client.post("/transactions", json={**PAYMENT, **change}).status_code == 422
    assert client.get("/health").json()["recorded"] == 0

