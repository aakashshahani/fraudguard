"""
Guardrail tests for the temporal split.

The single most important invariant of this project is that the split leaks
no future information:

    max(TransactionDT | train) < min(TransactionDT | val)
    max(TransactionDT | val)   < min(TransactionDT | test)

If anyone ever swaps the chronological cut for a shuffled / random split
(e.g. sklearn ``train_test_split`` with its default ``shuffle=True``), these
tests must fail loudly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    SPLIT_INDICES_PARQUET,
    TRAIN_FRAC,
    VAL_FRAC,
    temporal_split,
)


def _synthetic(n: int = 10_000, ties: bool = False) -> pd.DataFrame:
    """A frame that mimics the columns temporal_split depends on."""
    rng = np.random.default_rng(42)
    # Many repeated timestamps (ties) to prove they never straddle a boundary.
    dt = np.repeat(np.arange(n // 10), 10) if ties else np.arange(n)
    # Shuffle the row order on the way in — the split must not rely on it.
    order = rng.permutation(len(dt))
    return pd.DataFrame(
        {
            "TransactionID": np.arange(len(dt))[order],
            "TransactionDT": dt[order],
            "isFraud": rng.integers(0, 2, len(dt)),
        }
    )


def _assert_strictly_chronological(labels: pd.DataFrame) -> None:
    train = labels.loc[labels["split"] == "train", "TransactionDT"]
    val = labels.loc[labels["split"] == "val", "TransactionDT"]
    test = labels.loc[labels["split"] == "test", "TransactionDT"]

    assert len(train) and len(val) and len(test), "every split must be non-empty"
    assert train.max() < val.min(), "train leaks into validation"
    assert val.max() < test.min(), "validation leaks into test"


def test_split_is_strictly_chronological():
    labels, _ = temporal_split(_synthetic())
    _assert_strictly_chronological(labels)


def test_split_strict_even_with_tied_timestamps():
    # Repeated timestamps are the classic way a naive split leaks. The cut is
    # on the DT *value*, so a tie group can never land on both sides.
    labels, _ = temporal_split(_synthetic(ties=True))
    _assert_strictly_chronological(labels)


def test_split_proportions_are_approximately_correct():
    labels, boundaries = temporal_split(_synthetic())
    assert boundaries["train"]["frac"] == pytest.approx(TRAIN_FRAC, abs=0.02)
    assert boundaries["val"]["frac"] == pytest.approx(VAL_FRAC, abs=0.02)


def test_split_covers_every_row_exactly_once():
    df = _synthetic()
    labels, _ = temporal_split(df)
    assert len(labels) == len(df)
    assert set(labels["split"]) == {"train", "val", "test"}


def test_a_shuffled_split_would_fail_this_guardrail():
    """
    Sanity check on the guardrail itself: a random split MUST trip the
    chronological assertion, proving the test can actually catch a leak.
    """
    df = _synthetic()
    rng = np.random.default_rng(0)
    labels = df[["TransactionID", "TransactionDT"]].copy()
    labels["split"] = rng.choice(["train", "val", "test"], size=len(df))
    with pytest.raises(AssertionError):
        _assert_strictly_chronological(labels)


@pytest.mark.skipif(
    not SPLIT_INDICES_PARQUET.exists(),
    reason="split_indices.parquet not built yet — run `python -m src.data_prep`",
)
def test_persisted_split_is_strictly_chronological():
    """The real, on-disk split (once generated) must hold the same invariant."""
    labels = pd.read_parquet(SPLIT_INDICES_PARQUET)
    _assert_strictly_chronological(labels)


# =========================================================================== #
# Phase 2 — feature-engineering leakage guardrails
#
# Two ways feature engineering can leak the future into the past:
#   1. A temporal aggregate that counts rows it shouldn't be able to "see" yet.
#   2. An encoder fit on val/test data instead of train only.
# Both must fail loudly here.
# =========================================================================== #

from src.feature_engineering import (  # noqa: E402
    UNKNOWN_LABEL,
    apply_frequency,
    apply_label,
    expanding_prior_count,
    fit_frequency_map,
    fit_label_map,
)


def test_expanding_prior_count_matches_hand_calc_and_ignores_future():
    """
    Distinct timestamps, one repeated card1. The prior count at each row must
    equal the hand-calculated number of *earlier* same-card1 rows — and must
    not change when the input rows are shuffled (proving it keys off the
    timestamp, not row position, so a future row can never contribute).
    """
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "TransactionDT": [10, 20, 30, 40, 50],
            "card1": [100, 100, 200, 100, 200],
        }
    )
    # By hand, per row in time order:
    #   id1 card100 @10 -> 0 priors
    #   id2 card100 @20 -> 1 prior  (id1)
    #   id3 card200 @30 -> 0 priors
    #   id4 card100 @40 -> 2 priors (id1, id2)
    #   id5 card200 @50 -> 1 prior  (id3)
    expected = {1: 0, 2: 1, 3: 0, 4: 2, 5: 1}

    got = df.assign(pc=expanding_prior_count(df, "card1"))
    assert dict(zip(got["TransactionID"], got["pc"], strict=True)) == expected

    # Shuffle the rows; per-TransactionID answers must be identical.
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    got_s = shuffled.assign(pc=expanding_prior_count(shuffled, "card1"))
    assert dict(zip(got_s["TransactionID"], got_s["pc"], strict=True)) == expected


def test_expanding_prior_count_excludes_tied_timestamps():
    """
    Rows sharing the exact same TransactionDT must NOT count one another —
    only strictly-earlier rows count.
    """
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [10, 10, 20],  # first two are tied
            "card1": [100, 100, 100],
        }
    )
    # id1 @10 -> 0 ; id2 @10 -> 0 (tie, does not see id1) ; id3 @20 -> 2
    expected = {1: 0, 2: 0, 3: 2}
    got = df.assign(pc=expanding_prior_count(df, "card1"))
    assert dict(zip(got["TransactionID"], got["pc"], strict=True)) == expected


def _split_frame():
    """Tiny frame with a category that appears ONLY in the validation split."""
    return pd.DataFrame(
        {
            "split": ["train", "train", "train", "val", "test"],
            "cat": ["a", "a", "b", "val_only", "b"],
        }
    )


def test_frequency_encoding_is_fit_on_train_only():
    df = _split_frame()
    fmap = fit_frequency_map(df.loc[df["split"] == "train", "cat"])

    # The val-only category must NOT be in the fitted train map.
    assert "val_only" not in fmap
    assert fmap == {"a": 2, "b": 1}

    encoded = apply_frequency(df["cat"], fmap)
    # Unseen category encodes to 0; train categories to their train counts.
    assert encoded.tolist() == [2, 2, 1, 0, 1]


def test_label_encoding_is_fit_on_train_only():
    df = _split_frame()
    lmap = fit_label_map(df.loc[df["split"] == "train", "cat"])

    # The val-only category must NOT be in the fitted train map.
    assert "val_only" not in lmap
    assert set(lmap) == {"a", "b"}

    encoded = apply_label(df["cat"], lmap)
    # Unseen category encodes to the designated unknown value (-1).
    assert encoded.iloc[3] == UNKNOWN_LABEL
    assert (encoded.iloc[[0, 1, 2, 4]] >= 0).all()


# =========================================================================== #
# Phase 2.5 — UID aggregation leakage guardrails
#
# The uid_* expanding stats must be causal: each row summarises only STRICTLY
# earlier same-uid rows, never its own amount, never a future row, and never
# reset at a split boundary. Insufficient history must be flagged, not faked.
# =========================================================================== #

from src.uid_features import (  # noqa: E402
    UID_SENTINEL,
    compute_uid_features,
)


def test_uid_expanding_stats_exclude_the_current_rows_own_amount():
    """
    Three transactions for one uid. At the last row, including its own amount
    (30) would change the mean from 15 -> 20; assert it stays 15.
    """
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [1, 2, 3],
            "TransactionAmt": [10.0, 20.0, 30.0],
            "uid": ["u", "u", "u"],
        }
    )
    out = compute_uid_features(df)

    assert out["uid_prior_count"].tolist() == [0, 1, 2]
    # priors of row 3 are [10, 20] -> mean 15, NOT 20 (which includes current).
    assert out["uid_amt_expanding_mean"].iloc[2] == pytest.approx(15.0)
    assert out["uid_amt_expanding_mean"].iloc[2] != pytest.approx(20.0)
    # sample std of [10, 20] excludes the current 30.
    assert out["uid_amt_expanding_std"].iloc[2] == pytest.approx(
        pd.Series([10.0, 20.0]).std(), rel=1e-4
    )


def test_uid_features_span_split_boundary_without_reset():
    """
    Same uid across train/val/test. The stats must accumulate across the
    boundary — a test-split row must see all earlier train+val rows, proving
    the aggregate is computed over the full timeline, not refit per split.
    """
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "TransactionAmt": [5.0, 7.0, 9.0, 11.0],
            "uid": ["u", "u", "u", "u"],
            "split": ["train", "train", "val", "test"],
        }
    )
    out = compute_uid_features(df)

    # val row sees 2 train priors; test row sees all 3 (train + val).
    assert out["uid_prior_count"].iloc[2] == 2
    assert out["uid_prior_count"].iloc[3] == 3
    assert out["uid_amt_expanding_mean"].iloc[3] == pytest.approx((5 + 7 + 9) / 3)


def test_uid_insufficient_history_produces_sentinel_not_zero_or_nan():
    """
    0 priors  -> mean & std sentinel.
    1 prior   -> mean is real, std sentinel (std undefined for n < 2).
    2+ priors -> std is a real value, never the sentinel.
    """
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [1, 2, 3],
            "TransactionAmt": [10.0, 20.0, 30.0],
            "uid": ["u", "u", "u"],
        }
    )
    out = compute_uid_features(df)

    # 0 priors
    assert out["uid_amt_expanding_mean"].iloc[0] == UID_SENTINEL
    assert out["uid_amt_expanding_std"].iloc[0] == UID_SENTINEL
    # 1 prior -> mean real (10), std still sentinel
    assert out["uid_amt_expanding_mean"].iloc[1] == pytest.approx(10.0)
    assert out["uid_amt_expanding_std"].iloc[1] == UID_SENTINEL
    # 2 priors -> std is real, not the sentinel, and no unflagged NaN anywhere
    assert out["uid_amt_expanding_std"].iloc[2] != UID_SENTINEL
    assert not out["uid_amt_expanding_std"].isna().any()
    assert not out["uid_amt_expanding_mean"].isna().any()


# =========================================================================== #
# Phase 3 — adversarial validation must NEVER touch the test split
#
# The whole phase is train-vs-val; if test rows ever leak into the adversarial
# input, the feature manifest (and every Phase 4 decision built on it) is
# contaminated. This must fail loudly.
# =========================================================================== #

import json  # noqa: E402

from src.adversarial_validation import (  # noqa: E402
    candidate_features,
    load_train_val,
)
from src.data_prep import SPLIT_BOUNDARIES_JSON  # noqa: E402
from src.feature_engineering import FEATURES_PARQUET  # noqa: E402


def test_candidate_features_exclude_temporal_index_and_identifiers():
    """TransactionDT/Day/ID, the split label, and the target are never candidates."""
    df = pd.DataFrame(
        columns=[
            "TransactionID", "TransactionDT", "TransactionDay", "split", "isFraud",
            "card1_prior_count", "uid_prior_count", "V1",
        ]
    )
    cands = candidate_features(df)
    for banned in ["TransactionID", "TransactionDT", "TransactionDay", "split", "isFraud"]:
        assert banned not in cands
    for kept in ["card1_prior_count", "uid_prior_count", "V1"]:
        assert kept in cands


@pytest.mark.skipif(
    not (FEATURES_PARQUET.exists() and SPLIT_BOUNDARIES_JSON.exists()),
    reason="features.parquet / split_boundaries.json not built yet",
)
def test_adversarial_input_is_exactly_train_plus_val_never_test():
    """
    The adversarial input row count must equal train + val, and must NOT equal
    train + val + test. Uses the split *counts* from split_boundaries.json (an
    integer, not the test rows themselves) to prove the exclusion without ever
    loading a test-split row.
    """
    b = json.loads(SPLIT_BOUNDARIES_JSON.read_text())
    train_n, val_n, test_n = b["train"]["n"], b["val"]["n"], b["test"]["n"]

    adv = load_train_val(columns=["split"])

    assert len(adv) == train_n + val_n
    assert len(adv) != train_n + val_n + test_n
    assert set(adv["split"].unique()) == {"train", "val"}  # no 'test' anywhere


# =========================================================================== #
# Phase 4 — modeling must use ONLY manifest columns and NEVER load test rows
# =========================================================================== #

from src.modeling import (  # noqa: E402
    MANIFEST_JSON,
    _read_modeling_data,
    load_Xy,
    manifest_features,
)


def test_modeling_refuses_to_load_test_split():
    """The loader hard-fails on any request that includes the test split."""
    with pytest.raises(ValueError):
        _read_modeling_data(["test"])
    with pytest.raises(ValueError):
        _read_modeling_data(["train", "val", "test"])


@pytest.mark.skipif(
    not (FEATURES_PARQUET.exists() and MANIFEST_JSON.exists()),
    reason="features.parquet / feature_manifest.json not built yet",
)
def test_modeling_uses_only_manifest_columns():
    """
    The feature matrix handed to the models is EXACTLY the manifest's
    allowed_features — no extra columns, and never the target/split/identifiers.
    """
    feats = manifest_features()
    X, _ = load_Xy("val")

    assert list(X.columns) == feats
    for banned in ["isFraud", "split", "TransactionID", "TransactionDT", "TransactionDay"]:
        assert banned not in X.columns


def test_smote_only_ever_sees_training_data_never_validation():
    """
    SMOTE must be fit on train rows only and never touch validation. imblearn
    samplers run only inside .fit() and are bypassed at .predict_proba(); this
    spies on SMOTE to prove it is called exactly once, with the TRAIN row count,
    and that scoring val triggers no resampling and leaves val unchanged.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.linear_model import LogisticRegression

    seen: list[int] = []

    class SpySMOTE(SMOTE):
        def fit_resample(self, X, y):
            seen.append(len(X))  # record how many rows SMOTE was handed
            return super().fit_resample(X, y)

    rng = np.random.default_rng(0)
    n_tr, n_val = 300, 120
    X_tr = pd.DataFrame(rng.normal(size=(n_tr, 4)), columns=list("abcd"))
    y_tr = np.r_[np.ones(60, int), np.zeros(240, int)]  # 20% minority
    X_val = pd.DataFrame(rng.normal(size=(n_val, 4)), columns=list("abcd"))

    pipe = ImbPipeline([("smote", SpySMOTE(random_state=42)),
                        ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(X_tr, y_tr)
    prob = pipe.predict_proba(X_val)[:, 1]

    assert seen == [n_tr], f"SMOTE saw {seen}, expected exactly one call with {n_tr} train rows"
    assert len(prob) == n_val  # validation was not resampled — one score per val row


# =========================================================================== #
# Phase 5 — the cost-minimising threshold must actually be the minimum
# =========================================================================== #

from src.evaluation import best_operating_point, cost_sweep  # noqa: E402


def test_cost_sweep_finds_the_true_minimum_cost_threshold():
    """
    The selected operating point must have cost <= every achievable threshold,
    checked against an independent brute-force sweep over all candidate cuts.
    """
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    prob = rng.random(200)
    fn_ratio = 10

    best = best_operating_point(cost_sweep(y, prob, fn_ratio))

    # brute force: predict positive at prob >= t for every candidate threshold
    n = len(y)
    brute = []
    for t in np.unique(prob):
        pred = prob >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        brute.append((fn_ratio * fn + fp) / n)
    assert best["cost"] == pytest.approx(min(brute), abs=1e-12)
    assert 0.0 <= best["threshold"] <= 1.0


# =========================================================================== #
# Phase 6 — drift monitoring reads test FEATURES only, and touches nothing
# =========================================================================== #

import hashlib  # noqa: E402

from src.modeling import MANIFEST_JSON, WINNER_ARTIFACT, WINNER_BOOSTER_JSON  # noqa: E402


def test_drift_monitoring_never_references_isfraud_label():
    """
    Part B's candidate columns and its val/test loader must never include the
    isFraud target — drift is measured on feature values only.
    """
    from src.modeling import TARGET
    from src.monitoring import _candidate_columns

    # pass names explicitly so this runs in CI without the full parquet present
    names = ["TransactionID", "TransactionDT", "TransactionDay", "split", TARGET,
             "card1_prior_count", "uid_prior_count", "V1", "P_emaildomain"]
    cols = _candidate_columns(names)
    assert TARGET not in cols
    for banned in ["TransactionID", "TransactionDT", "TransactionDay", "split", TARGET]:
        assert banned not in cols
    assert "card1_prior_count" in cols and "V1" in cols

    # The loader's feature matrix likewise excludes the label (guard only, no full read).
    import inspect

    import src.monitoring as m
    src = inspect.getsource(m.load_val_test_features)
    assert 'assert TARGET not in cols' in src  # the loader self-guards against the label


@pytest.mark.skipif(
    not (WINNER_ARTIFACT.exists() and MANIFEST_JSON.exists()),
    reason="Phase 4/5 artifacts not built yet",
)
def test_phase6_is_read_only_against_model_threshold_and_manifest():
    """Importing/using the monitoring loaders must not modify the frozen artifacts."""
    from src.evaluation import PHASE5_THRESHOLD_JSON
    from src.monitoring import load_threshold

    targets = [WINNER_ARTIFACT, MANIFEST_JSON, PHASE5_THRESHOLD_JSON]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets if p.exists()}

    _ = load_threshold()  # a representative read-only operation

    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in targets if p.exists()}
    assert before == after, "Phase 6 must be read-only against model/threshold/manifest"


# =========================================================================== #
# Phase 7 — training/serving skew guardrail (the critical consistency test)
#
# Feed each fixture transaction's RAW fields through the live serving assembly and
# assert the internally-built feature vector matches the offline precomputed vector
# column-for-column. This is the direct catch for training/serving skew and runs in
# CI against the committed fixtures — no Kaggle data required.
# =========================================================================== #

from pathlib import Path  # noqa: E402

_FIX = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.skipif(
    not (_FIX / "serving_fixture.json").exists(),
    reason="serving fixtures not built (run scripts/build_serving_artifacts.py)",
)
def test_serving_assembly_matches_offline_features_no_skew():
    from src.serving.assemble import FeatureAssembler
    from src.serving.feature_store import FeatureStore

    fixtures = json.loads((_FIX / "serving_fixture.json").read_text())
    store = FeatureStore.from_snapshot(_FIX / "feature_store_snapshot.json")
    asm = FeatureAssembler.load(store)

    for fx in fixtures:
        got = asm.assemble(fx["raw"])
        exp = pd.DataFrame(
            [{k: (np.nan if v is None else v) for k, v in fx["expected_features"].items()}]
        )[got.columns]
        g = got.iloc[0].to_numpy(dtype="float64")
        e = exp.iloc[0].to_numpy(dtype="float64")
        mism = ~np.isclose(g, e, atol=1e-4, rtol=1e-4, equal_nan=True)
        assert not mism.any(), (
            f"training/serving SKEW on tid={fx['transaction_id']} in columns "
            f"{list(np.array(got.columns)[mism])[:8]}"
        )


@pytest.mark.skipif(
    not (_FIX / "serving_fixture.json").exists() or not WINNER_BOOSTER_JSON.exists(),
    reason="serving fixtures / model artifact not built",
)
def test_predict_endpoint_scores_and_handles_unknown_history():
    import os

    os.environ["FRAUDGUARD_STORE"] = "snapshot"  # fast, CI-consistent store
    from fastapi.testclient import TestClient

    from src.serving.api import app

    fixtures = json.loads((_FIX / "serving_fixture.json").read_text())
    with TestClient(app) as client:
        # a known fixture transaction scores and returns a valid decision
        r = client.post("/predict", json=fixtures[0]["raw"])
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["decision"] in (0, 1)
        assert body["threshold"] == pytest.approx(0.0783, abs=1e-3)
        assert body["uid_known"] is True

        # a never-seen card1/uid must NOT crash — sentinel fallback, valid response
        unknown = dict(fixtures[0]["raw"])
        unknown["card1"] = 999999          # no history for this card
        unknown["addr1"] = 123456
        r2 = client.post("/predict", json=unknown)
        assert r2.status_code == 200
        assert r2.json()["uid_known"] is False


@pytest.mark.skipif(
    not (_FIX / "serving_fixture.json").exists(),
    reason="serving fixtures not built (run scripts/build_serving_artifacts.py)",
)
def test_out_of_range_card_is_unknown_not_wrapped_onto_another_card():
    """card1 is int16 in the raw schema; 999999 must not silently wrap to 16959
    (a real card with its own frequency encoding and history)."""
    from src.serving.assemble import FeatureAssembler
    from src.serving.feature_store import FeatureStore

    fixtures = json.loads((_FIX / "serving_fixture.json").read_text())
    store = FeatureStore.from_snapshot(_FIX / "feature_store_snapshot.json")
    asm = FeatureAssembler.load(store)

    raw = dict(fixtures[0]["raw"], card1=999999)
    wrapped = dict(fixtures[0]["raw"], card1=16959)
    got = asm.assemble(raw)
    assert got["card1"].iloc[0] == 0            # unknown frequency, not card 16959's
    assert asm.assemble(wrapped)["card1"].iloc[0] != 0


@pytest.mark.skipif(
    not (_FIX / "serving_fixture.json").exists() or not WINNER_BOOSTER_JSON.exists(),
    reason="serving fixtures / model artifact not built",
)
def test_predict_rejects_missing_required_fields_with_422_not_500():
    import os

    os.environ["FRAUDGUARD_STORE"] = "snapshot"
    from fastapi.testclient import TestClient

    from src.serving.api import app

    fixtures = json.loads((_FIX / "serving_fixture.json").read_text())
    with TestClient(app) as client:
        for field in ("TransactionDT", "TransactionAmt", "card1"):
            bad = {k: v for k, v in fixtures[0]["raw"].items() if k != field}
            r = client.post("/predict", json=bad)
            assert r.status_code == 422, (field, r.status_code)
        # the README's minimal example still scores
        r = client.post("/predict", json={"card1": 10000, "TransactionAmt": 100.0,
                                          "TransactionDT": 15000000, "D1": 14,
                                          "addr1": 315, "ProductCD": "W"})
        assert r.status_code == 200


def test_feature_store_state_counts_the_latest_transaction_for_new_requests():
    """A transaction arriving after the data must see the key's FULL history:
    the latest row's own stored features exclude that row (off by one)."""
    from src.serving.feature_store import FeatureStore
    from src.uid_features import UID_SENTINEL

    df = pd.DataFrame({
        "uid": ["a", "a", "b"],
        "card1": [1, 1, 2],
        "TransactionAmt": [10.0, 20.0, 5.0],
    })
    store = FeatureStore._build(df)
    a = store.lookup_uid("a")
    assert a["uid_prior_count"] == 2
    assert a["uid_amt_expanding_mean"] == pytest.approx(15.0)
    assert a["uid_amt_expanding_std"] == pytest.approx(np.std([10.0, 20.0], ddof=1))
    b = store.lookup_uid("b")
    assert b["uid_prior_count"] == 1 and b["uid_amt_expanding_mean"] == pytest.approx(5.0)
    assert b["uid_amt_expanding_std"] == UID_SENTINEL
    assert store.lookup_card1(1) == 2 and store.lookup_card1(2) == 1


# =========================================================================== #
# Serving fast path: identical to the reference assembler and the frozen pipeline
# =========================================================================== #

def _fixture_variants():
    fixtures = json.loads((_FIX / "serving_fixture.json").read_text())
    out = []
    for fx in fixtures:
        raw = fx["raw"]
        out.append(raw)
        odd = dict(raw, card1=999999, addr1="not a number")
        odd.pop("D1", None)
        out.append(odd)
        out.append(dict(raw, V1="x", P_emaildomain=12345, TransactionAmt="12.5"))
    return out


@pytest.mark.skipif(not (_FIX / "serving_fixture.json").exists(),
                    reason="serving fixtures not built")
def test_fast_assembler_matches_the_reference_exactly():
    """The API builds vectors with FastAssembler; the skew test above checks the
    reference FeatureAssembler against the offline features. Together they hold only
    if the two assemblers agree bit for bit, including on awkward inputs."""
    from src.serving.assemble import FastAssembler, FeatureAssembler
    from src.serving.feature_store import FeatureStore

    store = FeatureStore.from_snapshot(_FIX / "feature_store_snapshot.json")
    ref = FeatureAssembler.load(store)
    fast = FastAssembler(ref)
    for raw in _fixture_variants():
        want, uid_want = ref.assemble_with_uid(raw)
        got, uid_got = fast.vector(raw)
        assert uid_got == uid_want
        assert np.array_equal(want.to_numpy(dtype=np.float32)[0], got, equal_nan=True)


@pytest.mark.skipif(
    not (_FIX / "serving_fixture.json").exists() or not WINNER_ARTIFACT.exists()
    or not WINNER_BOOSTER_JSON.exists(),
    reason="serving fixtures / model artifacts not built",
)
def test_served_booster_scores_exactly_like_the_frozen_pipeline():
    """Serving loads the booster from XGBoost's JSON instead of unpickling the Phase 4
    pipeline. The probabilities must be the same numbers."""
    import joblib

    from src.serving.api import load_booster
    from src.serving.assemble import FastAssembler, FeatureAssembler
    from src.serving.feature_store import FeatureStore

    store = FeatureStore.from_snapshot(_FIX / "feature_store_snapshot.json")
    ref = FeatureAssembler.load(store)
    fast = FastAssembler(ref)
    pipeline = joblib.load(WINNER_ARTIFACT)
    booster = load_booster()
    for raw in _fixture_variants():
        want = pipeline.predict_proba(ref.assemble(raw))[:, 1][0]
        got = booster.inplace_predict(fast.vector(raw)[0][None, :])[0]
        assert float(got) == float(want)


def test_serving_imports_no_training_stack():
    """Serving never imports the training modules, so the image can ship without
    scikit-learn and imbalanced-learn (xgboost imports scikit-learn on its own only
    when it happens to be installed, so that one isn't checked here; the CI image
    build is the check that it isn't needed)."""
    import subprocess
    import sys

    banned = ("src.modeling", "src.evaluation", "src.monitoring", "imblearn", "shap", "wandb")
    code = ("import sys, src.serving.api; "
            f"bad = [m for m in {banned!r} if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stdout + r.stderr
