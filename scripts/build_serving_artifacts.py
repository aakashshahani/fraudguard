"""
Generate the small, committed serving artifacts + the CI skew-test fixture.

Runs locally (needs the full data once); its outputs are tiny and are committed so
serving + the Part C consistency test run in CI with no Kaggle data in the repo:

  models/phase2_encoders.json         persisted frequency/label maps (Phase 2, verbatim)
  models/serving_raw_schema.json      merged-frame dtypes (for exact string-key encoding)
  tests/fixtures/serving_fixture.json 10 SYNTHETIC transactions: raw fields + the feature
                                      vector the offline (batch) pipeline computes for them
  tests/fixtures/feature_store_snapshot.json  uid/card1 state for those 10 rows

The fixture transactions are not real rows. Each field is drawn independently from
values seen in the training split (so no row is a real customer's), card1 is a known
card, the amount is jittered, and each transaction gets a short synthetic history of
earlier payments by the same pseudo-client. Their expected features come from the
offline Phase 2 / 2.5 functions (encoders applied from the persisted maps, causal
history aggregates over the synthetic frame), not from the serving code, so the skew
test still compares two independent implementations.

    python scripts/build_serving_artifacts.py                   # everything
    python scripts/build_serving_artifacts.py --fixtures-only   # leave models/ untouched
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_prep import MERGED_PARQUET, SPLIT_INDICES_PARQUET  # noqa: E402
from src.feature_engineering import (  # noqa: E402
    add_missingness_features,
    add_other_features,
    add_temporal_aggregates,
    apply_frequency,
    apply_label,
    fill_v_sentinels,
    fit_encoders,
)
from src.modeling import manifest_features  # noqa: E402
from src.serving.assemble import ENCODERS_JSON, RAW_SCHEMA_JSON  # noqa: E402
from src.serving.feature_store import UID_AGG_COLS  # noqa: E402
from src.uid_features import build_uid, compute_uid_features  # noqa: E402

FIX_DIR = ROOT / "tests" / "fixtures"
N_FIXTURE = 10
HISTORY = [3, 2, 1, 0, 4, 2, 1, 3, 0, 2]   # earlier payments per synthetic client
UNSEEN_EMAIL = "synthetic.invalid"         # a category no encoder has seen
SEED = 7


def _jsonify(v):
    if v is None or (np.ndim(v) == 0 and pd.isna(v)):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def _typed(rows: list[dict], schema: dict) -> pd.DataFrame:
    """Rows -> frame with the merged parquet's dtypes (what Phase 2 reads)."""
    df = pd.DataFrame(rows, columns=list(schema))
    for c, dt in schema.items():
        if dt in ("str", "string", "object"):
            df[c] = df[c].astype("str").where(df[c].notna(), np.nan)
        else:
            df[c] = pd.to_numeric(df[c]).astype(dt)
    return df


def _offline_features(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """The Phase 2 + 2.5 batch path on a small frame, with the persisted encoders."""
    raw_card1, raw_addr1 = df["card1"].copy(), df["addr1"].copy()
    df = add_missingness_features(df)
    df = add_temporal_aggregates(df)
    df = add_other_features(df)
    for c, fmap in encoders["frequency"].items():
        df[c] = apply_frequency(df[c], fmap)
    for c, lmap in encoders["label"].items():
        df[c] = apply_label(df[c], lmap)
    df = fill_v_sentinels(df)
    df["uid"] = build_uid(raw_card1, raw_addr1, df["D1_normalized"])
    df[UID_AGG_COLS] = compute_uid_features(df)
    return df


def synthetic_fixtures() -> tuple[list[dict], dict]:
    schema = json.loads(RAW_SCHEMA_JSON.read_text())
    encoders = json.loads(ENCODERS_JSON.read_text())
    manifest = manifest_features()
    rng = np.random.default_rng(SEED)

    # a pool of training-split values to draw each field from independently
    splits = pd.read_parquet(SPLIT_INDICES_PARQUET)[["TransactionID", "split"]]
    train_ids = splits.loc[splits["split"] == "train", "TransactionID"]
    pool = (pd.read_parquet(MERGED_PARQUET, columns=list(schema))
            .loc[lambda d: d["TransactionID"].isin(train_ids)]
            .sample(5000, random_state=SEED).reset_index(drop=True))

    def draw(c):
        return _jsonify(pool[c].iloc[int(rng.integers(len(pool)))])

    # well-known cards (so frequency encoding is non-zero), one distinct card per client
    freq = encoders["frequency"]["card1"]
    common = sorted((k for k, n in freq.items() if n >= 200 and k.isdigit()), key=int)
    cards = rng.choice(common, N_FIXTURE, replace=False)
    addrs = pool["addr1"].dropna().unique()
    d1s = pool["D1"].dropna()
    d1s = d1s[d1s >= 60].unique()

    rows, fixture_idx = [], []
    for i in range(N_FIXTURE):
        card1 = int(cards[i])
        addr1 = None if i == 3 else float(addrs[int(rng.integers(len(addrs)))])  # one missing
        dt = 14_500_000 + i * 97_531           # inside the test month
        d1 = float(d1s[int(rng.integers(len(d1s)))])
        n_hist = HISTORY[i]
        for j in range(n_hist, -1, -1):        # history first, the fixture row last
            back_days = 0 if j == 0 else 3 * j + int(rng.integers(0, 3))
            row = {c: draw(c) for c in schema}
            row.update(
                TransactionID=9_000_000 + i * 10 + j,
                TransactionDT=dt - back_days * 86_400,
                TransactionAmt=round(float(draw("TransactionAmt") or 50.0)
                                     * float(rng.uniform(0.8, 1.2)), 2),
                card1=card1, addr1=addr1,
                D1=d1 - back_days,             # keeps D1_normalized, hence the uid, fixed
            )
            if i == 5 and j == 0:
                row["P_emaildomain"] = UNSEEN_EMAIL
            rows.append(row)
        fixture_idx.append(len(rows) - 1)

    typed = _typed(rows, schema)
    typed["split"] = "test"
    feats = _offline_features(typed.copy(), encoders)

    fixtures, uid_state, card1_state = [], {}, {}
    for k in fixture_idx:
        raw = {c: _jsonify(typed.at[k, c]) for c in schema}
        frow = feats.loc[k]
        fixtures.append({"transaction_id": int(raw["TransactionID"]), "raw": raw,
                         "expected_features": {c: _jsonify(frow[c]) for c in manifest}})
        # the store holds each key's state as of this row (point-in-time lookup)
        uid_state[frow["uid"]] = {c: (int(frow[c]) if c == "uid_prior_count" else float(frow[c]))
                                  for c in UID_AGG_COLS}
        card1_state[str(int(raw["card1"]))] = int(frow["card1_prior_count"])
    return fixtures, {"uid_state": uid_state, "card1_state": card1_state}


def write_fixtures() -> None:
    fixtures, snapshot = synthetic_fixtures()
    FIX_DIR.mkdir(parents=True, exist_ok=True)
    (FIX_DIR / "serving_fixture.json").write_text(json.dumps(fixtures, indent=2))
    (FIX_DIR / "feature_store_snapshot.json").write_text(json.dumps(snapshot, indent=2))
    print(f"wrote synthetic fixture ({len(fixtures)} rows) + store snapshot "
          f"({len(snapshot['uid_state'])} uids)")


def main(fixtures_only: bool = False) -> None:
    if not fixtures_only:
        merged = pd.read_parquet(MERGED_PARQUET)
        splits = pd.read_parquet(SPLIT_INDICES_PARQUET)[["TransactionID", "split"]]
        merged = merged.merge(splits, on="TransactionID", how="left")

        # 1. encoders (fit on train — deterministic, identical to Phase 2)
        encoders = fit_encoders(merged)
        ENCODERS_JSON.write_text(json.dumps(encoders))
        print(f"wrote {ENCODERS_JSON.name}: "
              f"{len(encoders['frequency'])} freq + {len(encoders['label'])} label maps")

        # 2. raw schema (merged dtypes, excluding the target)
        raw_schema = {c: str(merged[c].dtype) for c in merged.columns
                      if c not in ("isFraud", "split")}
        RAW_SCHEMA_JSON.write_text(json.dumps(raw_schema))
        print(f"wrote {RAW_SCHEMA_JSON.name}: {len(raw_schema)} raw columns")
        del merged

    # 3. synthetic fixture + the matching feature-store snapshot
    write_fixtures()


if __name__ == "__main__":
    main(fixtures_only="--fixtures-only" in sys.argv[1:])
