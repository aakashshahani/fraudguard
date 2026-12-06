"""
Check the fast numpy assembler against the reference pandas assembler on real data.

tests/ compares the two on the ten committed fixtures. This goes further when the
Kaggle data is present: it feeds thousands of real transactions (as the JSON an
upstream system would send: numbers, strings, nulls), plus deliberately awkward
variants (out-of-range ids, junk strings, missing fields), through both, and requires
bit-identical float32 vectors and identical uids.

    python scripts/check_fast_assembler.py            # 5,000 random transactions
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_prep import MERGED_PARQUET  # noqa: E402
from src.feature_engineering import FEATURES_PARQUET  # noqa: E402
from src.serving.assemble import FastAssembler, FeatureAssembler  # noqa: E402
from src.serving.feature_store import FeatureStore  # noqa: E402


def _json_value(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def _variants(raw: dict, rng: np.random.Generator) -> list[dict]:
    """The row as sent, plus edge cases the API must type identically."""
    out = [raw]
    odd = dict(raw)
    odd["card1"] = 999_999                     # outside int16: must stay a float, not wrap
    odd["addr1"] = "not a number"
    odd.pop("D1", None)
    out.append(odd)
    junk = dict(raw)
    for c in rng.choice([k for k in raw if k.startswith("V")], 5, replace=False):
        junk[c] = "x"
    junk["P_emaildomain"] = 12345
    out.append(junk)
    return out


def main(n: int = 5000) -> int:
    if not MERGED_PARQUET.exists():
        print("dataset not present; the committed fixtures are checked by pytest instead")
        return 0
    store = FeatureStore.from_parquet(FEATURES_PARQUET, MERGED_PARQUET)
    ref = FeatureAssembler.load(store)
    fast = FastAssembler(ref)
    cols = list(ref.raw_schema)
    df = pd.read_parquet(MERGED_PARQUET, columns=cols).sample(n, random_state=0)
    rng = np.random.default_rng(0)

    checked = bad = 0
    for row in df.itertuples(index=False):
        raw = {c: _json_value(v) for c, v in zip(cols, row, strict=True)}
        for r in _variants(raw, rng):
            a, uid_a = ref.assemble_with_uid(r)
            b, uid_b = fast.vector(r)
            a = a.to_numpy(dtype=np.float32)[0]
            checked += 1
            if not (np.array_equal(a, b, equal_nan=True) and uid_a == uid_b):
                bad += 1
                diff = [ref.manifest[i] for i in np.flatnonzero(~((a == b) | (np.isnan(a) & np.isnan(b))))]
                print(f"MISMATCH uid {uid_a} vs {uid_b}, columns {diff[:8]}")
                if bad > 10:
                    return 1
    print(json.dumps({"vectors_checked": checked, "mismatches": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*map(int, sys.argv[1:])))
