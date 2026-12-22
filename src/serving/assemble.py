"""
FraudGuard — Phase 7 Part B core: raw transaction -> model feature vector.

This is where training/serving skew would live, so it reuses Phase 2/2.5's EXACT
artifacts and rules (persisted encoders keyed the same way as apply_frequency /
apply_label, the same missingness/sentinel logic, the same uid construction) and
assembles the vector in ``feature_manifest.json``'s exact column order. The Part C
consistency test asserts this reproduces the offline ``features.parquet`` vector
column-for-column.

Order of operations mirrors Phase 2 precisely:
  1. missingness signals (has_identity, v_missing_count) from RAW values,
  2. aggregate lookups by RAW card1/uid (before card1 is encoded),
  3. log1p, then
  4. categorical encoding (overwrites the raw categorical columns), then
  5. V-column -999 sentinel fill (after v_missing_count is counted).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.artifacts import MODELS_DIR, manifest_features
from src.feature_engineering import (
    MISSING_TOKEN,
    UNKNOWN_LABEL,
    V_FILL_SENTINEL,
)
from src.serving.feature_store import FeatureStore
from src.uid_features import build_uid

ENCODERS_JSON = MODELS_DIR / "phase2_encoders.json"
RAW_SCHEMA_JSON = MODELS_DIR / "serving_raw_schema.json"

_V_RE = re.compile(r"V\d+")


class FeatureAssembler:
    def __init__(self, encoders: dict, raw_schema: dict, manifest: list[str],
                 store: FeatureStore):
        self.freq = encoders["frequency"]
        self.label = encoders["label"]
        self.raw_schema = raw_schema
        self.manifest = manifest
        self.store = store
        self._id_cols = [c for c in raw_schema if c.startswith("id_")] + [
            c for c in ("DeviceType", "DeviceInfo") if c in raw_schema]
        self._v_cols = [c for c in raw_schema if _V_RE.fullmatch(c)]

    @classmethod
    def load(cls, store: FeatureStore) -> FeatureAssembler:
        return cls(
            encoders=json.loads(ENCODERS_JSON.read_text()),
            raw_schema=json.loads(RAW_SCHEMA_JSON.read_text()),
            manifest=manifest_features(),
            store=store,
        )

    # ---- raw dict -> typed 1-row frame ----------------------------------- #
    def _raw_frame(self, raw: dict) -> pd.DataFrame:
        # Coerce every numeric field in ONE vectorized call (and every string
        # field in another), then build the frame once. Converting ~440 one-row
        # columns individually dominated per-request latency.
        str_cols = [c for c, dt in self.raw_schema.items() if dt in ("str", "string", "object")]
        num_cols = [c for c in self.raw_schema if c not in set(str_cols)]
        strs = pd.Series([raw.get(c) for c in str_cols], dtype=object).astype("string")  # None -> <NA>
        nums = pd.to_numeric(pd.Series([raw.get(c) for c in num_cols], dtype=object),
                             errors="coerce").astype("float64").to_numpy()

        columns: dict[str, object] = {}
        for c, v in zip(str_cols, strs, strict=True):
            columns[c] = pd.array([v], dtype="string")
        for c, x in zip(num_cols, nums, strict=True):
            dt = np.dtype(self.raw_schema[c])
            if dt.kind in "iu":
                info = np.iinfo(dt)
                # Missing values can't be ints, and an out-of-range value must
                # never be narrowed: pandas wraps silently (card1=999999 as int16
                # becomes 16959 — a real card), which would score an unknown card
                # with another card's encodings and history. Keep both as float.
                if np.isnan(x) or not (info.min <= x <= info.max):
                    columns[c] = np.array([x], dtype="float64")
                    continue
            columns[c] = np.array([x], dtype=dt)   # exact merged dtype (matters for
                                                   # string-key encoding fidelity)
        return pd.DataFrame(columns)[list(self.raw_schema)]

    # ---- the assembly ---------------------------------------------------- #
    def assemble(self, raw: dict) -> pd.DataFrame:
        return self.assemble_with_uid(raw)[0]

    def assemble_with_uid(self, raw: dict) -> tuple[pd.DataFrame, str]:
        """The model vector plus the reconstructed uid, from ONE pass over the
        raw frame (serving needs both; typing ~440 columns twice per request
        was pure overhead)."""
        df = self._raw_frame(raw)

        # 1-3. engineered features computed from RAW (before card1 is encoded),
        #      collected into one frame so the wide df isn't fragmented.
        day = (df["TransactionDT"] // 86_400).astype("int32")
        d1_norm = (df["D1"] - day).astype("float32")
        uid = build_uid(df["card1"], df["addr1"], d1_norm).iloc[0]
        time = float(df["TransactionDT"].iloc[0])
        ustate = self.store.lookup_uid(uid, time)
        eng = pd.DataFrame({
            "has_identity": df[self._id_cols].notna().any(axis=1).to_numpy(),
            "v_missing_count": df[self._v_cols].isna().sum(axis=1).astype("int16").to_numpy(),
            "TransactionAmt_log1p": np.log1p(df["TransactionAmt"]).astype("float32").to_numpy(),
            "uid_prior_count": np.int64(ustate["uid_prior_count"]),
            "uid_amt_expanding_mean": np.float32(ustate["uid_amt_expanding_mean"]),
            "uid_amt_expanding_std": np.float32(ustate["uid_amt_expanding_std"]),
            "card1_prior_count": np.int64(self.store.lookup_card1(df["card1"].iloc[0], time)),
        })

        # 4. categorical encoding (persisted maps — NEVER refit here). Same keys as
        #    apply_frequency/apply_label (_as_cat: astype("string"), NaN -> token),
        #    computed for every encoded column in one call and looked up in the
        #    dicts directly; a per-column Series.map was most of the request time.
        enc_cols = [c for c in (*self.freq, *self.label) if c in df.columns]
        keys = df[enc_cols].astype("string").fillna(MISSING_TOKEN).iloc[0]
        encoded = {c: np.array([self.freq[c].get(keys[c], 0)], dtype="int64")
                   for c in self.freq if c in df.columns}
        encoded.update({c: np.array([self.label[c].get(keys[c], UNKNOWN_LABEL)], dtype="int64")
                        for c in self.label if c in df.columns})

        # 5. V-column sentinel (after v_missing_count already counted)
        filled = df[self._v_cols].fillna(V_FILL_SENTINEL)

        rest = [c for c in df.columns if c not in encoded and c not in set(self._v_cols)]
        df = pd.concat([df[rest].reset_index(drop=True), pd.DataFrame(encoded),
                        filled.reset_index(drop=True), eng], axis=1)
        missing = [c for c in self.manifest if c not in df.columns]
        if missing:
            raise RuntimeError(f"Assembled frame missing manifest columns: {missing[:5]}")
        return df[self.manifest], uid

    def uid_for(self, raw: dict) -> str:
        """Expose the reconstructed uid (handy for diagnostics / unknown-key checks)."""
        df = self._raw_frame(raw)
        day = (df["TransactionDT"] // 86_400).astype("int32")
        d1_norm = (df["D1"] - day).astype("float32")
        return build_uid(df["card1"], df["addr1"], d1_norm).iloc[0]


# --------------------------------------------------------------------------- #
# Fast path: the same features as assemble(), built straight into a numpy row.
#
# assemble() is the reference: it mirrors Phase 2's pandas code line for line, which
# is what makes the skew test meaningful, but a one-row, 433-column DataFrame costs
# ~30 ms of pandas overhead per request. FastAssembler computes each manifest column
# directly with the same typing, keys and sentinels, and tests/test_temporal_split.py
# checks the two produce identical vectors (scripts/check_fast_assembler.py does the
# same over thousands of real transactions when the dataset is present).
# --------------------------------------------------------------------------- #
import math  # noqa: E402

_ENGINEERED = ("has_identity", "v_missing_count", "TransactionAmt_log1p", "uid_prior_count",
               "uid_amt_expanding_mean", "uid_amt_expanding_std", "card1_prior_count")


def _int_str(x) -> str:
    """uid_features._as_int_str for one value: round half to even, NaN -> token."""
    return MISSING_TOKEN if not math.isfinite(x) else str(int(np.round(x)))


class FastAssembler:
    def __init__(self, ref: FeatureAssembler):
        self.store = ref.store
        self.freq, self.label = ref.freq, ref.label
        schema = ref.raw_schema
        self._str = {c for c, dt in schema.items() if dt in ("str", "string", "object")}
        self._dtype = {c: np.dtype(dt) for c, dt in schema.items() if c not in self._str}
        self._id_cols, self._v_cols = ref._id_cols, ref._v_cols
        self.manifest = ref.manifest
        v = set(self._v_cols)
        self._plan = [
            ("eng" if c in _ENGINEERED else "freq" if c in self.freq else
             "label" if c in self.label else "v" if c in v else "raw", c)
            for c in self.manifest
        ]
        self._needed = sorted({c for k, c in self._plan if k != "eng"}
                              | set(self._id_cols) | v
                              | {"TransactionDT", "TransactionAmt", "card1", "addr1", "D1"})

    def _typed(self, c: str, x):
        """One raw field typed exactly as _raw_frame types it (None = missing string)."""
        if c in self._str:
            if x is None or (isinstance(x, float) and math.isnan(x)):
                return None
            return str(x)
        try:
            f = float(x)
        except (TypeError, ValueError, OverflowError):
            f = math.nan
        if not math.isfinite(f):
            f = math.nan                      # the API rejects these; never crash here
        dt = self._dtype[c]
        if dt.kind in "iu":
            info = np.iinfo(dt)
            if math.isnan(f) or not (info.min <= f <= info.max):
                return np.float64(f)          # never narrow an out-of-range id
            return dt.type(int(f))            # numpy truncates toward zero too
        return dt.type(f)

    @staticmethod
    def _missing(v) -> bool:
        return v is None or (not isinstance(v, str) and math.isnan(v))

    def _key(self, v) -> str:
        """_as_cat for one value: the string pandas' astype("string") produces."""
        return MISSING_TOKEN if self._missing(v) else (v if isinstance(v, str) else str(v))

    @staticmethod
    def _uid(t: dict) -> str:
        day = np.int32(np.floor_divide(t["TransactionDT"], 86_400))
        d1_norm = np.float32(np.float64(t["D1"]) - day)
        return f"{_int_str(t['card1'])}_{_int_str(t['addr1'])}_{_int_str(d1_norm)}"

    def record(self, raw: dict) -> bool:
        """Add a payment to the store under the same keys ``vector`` looks it up by."""
        keys = ("TransactionDT", "TransactionAmt", "card1", "addr1", "D1")
        t = {c: self._typed(c, raw.get(c)) for c in keys}
        return self.store.record(int(raw["TransactionID"]), self._uid(t), t["card1"],
                                 int(t["TransactionDT"]), float(t["TransactionAmt"]))

    def vector(self, raw: dict) -> tuple[np.ndarray, str]:
        t = {c: self._typed(c, raw.get(c)) for c in self._needed}
        uid = self._uid(t)
        time = float(t["TransactionDT"])
        ustate = self.store.lookup_uid(uid, time)
        eng = {
            "has_identity": float(any(not self._missing(t[c]) for c in self._id_cols)),
            "v_missing_count": float(sum(math.isnan(t[c]) for c in self._v_cols)),
            "TransactionAmt_log1p": np.log1p(t["TransactionAmt"]),
            "uid_prior_count": ustate["uid_prior_count"],
            "uid_amt_expanding_mean": np.float32(ustate["uid_amt_expanding_mean"]),
            "uid_amt_expanding_std": np.float32(ustate["uid_amt_expanding_std"]),
            "card1_prior_count": self.store.lookup_card1(t["card1"], time),
        }

        out = np.empty(len(self._plan), dtype=np.float32)
        for i, (kind, c) in enumerate(self._plan):
            if kind == "raw":
                out[i] = t[c]
            elif kind == "v":
                out[i] = V_FILL_SENTINEL if math.isnan(t[c]) else t[c]
            elif kind == "freq":
                out[i] = self.freq[c].get(self._key(t[c]), 0)
            elif kind == "label":
                out[i] = self.label[c].get(self._key(t[c]), UNKNOWN_LABEL)
            else:
                out[i] = eng[c]
        return out, uid
