"""
FraudGuard — Phase 7 Part A: in-memory feature store.

For each ``card1`` and each ``uid`` it answers what Phase 2 / 2.5 computed offline: how
many payments came strictly earlier, and the mean and std of their amounts.

What it knows comes from two places:
- a starting state, the aggregates over everything the store was built from, which
  counts as earlier than any payment it is asked about;
- payments recorded since with ``record``. These keep their times, so a lookup at time
  t counts the ones strictly before t: two payments in the same second don't see each
  other, and one that arrives late changes only the lookups after its own time.

Two constructors:
- ``from_parquet`` — production build over the full engineered dataset (needs the
  raw card1/addr1 from train_merged to reconstruct the uid key, exactly as
  Phase 2.5 did).
- ``from_snapshot`` — load a tiny committed snapshot (used by CI / the skew test,
  and for lightweight deployments), so nothing here needs the full Kaggle data.

Unknown keys (no prior history) fall back to the Phase 2.5 insufficient-history
sentinel convention — never a crash, never a silent zero for the amount stats.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from pathlib import Path
from threading import Lock

import pandas as pd

from src.uid_features import UID_SENTINEL, build_uid

UID_AGG_COLS = ["uid_prior_count", "uid_amt_expanding_mean", "uid_amt_expanding_std"]

# Sentinel state for a key with no history (matches Phase 2.5: 0 priors -> mean/std
# undefined -> -999; count 0).
UNKNOWN_UID_STATE = {
    "uid_prior_count": 0,
    "uid_amt_expanding_mean": float(UID_SENTINEL),
    "uid_amt_expanding_std": float(UID_SENTINEL),
}
UNKNOWN_CARD1_COUNT = 0


class _Payments:
    """One client's recorded payments in time order, with running totals before each."""

    __slots__ = ("times", "amounts", "sums", "squares")

    def __init__(self, start_sum: float = 0.0, start_squares: float = 0.0):
        self.times: list[int] = []
        self.amounts: list[float] = []
        self.sums = [start_sum]            # sums[i] = total of the start and the first i payments
        self.squares = [start_squares]

    def add(self, time: int, amount: float) -> None:
        i = bisect_left(self.times, time)  # the end of the list, unless it arrives late
        self.times.insert(i, time)
        self.amounts.insert(i, amount)
        del self.sums[i + 1:], self.squares[i + 1:]
        for a in self.amounts[i:]:
            self.sums.append(self.sums[-1] + a)
            self.squares.append(self.squares[-1] + a * a)


def _totals(state: dict | None) -> tuple[float, float]:
    """Sum and sum of squares behind a stored count, mean and std."""
    n = state["uid_prior_count"] if state else 0
    if n == 0:
        return 0.0, 0.0
    mean = state["uid_amt_expanding_mean"]
    spread = state["uid_amt_expanding_std"] ** 2 * (n - 1) if n >= 2 else 0.0
    return n * mean, spread + n * mean * mean


class FeatureStore:
    def __init__(self, uid_state: dict[str, dict], card1_state: dict[str, int]):
        self._uid = uid_state
        self._card1 = card1_state
        self._uid_payments: dict[str, _Payments] = {}
        self._card1_times: dict[str, list[int]] = {}
        self._recorded: set[int] = set()
        self._lock = Lock()                # the API records and looks up from several threads

    # ---- live updates ---------------------------------------------------- #
    def record(self, transaction_id: int, uid: str, card1, time: int, amount: float) -> bool:
        """Add one payment to its card's and client's history. False if this
        transaction id is already in, so a caller can safely send it again."""
        with self._lock:
            if transaction_id in self._recorded:
                return False
            if uid not in self._uid_payments:
                self._uid_payments[uid] = _Payments(*_totals(self._uid.get(uid)))
            self._uid_payments[uid].add(time, amount)
            times = self._card1_times.setdefault(str(card1), [])
            times.insert(bisect_left(times, time), time)
            self._recorded.add(transaction_id)
            return True

    @property
    def recorded(self) -> int:
        return len(self._recorded)

    # ---- constructors ---------------------------------------------------- #
    @classmethod
    def from_parquet(cls, features_parquet: Path, merged_parquet: Path) -> FeatureStore:
        """Production build over the full engineered dataset."""
        feats = pd.read_parquet(features_parquet, columns=["TransactionID", "D1_normalized"])
        raw = pd.read_parquet(merged_parquet,
                              columns=["TransactionID", "card1", "addr1", "TransactionAmt"])
        df = feats.merge(raw, on="TransactionID", how="left")
        df["uid"] = build_uid(df["card1"], df["addr1"], df["D1_normalized"])
        return cls._build(df)

    @classmethod
    def _build(cls, df: pd.DataFrame) -> FeatureStore:
        """State for a transaction after the end of ``df``: every row is strictly
        earlier, so priors = the key's full history. (Copying the last row's
        stored features would be off by one — those exclude that row itself — so
        a client with one past transaction would look like it had none.)"""
        amt = df["TransactionAmt"].astype("float64")
        g = amt.groupby(df["uid"], sort=False)
        stats = pd.DataFrame({"n": g.size(), "avg": g.mean(), "sd": g.std(ddof=1)})
        uid_state = {
            r.Index: {
                "uid_prior_count": int(r.n),
                "uid_amt_expanding_mean": float(r.avg),
                # sample std is undefined below two observations -> Phase 2.5 sentinel
                "uid_amt_expanding_std": float(r.sd) if r.n >= 2 else float(UID_SENTINEL),
            }
            for r in stats.itertuples()
        }
        card1_state = {str(int(k)): int(v)
                       for k, v in df.groupby("card1", sort=False).size().items()}
        return cls(uid_state, card1_state)

    @classmethod
    def from_snapshot(cls, path: Path) -> FeatureStore:
        snap = json.loads(Path(path).read_text())
        return cls(snap["uid_state"], snap["card1_state"])

    # ---- persistence ----------------------------------------------------- #
    def save(self, path: Path) -> None:
        """The starting state only: recorded payments live in memory."""
        Path(path).write_text(json.dumps(
            {"uid_state": self._uid, "card1_state": self._card1}, indent=2))

    # ---- lookups --------------------------------------------------------- #
    def lookup_uid(self, uid: str, time: float) -> dict:
        """The client's count, mean and std over payments strictly before ``time``;
        the sentinel state if there are none."""
        start = self._uid.get(uid, UNKNOWN_UID_STATE)
        with self._lock:
            payments = self._uid_payments.get(uid)
            i = bisect_left(payments.times, time) if payments else 0
            if i == 0:
                return dict(start)
            total, squares = payments.sums[i], payments.squares[i]
        n = start["uid_prior_count"] + i
        spread = max(squares - total * total / n, 0.0)  # rounding can leave a tiny negative
        return {
            "uid_prior_count": n,
            "uid_amt_expanding_mean": total / n,
            "uid_amt_expanding_std": math.sqrt(spread / (n - 1)) if n >= 2 else float(UID_SENTINEL),
        }

    def lookup_card1(self, card1, time: float) -> int:
        """Payments on this card strictly before ``time``; 0 if it has never been seen."""
        key = str(card1)
        with self._lock:
            return int(self._card1.get(key, UNKNOWN_CARD1_COUNT)) + bisect_left(
                self._card1_times.get(key, ()), time)

    def has_uid(self, uid: str, time: float) -> bool:
        with self._lock:
            payments = self._uid_payments.get(uid)
            return uid in self._uid or bool(payments and bisect_left(payments.times, time))

    def __len__(self) -> int:
        return len(self._uid)
