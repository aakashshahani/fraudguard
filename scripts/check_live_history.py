"""Does the live history match the offline features, and does keeping it live matter?

1. Every training and validation payment is replayed in time order through the serving code:
   look up its card's and client's history, compare with what the offline pipeline stored
   for that payment, then record it. The store starts empty.
2. Validation is scored twice with the frozen model: with live history, and with history that
   stopped at the end of training, which is what a service that never records would use.

The test split is not read: its rows are filtered out before anything is loaded.

    python scripts/check_live_history.py      # writes docs/live_history.md, about a minute
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validation_uncertainty import average_precision  # noqa: E402
from src.data_prep import MERGED_PARQUET  # noqa: E402
from src.feature_engineering import FEATURES_PARQUET  # noqa: E402
from src.modeling import load_Xy  # noqa: E402
from src.serving.api import load_booster  # noqa: E402
from src.serving.assemble import FastAssembler, FeatureAssembler  # noqa: E402
from src.serving.feature_store import UID_AGG_COLS, FeatureStore  # noqa: E402

HISTORY = [*UID_AGG_COLS, "card1_prior_count"]
RAW = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]
RESAMPLES = 1000


def replay(rows: pd.DataFrame, asm: FastAssembler, freeze_after: int) -> tuple[np.ndarray, np.ndarray]:
    """The history features of each row, live and as they stood after ``freeze_after`` rows."""
    live = np.empty((len(rows), len(HISTORY)))
    frozen = np.empty((len(rows) - freeze_after, len(HISTORY)))
    keyed = []
    for i, raw in enumerate(rows[RAW].to_dict("records")):
        t = {c: asm._typed(c, raw[c]) for c in RAW[1:]}
        uid = asm._uid(t)
        keyed.append((uid, t["card1"]))
        live[i] = look_up(asm.store, uid, t["card1"], raw["TransactionDT"])
        assert asm.record(raw), "a transaction id came twice"
    end = rows["TransactionDT"].iloc[freeze_after - 1] + 1  # just after the last training payment
    for i, (uid, card) in enumerate(keyed[freeze_after:]):
        frozen[i] = look_up(asm.store, uid, card, end)
    return live, frozen


def look_up(store: FeatureStore, uid: str, card, time: float) -> list[float]:
    state = store.lookup_uid(uid, time)
    return [*(state[c] for c in UID_AGG_COLS), store.lookup_card1(card, time)]


def difference(y: np.ndarray, a: np.ndarray, b: np.ndarray, card: np.ndarray) -> tuple[float, float]:
    """95% interval for PR-AUC(a) - PR-AUC(b), drawing whole cards with replacement."""
    _, member = np.unique(card, return_inverse=True)
    n = member.max() + 1
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(RESAMPLES):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[member].astype(float)
        gaps.append(average_precision(y, a, w) - average_precision(y, b, w))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    known = [("split", "in", ["train", "val"])]
    offline = pd.read_parquet(FEATURES_PARQUET, columns=["TransactionID", "split", *HISTORY], filters=known)
    raw = pd.read_parquet(MERGED_PARQUET, columns=RAW)
    rows = offline.merge(raw, on="TransactionID", validate="one_to_one")
    rows = rows.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    n_train = int((rows["split"] == "train").sum())
    assert (rows["split"].iloc[:n_train] == "train").all()

    asm = FastAssembler(FeatureAssembler.load(FeatureStore({}, {})))
    live, frozen = replay(rows, asm, n_train)
    want = rows[HISTORY].to_numpy(dtype=np.float64)
    table = ["| Feature | Payments | Identical | Largest difference |", "|---|---|---|---|"]
    for j, c in enumerate(HISTORY):
        got = live[:, j].astype(np.float32)
        gap = np.abs(got - want[:, j].astype(np.float32))
        table.append(f"| `{c}` | {len(rows):,} | {(gap == 0).mean():.3%} | {gap.max():.2g} |")
    wrong = np.abs(live - want) > 1e-3 + 1e-5 * np.abs(want)

    X, y = load_Xy("val")
    ids = pd.read_parquet(FEATURES_PARQUET, columns=["TransactionID"], filters=[("split", "==", "val")])
    order = pd.Series(np.arange(len(frozen)), index=rows["TransactionID"].iloc[n_train:])
    take = order.loc[ids["TransactionID"]].to_numpy()
    booster = load_booster()
    booster.set_param({"nthread": 0})

    def scored(history: np.ndarray) -> np.ndarray:
        Z = X.copy()
        Z[HISTORY] = history[take].astype(np.float32)
        return booster.inplace_predict(Z.to_numpy(dtype=np.float32))

    p_live, p_frozen = scored(live[n_train:]), scored(frozen)
    p_offline = booster.inplace_predict(X.to_numpy(dtype=np.float32))
    y = np.asarray(y, dtype=float)
    card = rows["card1"].iloc[n_train:].to_numpy()[take]
    low, high = difference(y, p_live, p_frozen, card)
    a, b = average_precision(y, p_live), average_precision(y, p_frozen)

    text = ("# Live history\n\nWritten by `scripts/check_live_history.py`. The test split is not read.\n\n"
            "## Is it the same history the model was trained on?\n\n"
            f"{len(rows):,} training and validation payments, replayed one at a time in time order "
            "through the serving code, starting from an empty store. Each lookup is compared with the "
            "value the offline pipeline stored for that payment, as the 32-bit numbers the model reads.\n\n"
            + "\n".join(table) + "\n\n"
            f"Lookups off by more than rounding: {int(wrong.sum()):,}. Largest change this makes to a "
            f"validation score: {np.abs(p_live - p_offline).max():.2g}.\n\n"
            "## Does keeping it live matter?\n\n"
            "The same frozen model on the validation month, with history that keeps up and with history "
            "that stopped when training ended.\n\n"
            "| History | PR-AUC |\n|---|---|\n"
            f"| Live | {a:.4f} |\n| Stopped at the end of training | {b:.4f} |\n\n"
            f"Difference {a - b:+.4f}, 95% interval {low:+.4f} to {high:+.4f} ({RESAMPLES:,} resamples of "
            "whole cards). Validation also chose the model, so read the difference, not the level.\n")
    print(text)
    (ROOT / "docs" / "live_history.md").write_text(text, encoding="utf-8", newline="\n")
    if wrong.any():
        sys.exit("the live history does not match the offline features")


if __name__ == "__main__":
    main()
