"""Can the model's score be read as a probability? Compare what it says with what happened.

Payments are grouped by score, and each group's average score is put next to the share that
really was fraud. It also asks whether Platt scaling (fitting p = sigmoid(a * logit(score) + b))
would help: fitted on the earlier half of the validation month, measured on the later half,
because a calibration is always applied to payments that come after it.

Validation only. The test split was scored once and is not read here (load_Xy refuses it).
Validation also chose the model and the threshold, so expect later months to look worse.

    python scripts/check_calibration.py      # writes docs/calibration.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BANDS = (0, 0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.0)


def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(q) - np.log1p(-q)


def platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(a * logit(p) + b)))


def fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood, by Newton's method (logistic regression on one feature)."""
    x = np.column_stack([logit(p), np.ones(len(p))])
    w = np.array([1.0, 0.0])
    for _ in range(50):
        q = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x, x.T @ (y - q))
        w += step
        if np.abs(step).max() < 1e-10:
            return float(w[0]), float(w[1])
    raise ValueError("the fit did not converge")


def bands(y: np.ndarray, p: np.ndarray) -> list[tuple[float, float, int, float, float, float]]:
    """(from, to, payments, mean score, share that was fraud, 95% half-width) per score band."""
    out = []
    for low, high in zip(BANDS, BANDS[1:], strict=False):
        m = (p >= low) & ((p < high) | (high == 1.0))
        if n := int(m.sum()):
            f = float(y[m].mean())
            out.append((low, high, n, float(p[m].mean()), f, 1.96 * (f * (1 - f) / n) ** 0.5))
    return out


def calibration_error(y: np.ndarray, p: np.ndarray) -> float:
    return sum(n * abs(m - f) for _, _, n, m, f, _ in bands(y, p)) / len(y)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def main() -> None:
    import pandas as pd

    from src.feature_engineering import FEATURES_PARQUET
    from src.modeling import TARGET, load_Xy
    from src.serving.api import load_booster

    X, y = load_Xy("val")
    y = np.asarray(y, dtype=float)
    booster = load_booster()
    booster.set_param({"nthread": 0})
    p = booster.inplace_predict(X.to_numpy(dtype=np.float32)).astype(float)
    ids = pd.read_parquet(FEATURES_PARQUET, columns=["TransactionDT", TARGET],
                          filters=[("split", "==", "val")])
    assert (ids[TARGET].to_numpy() == y).all(), "rows out of step with the scores"

    lines = ["| Score | Payments | Average score | Really fraud |", "|---|---|---|---|"]
    lines += [f"| {lo:.2f} to {hi:.2f} | {n:,} | {m:.1%} | {f:.1%} (+/- {h:.1%}) |"
              for lo, hi, n, m, f, h in bands(y, p)]
    early, late = np.array_split(np.argsort(ids["TransactionDT"].to_numpy(), kind="mergesort"), 2)
    fixed = platt(p[late], *fit_platt(p[early], y[early]))
    compare = ["| Later half of validation | Log loss | Calibration error |", "|---|---|---|"]
    compare += [f"| {name} | {log_loss(y[late], q):.4f} | {calibration_error(y[late], q):.4f} |"
                for name, q in (("Score as it is", p[late]), ("After Platt scaling", fixed))]
    text = ("# Can the score be read as a probability?\n\n"
            "Written by `scripts/check_calibration.py`, on validation. The test split is not read.\n\n"
            + "\n".join(lines) + "\n\n## Would a calibration step help?\n\n" + "\n".join(compare) + "\n\n"
            "Fitted on the earlier half, measured on the later half. Lower is better. Calibration error is "
            "the average gap between score and outcome over the bands above.\n\n"
            "Validation also chose the model and the threshold, and fraud drifts, so later months will "
            "fit less well than this. The intervals treat payments as independent, which makes them a "
            "little too narrow: frauds on one card come together.\n")
    print(text)
    (ROOT / "docs" / "calibration.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
