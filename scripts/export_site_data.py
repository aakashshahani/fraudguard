"""
Export what the static site shows, as aggregates only.

The IEEE-CIS data can't be redistributed, so the site gets no transactions: only
counts, curves and summaries computed from them.

* threshold table: the frozen model's scores on the VALIDATION split (where the
  threshold was chosen), as confusion counts at ~400 thresholds, so the page can
  recompute precision, recall and cost for any threshold and cost ratio;
* daily volume and fraud counts over the 183 days, with the split boundaries;
* global feature attributions (mean |SHAP|, XGBoost's exact TreeSHAP via
  pred_contribs) on a validation sample;
* per-feature adversarial-validation AUCs (Phase 3);
* the test results recorded once in Phase 5, read from the committed docs, not
  recomputed: the test split is never scored here (load_Xy refuses it).

    python scripts/export_site_data.py            # -> site/data/
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifacts import PHASE5_THRESHOLD_JSON  # noqa: E402
from src.data_prep import PROCESSED_DIR  # noqa: E402
from src.feature_engineering import FEATURES_PARQUET  # noqa: E402
from src.modeling import TARGET, evaluate, load_Xy, manifest_features  # noqa: E402
from src.monitoring import HISTORY_FEATURES  # noqa: E402
from src.serving.api import load_booster  # noqa: E402


def _threshold_table(y: np.ndarray, p: np.ndarray) -> dict:
    grid = np.unique(np.round(np.concatenate([
        np.geomspace(0.002, 0.2, 260), np.linspace(0.2, 0.99, 140)]), 4))
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    tp_cum, fp_cum = np.cumsum(ys), np.cumsum(1 - ys)
    k = np.searchsorted(-ps, -grid, side="right")      # rows with p >= threshold
    tp = np.where(k > 0, tp_cum[np.maximum(k - 1, 0)], 0)
    fp = np.where(k > 0, fp_cum[np.maximum(k - 1, 0)], 0)
    return {"thresholds": grid.tolist(), "tp": tp.astype(int).tolist(),
            "fp": fp.astype(int).tolist(), "positives": int(y.sum()), "n": int(len(y))}


def _recorded_test_results() -> dict:
    doc = (ROOT / "docs" / "phase5_results.md").read_text(encoding="utf-8")
    pr_auc = float(re.search(r"Test PR-AUC \((0\.\d+)\)", doc).group(1))
    prec = float(re.search(r"\| Precision \| (0\.\d+) \|", doc).group(1))
    rec = float(re.search(r"\| Recall \| (0\.\d+) \|", doc).group(1))
    return {"pr_auc": pr_auc, "precision": prec, "recall": rec}


def main(out_dir: str = "site/data") -> None:
    out = ROOT / out_dir
    out.mkdir(parents=True, exist_ok=True)
    booster = load_booster()
    booster.set_param({"nthread": 0})                  # batch scoring: use every core
    feats = manifest_features()

    X, y = load_Xy("val")
    Xv = X.to_numpy(dtype=np.float32)
    p = booster.inplace_predict(Xv)
    val = evaluate(y, p)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(Xv), 20_000, replace=False)
    contrib = booster.predict(xgb.DMatrix(Xv[idx], feature_names=feats), pred_contribs=True)
    mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)     # last column is the bias
    share = mean_abs / mean_abs.sum()
    top = np.argsort(-share)[:15]
    history_share = float(share[[feats.index(f) for f in HISTORY_FEATURES if f in feats]].sum())

    labels = pd.read_parquet(FEATURES_PARQUET, columns=["TransactionDT", "split", TARGET])
    day = (labels["TransactionDT"] // 86_400).astype(int)
    daily = labels.groupby(day)[TARGET].agg(["size", "sum"])
    prevalence = labels.groupby("split")[TARGET].mean().round(4).to_dict()
    bounds = json.loads((PROCESSED_DIR / "split_boundaries.json").read_text())
    adv = json.loads((PROCESSED_DIR / "adversarial_validation_report.json").read_text())

    site = {
        "validation": {**{k: round(float(v), 4) for k, v in val.items() if np.isscalar(v)},
                       "table": _threshold_table(y.astype(int), p)},
        "threshold": json.loads(PHASE5_THRESHOLD_JSON.read_text()),
        "test_recorded": _recorded_test_results(),
        "prevalence": prevalence,
        "daily": {"day": daily.index.tolist(), "n": daily["size"].astype(int).tolist(),
                  "fraud": daily["sum"].astype(int).tolist()},
        "split_days": {s: [bounds[s]["day_min"], bounds[s]["day_max"]] for s in ("train", "val", "test")},
        "split_sizes": {s: bounds[s]["n"] for s in ("train", "val", "test")},
        "shap_top": [{"feature": feats[i], "share": round(float(share[i]), 4)} for i in top],
        "shap_history_share": round(history_share, 4),
        "adversarial": {
            "overall_all": adv["overall_adversarial_auc_all_candidates"],
            "overall_kept": adv["overall_adversarial_auc_allowed_set"],
            "threshold": adv["drift_threshold"],
            "features": adv["features"][:15],
        },
        "latency": json.loads((ROOT / "reports" / "figures" / "phase7_latency.json").read_text()),
        "n_features": len(feats),
    }
    (out / "results.json").write_text(json.dumps(site, separators=(",", ":")))
    print(f"validation PR-AUC {val['val_pr_auc']:.4f} (Phase 5 recorded 0.5937), "
          f"history features {history_share:.1%} of attribution -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
