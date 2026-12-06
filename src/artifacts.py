"""
Where every committed artifact lives, with no ML imports.

Training (modeling, evaluation) and serving both need these paths. Keeping them here
means the serving image imports neither scikit-learn nor imbalanced-learn just to
find a file.
"""

from __future__ import annotations

import json

from src.data_prep import PROCESSED_DIR, PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_JSON = PROCESSED_DIR / "feature_manifest.json"
WINNER_ARTIFACT = MODELS_DIR / "phase4_winner.joblib"      # the fitted pipeline (training side)
WINNER_BOOSTER_JSON = MODELS_DIR / "phase4_winner_xgb.json"  # the same booster, XGBoost's format
WINNER_META = MODELS_DIR / "phase4_winner.json"
PHASE5_THRESHOLD_JSON = MODELS_DIR / "phase5_threshold.json"


def manifest_features() -> list[str]:
    return list(json.loads(MANIFEST_JSON.read_text())["allowed_features"])
