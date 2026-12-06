"""
FraudGuard — Phase 7 Part B: FastAPI scoring service.

POST /predict accepts the RAW pre-engineering transaction fields a real upstream
system would send. The service looks up current aggregate state from the in-memory
feature store, applies Phase 2's persisted encoders + missingness/sentinel logic,
assembles the feature vector in the manifest's exact order, and scores it with
Phase 5's frozen model + threshold. Nothing is retrained or re-tuned.

The vector is built by FastAssembler (numpy, ~0.4 ms) rather than the reference
pandas FeatureAssembler (~30 ms); tests require the two to agree exactly. The model is
the Phase 4 booster loaded from XGBoost's own JSON format with one thread: no pickle,
no scikit-learn in the image, and the same probabilities as the joblib pipeline.

Unknown card1/uid (no history) fall back to the Phase 2.5 insufficient-history
sentinel via the feature store — never a crash, never a silent zero.

Run
---
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.artifacts import PHASE5_THRESHOLD_JSON, WINNER_BOOSTER_JSON
from src.data_prep import MERGED_PARQUET
from src.feature_engineering import FEATURES_PARQUET
from src.serving.assemble import FastAssembler, FeatureAssembler
from src.serving.feature_store import FeatureStore

FIXTURE_SNAPSHOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "feature_store_snapshot.json"

log = logging.getLogger("fraudguard.api")
STATE: dict[str, Any] = {}


def _build_store() -> FeatureStore:
    """Full-data store in production; the tiny committed snapshot otherwise (CI/demo)."""
    import os
    if os.environ.get("FRAUDGUARD_STORE") != "snapshot" and (
            FEATURES_PARQUET.exists() and MERGED_PARQUET.exists()):
        log.info("Building feature store from full engineered data")
        return FeatureStore.from_parquet(FEATURES_PARQUET, MERGED_PARQUET)
    log.info("Loading committed feature-store snapshot")
    return FeatureStore.from_snapshot(FIXTURE_SNAPSHOT)


def load_booster() -> xgb.Booster:
    booster = xgb.Booster(model_file=str(WINNER_BOOSTER_JSON))
    # one row per request: a thread pool costs far more than it saves
    booster.set_param({"nthread": 1})
    return booster


def build_state() -> dict:
    store = _build_store()
    return {
        "model": load_booster(),
        "threshold": float(json.loads(PHASE5_THRESHOLD_JSON.read_text())["threshold"]),
        "assembler": FastAssembler(FeatureAssembler.load(store)),
        "store": store,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.update(build_state())
    log.info("Loaded model + threshold %.4f + store (%d uids)",
             STATE["threshold"], len(STATE["store"]))
    yield
    STATE.clear()


app = FastAPI(title="FraudGuard", version="1.0", lifespan=lifespan)


class Transaction(BaseModel):
    """A raw transaction. Only the fields every score depends on are required;
    any other raw IEEE-CIS field (D1, addr1, V*, id_* …) may be sent as-is and
    missing ones are treated as missing, exactly as in training."""

    model_config = ConfigDict(extra="allow")

    TransactionDT: int = Field(..., ge=0, description="Seconds from the dataset's reference time")
    TransactionAmt: float = Field(..., ge=0, description="Amount in USD")
    card1: int = Field(..., description="Card identifier")


class PredictResponse(BaseModel):
    fraud_probability: float = Field(..., ge=0, le=1)
    decision: int = Field(..., description="1 = block (fraud), 0 = allow")
    threshold: float
    uid_known: bool = Field(..., description="False = no prior history for this card/uid (sentinel used)")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "store_uids": len(STATE.get("store", []) or [])}


@app.post("/predict", response_model=PredictResponse)
def predict(transaction: Transaction) -> PredictResponse:
    # Missing TransactionDT/TransactionAmt/card1 used to crash feature assembly
    # with a 500; the model above turns that into a clear 422.
    raw = transaction.model_dump()
    asm: FastAssembler = STATE["assembler"]
    vector, uid = asm.vector(raw)
    prob = float(STATE["model"].inplace_predict(vector[None, :])[0])
    thr = STATE["threshold"]
    return PredictResponse(
        fraud_probability=prob,
        decision=int(prob >= thr),
        threshold=thr,
        uid_known=STATE["store"].has_uid(uid),
    )
