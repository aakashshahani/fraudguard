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

POST /transactions adds a payment to its card's and client's history, so the next one is
scored knowing about it. Scoring never records anything: a payment can be scored twice,
or scored and then abandoned. History is held in this process's memory. It starts from
the data the store was built from (/health says which: "full" or "snapshot"), and
payments recorded since are lost on a restart and not shared between workers.

Requests are validated before scoring: only fields in models/serving_raw_schema.json
are accepted, numeric fields must be finite numbers (or null), and anything else is a
422, never a 500.

Run
---
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path
from typing import Any

import xgboost as xgb
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.artifacts import PHASE5_THRESHOLD_JSON, WINNER_BOOSTER_JSON
from src.data_prep import MERGED_PARQUET
from src.feature_engineering import FEATURES_PARQUET
from src.serving.assemble import RAW_SCHEMA_JSON, FastAssembler, FeatureAssembler
from src.serving.feature_store import FeatureStore

FIXTURE_SNAPSHOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "feature_store_snapshot.json"

MAX_FLOAT32 = 3.4e38  # the model's features are 32-bit: anything larger would reach it as infinity

log = logging.getLogger("fraudguard.api")
STATE: dict[str, Any] = {}


def _build_store() -> tuple[FeatureStore, str]:
    """Full-data store in production; the tiny committed snapshot otherwise (CI/demo)."""
    import os
    if os.environ.get("FRAUDGUARD_STORE") != "snapshot" and (
            FEATURES_PARQUET.exists() and MERGED_PARQUET.exists()):
        log.info("Building feature store from full engineered data")
        return FeatureStore.from_parquet(FEATURES_PARQUET, MERGED_PARQUET), "full"
    log.info("Loading committed feature-store snapshot")
    return FeatureStore.from_snapshot(FIXTURE_SNAPSHOT), "snapshot"


def load_booster() -> xgb.Booster:
    booster = xgb.Booster(model_file=str(WINNER_BOOSTER_JSON))
    # one row per request: a thread pool costs far more than it saves
    booster.set_param({"nthread": 1})
    return booster


def build_state() -> dict:
    store, kind = _build_store()
    return {
        "model": load_booster(),
        "threshold": float(json.loads(PHASE5_THRESHOLD_JSON.read_text())["threshold"]),
        "assembler": FastAssembler(FeatureAssembler.load(store)),
        "store": store,
        "store_kind": kind,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE.update(build_state())
    log.info("Loaded model + threshold %.4f + store (%d uids)",
             STATE["threshold"], len(STATE["store"]))
    yield
    STATE.clear()


app = FastAPI(title="FraudGuard", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # the default body echoes the offending input, and a NaN or Infinity there cannot
    # be written as JSON, which turned a bad request into a 500
    detail = [{"loc": list(e.get("loc", ())), "msg": str(e.get("msg", "")),
               "type": str(e.get("type", ""))} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@cache
def _raw_schema() -> dict[str, str]:
    return json.loads(RAW_SCHEMA_JSON.read_text())


def _check_extra(value: Any, dtype: str | None) -> str | None:
    """Why an optional field is unacceptable, or None if it is fine."""
    if dtype is None:
        return "not a raw IEEE-CIS field this model knows"
    if value is None:
        return None
    if dtype in ("str", "string", "object"):
        return None if isinstance(value, str | int | float) else "expected a string"
    if isinstance(value, bool):
        return "expected a number"
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return "expected a number"
    return None if abs(f) <= MAX_FLOAT32 else "expected a finite number"  # also refuses NaN


class Transaction(BaseModel):
    """A raw transaction. Only the fields every score depends on are required;
    any other raw IEEE-CIS field (D1, addr1, V*, id_* …) may be sent as-is and
    missing ones are treated as missing, exactly as in training. Unknown field
    names, non-numeric values in numeric fields, and NaN/Infinity are rejected."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    TransactionDT: int = Field(..., ge=0, le=2**31, description="Seconds from the dataset's reference time")
    TransactionAmt: float = Field(..., ge=0, le=1e9, description="Amount in USD")
    card1: int = Field(..., ge=0, le=2**31, description="Card identifier")

    @model_validator(mode="after")
    def _known_finite_extras(self) -> Transaction:
        schema = _raw_schema()
        problems = [f"{k}: {why}" for k, v in (self.model_extra or {}).items()
                    if (why := _check_extra(v, schema.get(k)))]
        if problems:
            raise ValueError("; ".join(problems))
        return self


class Payment(Transaction):
    """A payment that went through, to be counted in later scores."""

    TransactionID: int = Field(..., ge=0, le=2**63 - 1, description="The same id twice counts once")


class RecordResponse(BaseModel):
    recorded: bool = Field(..., description="False = this TransactionID was already in the history")


class PredictResponse(BaseModel):
    fraud_probability: float = Field(..., ge=0, le=1, description=(
        "Model score in [0, 1]. It ranks transactions; between about 0.05 and 0.8 it is lower than "
        "the real share of fraud (docs/calibration.md)"))
    decision: int = Field(..., description="1 = block (fraud), 0 = allow")
    threshold: float
    uid_known: bool = Field(..., description="False = no prior history for this card/uid (sentinel used)")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "store": STATE.get("store_kind"),
            "store_uids": len(STATE.get("store", []) or []),
            "recorded": STATE["store"].recorded if "store" in STATE else 0}


@app.post("/transactions", response_model=RecordResponse)
def record(payment: Payment) -> RecordResponse:
    """Add one payment to the history that later scores are based on."""
    return RecordResponse(recorded=STATE["assembler"].record(payment.model_dump()))


@app.post("/predict", response_model=PredictResponse)
def predict(transaction: Transaction) -> PredictResponse:
    """Score one transaction against its card's and client's strictly earlier payments."""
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
        uid_known=STATE["store"].has_uid(uid, transaction.TransactionDT),
    )
