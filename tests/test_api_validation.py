"""Malformed /predict requests get a 422 with a reason, never a 500 or a silent score."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.artifacts import WINNER_BOOSTER_JSON

_SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "feature_store_snapshot.json"
_BASE = ('"card1": 10000, "TransactionAmt": 100.0, "TransactionDT": 15000000, '
         '"D1": 14, "addr1": 315, "ProductCD": "W"')

pytestmark = pytest.mark.skipif(
    not (_SNAPSHOT.exists() and WINNER_BOOSTER_JSON.exists()),
    reason="feature-store snapshot / model artifact not built",
)


@pytest.fixture(scope="module")
def client():
    os.environ["FRAUDGUARD_STORE"] = "snapshot"
    from fastapi.testclient import TestClient

    from src.serving.api import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _post(client, body: str):
    # raw text so NaN / Infinity / huge integers reach the server exactly as written
    return client.post("/predict", content=body, headers={"content-type": "application/json"})


@pytest.mark.parametrize(
    "body",
    [
        "{" + _BASE.replace('"D1": 14', '"D1": Infinity') + "}",
        "{" + _BASE + ', "V1": ' + "9" * 400 + "}",
        "{" + _BASE.replace('"D1": 14', '"D1": 1e300') + "}",
        "{" + _BASE.replace('"TransactionAmt": 100.0', '"TransactionAmt": NaN') + "}",
        "{" + _BASE + ', "adr1": 315}',             # typo of addr1
        "{" + _BASE + ', "V12": "abc"}',
        "{" + _BASE.replace('"card1": 10000', '"card1": -5') + "}",
    ],
    ids=["infinite-D1", "400-digit-V1", "D1-too-large-for-the-model", "NaN-amount", "unknown-field",
         "text-in-V12", "negative-card1"],
)
def test_malformed_requests_are_422_not_500(client, body):
    r = _post(client, body)
    assert r.status_code == 422, (r.status_code, r.text)


@pytest.mark.parametrize("score,decision", [(0.0, 0), (-1e-6, 0), (1e-6, 1)],
                         ids=["zero", "just-below", "just-above"])
def test_the_decision_uses_the_tuned_threshold(client, monkeypatch, score, decision):
    """The cost-based cut-off from Phase 5 decides, not a default like 0.5."""
    from src.artifacts import PHASE5_THRESHOLD_JSON
    from src.serving import api

    tuned = json.loads(PHASE5_THRESHOLD_JSON.read_text())["threshold"]
    prob = tuned + score if score else 0.0

    class Fixed:
        def inplace_predict(self, _):
            return [prob]

    monkeypatch.setitem(api.STATE, "model", Fixed())
    r = _post(client, "{" + _BASE + "}").json()
    assert (r["threshold"], r["decision"]) == (tuned, decision)


def test_valid_optional_fields_still_score(client):
    r = _post(client, "{" + _BASE + ', "V12": 1, "V13": null, "P_emaildomain": "gmail.com"}')
    assert r.status_code == 200, r.text
    assert 0.0 <= r.json()["fraud_probability"] <= 1.0


def test_health_reports_which_store_is_loaded(client):
    body = client.get("/health").json()
    assert body["store"] == "snapshot"
    assert body["store_uids"] > 0
    assert json.dumps(body)  # plain JSON
