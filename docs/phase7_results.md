# Phase 7 — Serving, Testing, CI & Documentation

The final phase wraps the frozen model into a service. It is **read-only** against
Phase 5's model + threshold and Phase 2's persisted encoders — nothing is
retrained, re-thresholded, or re-engineered.

## Part A — In-memory feature store

`src/serving/feature_store.py` loads the engineered data once at startup and holds,
per `card1` and per `uid`, the **latest** expanding-aggregate state as of the
dataset's final timestamp — a stand-in for the live state a real feature store
(Feast/Tecton + Redis) would maintain. Unknown `card1`/`uid` (no prior history)
fall back to the **Phase 2.5 insufficient-history sentinel** (`uid_prior_count=0`,
mean/std `= -999`), never a crash or a silent zero. Phase 2's frequency/label maps
are persisted (`models/phase2_encoders.json`) and reloaded verbatim — never refit
at serving time.

## Part B — FastAPI `/predict`

Raw pre-engineering fields → feature-store lookup by `card1`/`uid` → persisted
encoders → Phase 2 missingness/`-999` sentinel logic → assemble in
`feature_manifest.json`'s exact column order → score with the frozen XGBoost model +
threshold. Response: `{fraud_probability, decision, threshold, uid_known}`.

## Part C — Training/serving skew guardrail (the critical test)

10 synthetic transactions are committed as a fixture (raw fields **and** their
precomputed offline feature vectors). `test_serving_assembly_matches_offline_features_no_skew`
feeds each transaction's raw fields through the live serving assembly and asserts the
result equals the offline `features.parquet` vector **column-for-column (all 438)**.
This is the direct catch for training/serving skew — a wrong encoder, a mis-filled
sentinel, or a column-order slip fails it loudly. It runs in CI on the committed
fixtures with **no Kaggle data**: `scripts/build_serving_artifacts.py` draws each field
independently from training-split values, jitters the amount, gives each transaction a
short synthetic history, and computes the expected vector with the offline Phase 2 / 2.5
functions. (Earlier commits used 10 real test-split rows here; they were replaced, and the
git history was not rewritten.)

> Design note: the fixtures are chosen with **distinct `card1` and `uid`** so each
> key's snapshot holds that row's own point-in-time aggregate state. This models a
> *point-in-time-correct* feature retrieval (the same guarantee discussed in
> Phase 6): the test validates the assembly transform exactly; aggregates are a
> lookup, not recomputed at serving.

## Part D — Latency & the honest budget

Measured **sequentially** (one request at a time — the number that matters for a
checkout budget; a high-concurrency in-process figure would just measure GIL
contention, not deployment latency):

| Metric | First build | After the assembly fix |
|---|---|---|
| End-to-end p50 | **343 ms** | **66 ms** |
| End-to-end p99 | **449 ms** | **80 ms** |
| — of which **assemble** p50 | **210 ms** | **35 ms** |
| — of which **model** p50 | **22 ms** | **29 ms** |
| Single-worker throughput | ~2.8 rps | ~14.9 rps |

**Read honestly: the first build did not fit a real-time checkout budget.** A
synchronous fraud check in a checkout flow typically has a **~50–100 ms p99** budget
(it's one hop among many). At 449 ms p99 we are ~5–9× over.

But the breakdown says exactly where the cost is and that it's cheaply fixable:

- **The model + store lookup are fast (~22 ms).** The ML serving path itself is
  within budget.
- **The bottleneck is the pandas-per-row assembly (~210 ms).** Pandas has high
  fixed per-operation overhead on a 1-row, 433-column frame; it's built for batch,
  not single inference. **Fix (high-confidence):** replace the per-row pandas
  assembly with plain dict + preallocated-numpy operations — the encoders are dict
  lookups, the sentinels are conditionals, and the manifest is a fixed index order.
  That removes essentially all 210 ms, targeting **<10 ms assemble → ~35 ms total**,
  comfortably inside budget. (Alternatives: micro-batch requests to amortise pandas
  overhead, or move the fraud check off the synchronous path with a conservative
  fallback.)
- **Throughput** is CPU-bound under the GIL, so a single process serves at the
  sequential latency; scale out with multiple uvicorn workers / replicas (the app is
  stateless; the feature store is the shared tier).

**Follow-up (shipped):** the assembly now types every raw field in one vectorized
pass, encodes categoricals with direct dict lookups keyed exactly like
`apply_frequency` / `apply_label`, and builds the frame once — and the uid is
computed in the same pass instead of a second one. p99 fell from 449 ms to 80 ms,
inside the budget. The Part C skew test still passes column-for-column, so the
speed-up changed no feature value. (It landed above the <10 ms assemble target
because the remaining frame work is still pandas; a pure-numpy vector would be
the next step if the budget tightens.)
Plot + raw numbers for the first two builds: `reports/figures/phase7_latency.png`.

**Second follow-up (shipped, later):** a numpy assembler (`FastAssembler`) and the
native XGBoost booster loaded from JSON with one thread. The current
`reports/figures/phase7_latency.json` holds this run: p50 **2.28 ms**, p99 **3.35 ms**,
assemble p50 0.48 ms, model p50 0.35 ms, ~426 rps on one worker. Its `reference_*`
fields (assemble 33.77 ms, pipeline 28.24 ms) re-measure the previous path in the same
run. The README quotes about 64 ms for the second build: that is the end-to-end p50 of
the benchmark run just before this rewrite (p99 144 ms); the 66 ms in the table above
is the earlier Phase 7 run of the same build. All figures are in-process (the FastAPI
handler called sequentially with the 10 cached fixture rows) on a laptop whose
hardware was not recorded.

*Why 433 and 438:* the raw request has 433 fields (`models/serving_raw_schema.json`);
the model's 438 inputs (`feature_manifest.json`) are assembled from them.

## Part E — Docker + CI

- **`Dockerfile`** — single lean serving image (`requirements-serving.txt`; no
  shap/wandb/matplotlib), runs standalone from the committed snapshot store.
- **`.github/workflows/ci.yml`** — installs pinned deps, lints with ruff's full
  configured rule set (`ruff.toml`), runs the **full pytest suite**, audits both
  requirement files with pip-audit, and builds and smoke-tests the serving image.
  56 tests run against committed fixtures / small artifacts; 3 tests need the full
  Kaggle dataset and self-skip in CI, so CI never requires Kaggle credentials.
- **`LICENSE`** — MIT.

## Leakage / read-only summary

The test split's `isFraud` label is never referenced in serving; the drift monitor
reads test *features* only; and a guardrail asserts serving/monitoring never modify
the frozen model, threshold, or manifest. The skew test closes the loop from offline
training to online serving.
