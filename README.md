<p align="center">
  <img src="reports/banner.svg" alt="FraudGuard: fraud detection on the IEEE-CIS dataset" width="100%">
</p>

# FraudGuard

[![CI](https://github.com/aakashshahani/fraudguard/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/fraudguard/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**[See the trade-off live: fraudguard-ml.vercel.app](https://fraudguard-ml.vercel.app)**. Move the model's decision threshold and the cost of a missed fraud, and see how many frauds are stopped, how many get through and how many good customers are blocked, from the frozen model's real validation scores.

An end-to-end machine learning system that detects fraudulent card transactions on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset (590,540 transactions, 3.5% fraud). It runs the full lifecycle across seven phases: data preparation, feature engineering, adversarial validation, model selection, threshold tuning, explainability and drift monitoring, and a serving API with CI.

This uses the real IEEE-CIS competition data, not the toy `creditcard.csv`. It requires feature engineering across a transaction/identity join and careful handling of a strong temporal signal, which is where most of the interesting work is.

## In plain English

When you pay by card, the bank has a few milliseconds to decide whether the payment is really you. FraudGuard is the model behind that decision, trained on 590,540 real card payments that a payments company released for a competition. It gives each payment a fraud score, and a cut-off turns that into "allow" or "block". Most of the work is about not fooling yourself: a fraud model can look brilliant in testing by accidentally learning from the future, then fail the day it goes live. Every step here is built and tested so that can't happen, and the final score was measured once, on a month the model had never seen.

Two ideas run through the whole project. The first is leakage discipline: a fraud model that peeks at the future looks great offline and fails in production, so every phase is built to prevent that and is backed by a test that fails loudly if the discipline is ever broken. The second: the evaluation protocol was committed before any model was trained, the test set was scored once (per the git history; the script now refuses to score it again), and results are written up as they are, including a hypothesis that turned out wrong.

## Results

| Metric | Value |
|--------|-------|
| Test PR-AUC (sealed hold-out, scored once) | **0.527** |
| Guessing at the fraud rate (a random classifier's PR-AUC on test) | 0.035 |
| Logistic regression baseline (validation) | 0.362 |
| Random forest, strongest non-winning family (validation) | 0.541 |
| Validation PR-AUC (used for model selection) | 0.594 (95% interval 0.542 to 0.641) |
| Validation PR-AUC on clients never seen before / returning clients | 0.609 / 0.587 |
| Operating point at the chosen threshold | precision 0.39, recall 0.66 |
| Features kept after adversarial validation | 438 |
| Automated tests run in CI without the dataset (3 more need the data) | 79 |
| Serving latency, in-process handler, one request at a time | p50 2.3 ms, p99 3.4 ms |

PR-AUC (area under the precision-recall curve) is the right primary metric here because at a 3.5% fraud rate, ROC-AUC is inflated by the large legitimate class. The test score is about 15 times what a model ranking payments at random would score (0.035), even after the drop from drift discussed below. The validation score is a little optimistic, because the same split was used to drop features, choose the model and set the threshold. The validation interval comes from resampling whole cards, because frauds on one card come together (`scripts/validation_uncertainty.py`, [details](docs/validation_uncertainty.md)); it is wide, so treat the second decimal with care. The ± figures in the Phase 4 results are something else: the spread over three training seeds. The test score has no interval, because computing one means scoring the sealed test set again. On validation the model does as well on clients with no earlier transaction as on returning ones, so it is not living off card history. (An earlier version of this table compared against an uncited "published paper baseline" of 0.469; I couldn't trace the number to a source, and a paper using a different split wouldn't be a fair comparison anyway, so it's gone.)

<p align="center">
  <img src="assets/class_imbalance.png" alt="Class imbalance: 3.5% of transactions are fraud" width="68%">
</p>

## Try it (no dataset needed)

The [site](https://fraudguard-ml.vercel.app) shows the model's threshold trade-off, the time split, what the model relies on and the drift check, all as aggregates exported by `scripts/export_site_data.py` (the competition data can't be redistributed, so no transactions are published). To run the model itself:

The full pipeline needs the Kaggle dataset, but the serving API ships with the frozen model and a small feature-store snapshot, so it runs standalone in one command:

```bash
docker build -t fraudguard . && docker run -p 8000:8000 fraudguard

curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"card1": 10000, "TransactionAmt": 100.0, "TransactionDT": 15000000, "D1": 14, "addr1": 315, "ProductCD": "W"}'
# { "fraud_probability": ..., "decision": 0, "threshold": 0.0783, "uid_known": false }
```

## Architecture

```mermaid
flowchart TB
    subgraph offline["OFFLINE (train and validation only, until the final step)"]
        direction LR
        RAW["Raw CSVs<br/>transaction + identity"] --> SPLIT["P1<br/>temporal split"]
        SPLIT --> FEAT["P2 / P2.5<br/>features + causal aggregates"]
        FEAT --> ADV["P3<br/>adversarial validation"]
        ADV --> MODEL["P4<br/>model bake-off"]
        MODEL --> THRESH["P5<br/>cost threshold, test scored once"]
        THRESH --> MON["P6<br/>SHAP + drift monitor"]
    end
    FEAT -. encoders .-> API
    ADV -. feature manifest .-> API
    MODEL -. frozen model .-> API
    THRESH -. threshold .-> API
    subgraph online["ONLINE (P7 serving)"]
        API["FastAPI /predict<br/>feature store + skew guardrail"] --> RESP["probability<br/>+ decision"]
    end
```

## Tech stack

Python, pandas, XGBoost, scikit-learn, imbalanced-learn, SHAP, Weights and Biases, FastAPI, Docker, GitHub Actions, pyarrow, matplotlib.

## Project structure

```
fraudguard/
  data/{raw,processed}/          gitignored, except the small feature_manifest.json
  models/                        frozen artifacts (model, threshold, encoders), committed
  docs/                          per-phase results and the pre-registered protocol
  reports/figures/               plots (gitignored, regenerated)
  src/
    data_prep.py                 P1   merge, downcast, temporal split
    eda.py                       P1   class imbalance, missingness, time range
    feature_engineering.py       P2   encoders, missingness, sentinels
    uid_features.py              P2.5 client-identity reconstruction, causal aggregates
    adversarial_validation.py    P3   drift-based feature selection, feature manifest
    modeling.py                  P4   model bake-off with W&B tracking
    evaluation.py                P5   cost-based threshold, one-time test evaluation
    monitoring.py                P6   SHAP, drift monitoring (PSI, adversarial AUC)
    artifacts.py                      paths to every committed artifact (no ML imports)
    serving/                     P7   feature_store, assemble (reference + fast path), FastAPI api
  scripts/                       build_serving_artifacts, benchmark_latency,
                                 check_fast_assembler, export_site_data
  site/                          the static site (aggregates only)
  tests/                         guardrail tests for every phase, run in CI on fixtures
  Dockerfile, .github/workflows/ci.yml, LICENSE (MIT)
  requirements.txt, requirements-serving.txt
```

## Pipeline, phase by phase

### P1. Temporal split

Fraud is a time-ordered problem, so training on later data to predict earlier data leaks information that will not exist at inference time. The split is strictly chronological (70/15/15) and cuts on `TransactionDT` quantiles rather than row position, so a single timestamp cannot land on both sides of a boundary. A test asserts `max(train) < min(val) < min(test)` and there is a companion test proving that a shuffled split would fail that assertion, so the guardrail can actually catch a regression.

One detail affects the whole project: `TransactionDT` is a time delta in seconds from a reference datetime that the competition deliberately does not disclose. The split is therefore reported in relative days, which is exact. Any calendar date shown in a figure is labeled as an assumed convention, not a real date.

### P2. Feature engineering

Categorical columns are frequency or label encoded, and the encoders are fit on the training split only, then applied to validation and test. A category that never appears in training maps to a designated unknown value (0 for frequency, -1 for label). Fitting an encoder on the full dataset would leak the held-out distribution into training, which is a subtle but real form of leakage that a test guards against.

Missingness is treated as signal rather than noise: an `has_identity` flag and a per-row count of null V-columns. V-column nulls are then filled with a `-999` sentinel so that tree models can split on "was missing" as its own value.

### P2.5. Client-identity reconstruction

The competition anonymizes the client, but `card1 + addr1 + D1_normalized` (card, billing region, and a time-stabilized tenure signal) reconstructs a persistent pseudo-identity. This is a documented technique from the top public solutions to this competition, not a guess, and per-client history is the strongest signal in the dataset.

The history features (prior transaction count, and the expanding mean and standard deviation of amount) are computed causally. Each row sees only rows for that client with a strictly earlier timestamp, never the current row or a later one. This is point-in-time correctness, the same guarantee production feature stores like Feast and Tecton provide with as-of joins, implemented here from first principles. When a client has fewer than two prior transactions the standard deviation is undefined, so it is set to the sentinel value and the prior-count feature records the history depth, which lets the model separate "genuinely low variance" from "not enough history to know."

There is a deliberate distinction between these two rules that looks contradictory but is not. Encoders are fit on train only, because an encoder learns a parameter from data and must not see held-out data while learning. Expanding aggregates are computed over the full time-ordered dataset, because each one is a causal lookup that reads only earlier rows, which is exactly the past-to-future direction that happens at inference time and leaks nothing. Fit parameters on train, window causally over everything.

### P3. Adversarial validation

A classifier is trained to tell training rows from validation rows. A feature that individually separates them past an AUC of 0.70 (a convention from top solutions to this competition) is drifting hard enough that a model could latch onto a training-only artifact, so it is dropped. The survivors are frozen into `feature_manifest.json`, which every later phase loads verbatim with no ad hoc selection.

Two points about the results. First, `TransactionDay` is a coarse copy of the time index and is excluded as a candidate up front, for the same reason `TransactionDT` is, rather than being "discovered" as drift. Second, only two features flag as high drift, but dropping them barely moves the combined adversarial AUC (from 1.0000 to 0.9995). That means the separability comes from many features acting together, not one or two bad actors, which is the known blind spot of a per-feature method. The correct reading is that adversarial validation removes the individually worst offenders, and the remaining separability is an expected property of using history features on a temporal split. "Only two flagged" is not a clean bill of health, and the writeup says so.

### P4. Model selection

The evaluation protocol was written and committed before any model was trained (`docs/phase4_evaluation_protocol.md`). It fixes the primary metric (validation PR-AUC), the comparison design (Logistic Regression, then Random Forest, then XGBoost, each averaged over three seeds), the imbalance-handling bake-off that runs only on the winning family, and the exact tie-break rules.

XGBoost won the family stage. In the bake-off, no imbalance handling beat the plain baseline on PR-AUC, because PR-AUC measures ranking quality across all thresholds while class weights and SMOTE mainly shift the operating point. Their benefit shows up at a chosen threshold, which is Phase 5's job. A pre-registered prediction, that class weights would match or beat SMOTE, came out refuted as run (SMOTE out-ranked the class-weight arm, though no handling beat both). That comparison has a flaw I found later: the SMOTE arms ran on median-imputed data, because SMOTE needs complete rows, while the no-handling and class-weight arms kept their missing values. So imputation changed along with the technique. The ranking is still a fair comparison of the four pipelines as run, and no handling is the one deployed, but it doesn't isolate the effect of SMOTE. Reporting a refuted prediction as-is is the point of pre-registering it.

### P5. Threshold and final evaluation

The deployment threshold minimizes a pre-registered 10:1 false-negative to false-positive cost on validation, landing at about 0.078 with precision 0.39 and recall 0.66. A sensitivity analysis sweeps the cost ratio from 5:1 to 50:1 and shows the threshold falling and recall rising as missed fraud gets more expensive, which is the expected direction and does not change the decision.

The test set was then unsealed once. At the time that was a rule I kept, not something the code enforced, so the evidence is the git history (Phase 5 landed in d749888 and its results in 38612fb). `python -m src.evaluation` now refuses to score the test set again unless it is passed `--i-know-this-rescores-test`. The serving tests score only synthetic fixture transactions, never test-month rows. Test PR-AUC came in at 0.527 against a validation PR-AUC of 0.594 for the same model, a decline of about 0.067. That drop is in the expected direction and is consistent with the strong temporal separability measured in Phase 3: the test period sits further in the future, so the features drift further and ranking degrades a little. A decline rather than an optimistic gain is what an honest, non-leaking evaluation should show. This result is final.

<p align="center">
  <img src="assets/threshold_cost.png" alt="Cost versus decision threshold, with the cost-minimizing point marked" width="80%">
</p>

### P6. Explainability and drift monitoring

SHAP on the validation set shows the model draws about 95% of its importance from transaction content and under 5% from history features, which answers a question left open earlier: the model is not leaning on a "how much history exists" shortcut. A validation-vs-test drift monitor reports Population Stability Index and adversarial AUC using test feature values only, never the labels. A per-feature cross-check of drift against importance confirms that the two features which drift the most were already dropped in Phase 3, and that no feature the model actually relies on is drifting, so the important-and-drifting quadrant is empty. The monitor would flag the coming decline only coarsely, as an input-distribution shift, not as a sharp per-feature prediction, and the writeup says exactly that.

<p align="center">
  <img src="assets/shap_summary.png" alt="SHAP summary: the model relies mostly on transaction-content features" width="82%">
</p>

### P7. Serving

The FastAPI `/predict` service rebuilds the feature vector at request time using the persisted Phase 2 encoders, the same missingness and sentinel logic, and an in-memory feature store keyed by card and client. Unknown cards or clients fall back to the same insufficient-history sentinel rather than crashing or silently returning zero. History is a snapshot: the store holds each card's and client's state as of the end of the data, and `/predict` reads that state whatever `TransactionDT` the request carries; `/health` says which store is loaded. Requests with unknown fields, text in numeric fields, or NaN/Infinity get a 422. `fraud_probability` is the model's score: it ranks payments well, but don't read it as an exact chance of fraud. On validation it is right below 5% and too low in the middle: payments scored 0.2 to 0.4 were fraud 38% of the time, and their average score was 0.28 ([check](docs/calibration.md)).

The load-bearing test feeds ten synthetic transactions through the live pipeline and asserts that the assembled feature vector matches, column for column across all 438 features, the vector the offline batch code (the same Phase 2 and 2.5 functions that built `features.parquet`) computes for them. The fixtures are generated by `scripts/build_serving_artifacts.py`: each field is drawn independently from values seen in training, the amounts are jittered, and each one gets a short made-up history, so no fixture is a real customer's payment. The repo holds no Kaggle transactions, only aggregates (encoder counts and the site's summaries) and these synthetic rows. Earlier commits (up to ea419cd) had 10 real IEEE-CIS transactions in `tests/fixtures/serving_fixture.json`; I replaced them and did not rewrite the history. This is the direct catch for training-serving skew, where the online and offline feature computations quietly diverge. It runs in CI on committed fixtures with no dataset required.

There are two assemblers. `FeatureAssembler` mirrors Phase 2's pandas code line for line, so it is the one the skew test checks against the offline features. `FastAssembler` builds the same vector straight into a numpy row and is what the API uses; a test requires the two to agree bit for bit on the fixtures and on awkward variants of them, and `scripts/check_fast_assembler.py` found zero mismatches on the feature vectors of 5,000 real transactions plus two edge-case variants of each (15,000 vectors). The model is served from XGBoost's own JSON format with one thread, which scores exactly like the pickled Phase 4 pipeline (tested) but needs no pickle and no scikit-learn, so the serving image ships without the training stack.

## Running it

The dataset is not redistributable, so you download it from Kaggle (see "Getting the data"). Once it is in place:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_prep             # P1   merge and temporal split
python -m src.eda                   # P1   EDA figures
python -m src.feature_engineering   # P2   features
python -m src.uid_features          # P2.5 client-identity aggregates
python -m src.adversarial_validation# P3   feature manifest
python -m src.modeling              # P4   model bake-off (W&B offline)
python -m src.evaluation            # P5   threshold and final test evaluation
python -m src.monitoring            # P6   SHAP and drift
pytest -q                           # all guardrail tests
python scripts/check_fast_assembler.py   # fast vs reference assembler, 5,000 real rows x 3 variants
python scripts/benchmark_latency.py      # serving latency
python scripts/validation_uncertainty.py # validation interval, new vs returning clients
python scripts/check_calibration.py # can the score be read as a probability?
python scripts/export_site_data.py       # aggregates for the site
```

### Serving API

```bash
# Standalone, using the committed feature-store snapshot
FRAUDGUARD_STORE=snapshot uvicorn src.serving.api:app --port 8000

# Or with Docker (lean image, no dataset required)
docker build -t fraudguard . && docker run -p 8000:8000 fraudguard

# Score a transaction
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"card1": 10000, "TransactionAmt": 100.0, "TransactionDT": 15000000, "D1": 14, "addr1": 315, "ProductCD": "W"}'
# { "fraud_probability": ..., "decision": 0, "threshold": 0.0783, "uid_known": false }
```

### Getting the data

1. Create a free Kaggle account and accept the rules at [kaggle.com/c/ieee-fraud-detection](https://www.kaggle.com/c/ieee-fraud-detection) under the Rules tab. Downloads return a 403 until you accept.
2. Create an API token at [kaggle.com/settings](https://www.kaggle.com/settings) and place `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
3. Download and unzip:
   ```bash
   pip install kaggle
   kaggle competitions download -c ieee-fraud-detection -p data/raw
   cd data/raw && unzip ieee-fraud-detection.zip
   ```

You need `train_transaction.csv` and `train_identity.csv`. Credentials and data are gitignored.

## Serving latency

Measured in-process, one request at a time through the API handler (the 10 fixture rows, cached, on a laptop whose hardware I didn't record), which is the number that matters for a checkout budget, though it leaves out the network: **p50 2.3 ms, p99 3.4 ms**, about 430 requests a second on one worker (`scripts/benchmark_latency.py`). Building the feature row takes about 0.5 ms and scoring it about 0.35 ms.

It took two rounds. The first version measured p50 343 ms, almost all of it pandas assembling a one-row frame of the 433 raw fields that the 438 model inputs are built from; vectorizing the typing and encoding brought it to about 64 ms (66 ms in the Phase 7 run in `docs/phase7_results.md`, 64 ms in the benchmark run just before the next fix). The benchmark's breakdown then showed the rest split evenly: 34 ms of pandas overhead and 28 ms in the model. The model's 28 ms was the pickled pipeline's `XGBClassifier` running `predict_proba` on one row with `n_jobs=-1`, spinning up a thread pool for a single prediction. The fix was the fast assembler and the native booster with one thread, tested to give identical feature vectors and identical scores. Overall that is 343 ms to 2.3 ms from the first version, and 64 ms to 2.3 ms from the second. A high-concurrency in-process benchmark would only measure Python GIL contention, so throughput is scaled instead with more uvicorn workers and replicas.

## Scaling and next steps

The in-memory feature store loads the whole dataset at startup and holds the latest state per key. In production this becomes an online store (Redis) for fast lookups, an offline store for point-in-time-correct training joins, and a streaming path that updates aggregates as events arrive. The FastAPI app is stateless and scales horizontally behind a load balancer, with the feature store as the shared stateful tier.

On retraining cadence, this is not hypothetical. The measured 0.067 PR-AUC decline into a roughly one-month future test window, together with a validation-vs-test adversarial AUC near 1.0, argues for frequent retraining (weekly to monthly) plus trigger-based retraining when the drift monitor crosses an alert threshold, with a shadow-evaluation gate before any new model is promoted.

Planned next: a real-time feature store, a dead-letter path for malformed requests, and an automated retraining trigger wired to the Phase 6 drift monitor.

## Testing and CI

79 tests run in CI without the dataset, and 3 more need the data: the temporal split can't leak (and a shuffled split is proven to fail the check), encoders are fit on training only, history features never see the current or a later row, the adversarial-validation manifest is frozen, Phase 4 never reads test rows, the drift monitor never touches labels, the serving vector matches the offline features, payments recorded while the service runs give the same history the offline code would, in any order of arrival, the fast assembler matches the reference, the served booster matches the pickled pipeline, serving imports none of the training modules, the cost sweep handles tied scores, the drift metrics behave on known cases, the identity join keeps every transaction, the Stage-1 tie-break follows the protocol, the evaluation script refuses to score the test set twice, and the API rejects malformed requests (missing or unknown fields, text in numbers, NaN/Infinity) with a 422. CI also runs ruff, audits both requirement files with pip-audit, and builds the serving image, scores a payment through it and checks scikit-learn isn't installed. Everything is pinned to the versions that produced the committed results.

## Things that went wrong

- **The API was slow for a silly reason.** After the first round of fixes it still took 64 ms a request, and half of that was the model: the pipeline asked XGBoost for all CPU threads to score one row. Loading the booster natively with one thread took the model to 0.35 ms.
- **The serving image carried the whole training stack.** The model was saved as a pickled imbalanced-learn pipeline (holding a single XGBoost step), so serving needed scikit-learn and imbalanced-learn just to unpickle it, and unpickling a file is a code-execution risk if the file is ever tampered with. Serving now loads XGBoost's JSON format.
- **A comparison I couldn't source.** The results table compared against a "published paper XGBoost baseline" of 0.469 with no citation in the repo. Replaced by baselines this project measured itself.
- **Lint passed locally and failed in CI.** A local `wandb/` run directory made ruff treat `wandb` as first-party and sort imports differently. The config now says what it is.
- **CI checked very little.** It linted syntax errors only and installed unpinned packages, so the tested environment could drift from the one that produced the results. Fixed, with an audit and an image smoke test added.

## Beyond credit-card fraud

The hard part of this project is not credit cards, it is the rare-class, adversarial, drifting shape of the problem, and that shape shows up wherever abuse and integrity teams work. Ad click fraud, account takeover, and fake-engagement detection all involve extreme class imbalance against an adversary who adapts, where labels arrive late and a random split silently leaks the future. The same machinery transfers: temporal splits, point-in-time feature aggregation, adversarial validation to drop drifting signal, cost-based thresholds, drift monitoring, and a serving path proven free of skew.

## License

[MIT](LICENSE)
