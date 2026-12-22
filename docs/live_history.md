# Live history

Written by `scripts/check_live_history.py`. The test split is not read.

## Is it the same history the model was trained on?

501,959 training and validation payments, replayed one at a time in time order through the serving code, starting from an empty store. Each lookup is compared with the value the offline pipeline stored for that payment, as the 32-bit numbers the model reads.

| Feature | Payments | Identical | Largest difference |
|---|---|---|---|
| `uid_prior_count` | 501,959 | 100.000% | 0 |
| `uid_amt_expanding_mean` | 501,959 | 100.000% | 0 |
| `uid_amt_expanding_std` | 501,959 | 99.999% | 1.1e-05 |
| `card1_prior_count` | 501,959 | 100.000% | 0 |

Lookups off by more than rounding: 0. Largest change this makes to a validation score: 0.

## Does keeping it live matter?

The same frozen model on the validation month, with history that keeps up and with history that stopped when training ended.

| History | PR-AUC |
|---|---|
| Live | 0.5937 |
| Stopped at the end of training | 0.5949 |

Difference -0.0012, 95% interval -0.0034 to +0.0011 (1,000 resamples of whole cards). Validation also chose the model, so read the difference, not the level.
