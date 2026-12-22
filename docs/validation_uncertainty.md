# How sure is the validation score?

Written by `scripts/validation_uncertainty.py` from the frozen model's validation scores. The test split is not read.

| Group | Transactions | Frauds | Fraud rate | PR-AUC | 95% interval | Times better than chance |
|---|---|---|---|---|---|---|
| All validation | 88,581 | 3,042 | 3.4% | 0.594 | 0.542 to 0.641 | 17 |
| New client (no earlier transaction) | 26,894 | 845 | 3.1% | 0.609 | 0.569 to 0.648 | 19 |
| Returning client | 61,687 | 2,197 | 3.6% | 0.587 | 0.519 to 0.644 | 16 |

Intervals come from 1,000 resamples of whole cards (6,310 cards), because frauds on one card come together. They cover which cards happened to be in the month, not drift into later months. PR-AUC depends on the fraud rate, so compare groups by the last column as well.
