# Can the score be read as a probability?

Written by `scripts/check_calibration.py`, on validation. The test split is not read.

| Score | Payments | Average score | Really fraud |
|---|---|---|---|
| 0.00 to 0.01 | 55,787 | 0.4% | 0.4% (+/- 0.1%) |
| 0.01 to 0.05 | 25,218 | 2.1% | 2.5% (+/- 0.2%) |
| 0.05 to 0.10 | 3,455 | 7.0% | 8.9% (+/- 0.9%) |
| 0.10 to 0.20 | 1,748 | 14.0% | 19.2% (+/- 1.8%) |
| 0.20 to 0.40 | 842 | 28.1% | 38.2% (+/- 3.3%) |
| 0.40 to 0.60 | 371 | 49.6% | 55.3% (+/- 5.1%) |
| 0.60 to 0.80 | 255 | 69.9% | 76.5% (+/- 5.2%) |
| 0.80 to 1.00 | 905 | 95.1% | 91.2% (+/- 1.8%) |

## Would a calibration step help?

| Later half of validation | Log loss | Calibration error |
|---|---|---|
| Score as it is | 0.0893 | 0.0060 |
| After Platt scaling | 0.0891 | 0.0035 |

Fitted on the earlier half, measured on the later half. Lower is better. Calibration error is the average gap between score and outcome over the bands above.

Validation also chose the model and the threshold, and fraud drifts, so later months will fit less well than this. The intervals treat payments as independent, which makes them a little too narrow: frauds on one card come together.
