"""The validation interval script's arithmetic, on made-up data (no dataset needed)."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from scripts.validation_uncertainty import average_precision, card_bootstrap


def _data(cards=300, per_card=10, seed=0):
    rng = np.random.default_rng(seed)
    card = np.repeat(np.arange(cards), per_card)
    y = np.repeat(rng.random(cards) < 0.1, per_card).astype(int)      # a bad card is all fraud
    p = np.round(np.clip(0.3 * y + rng.random(len(y)) * 0.7, 0, 1), 2)  # rounded, so scores tie
    return y, p, card


def test_average_precision_matches_sklearn_with_ties_and_weights():
    y, p, _ = _data()
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    assert average_precision(y, p) == pytest.approx(average_precision_score(y, p))
    assert average_precision(y, p, w) == pytest.approx(average_precision_score(y, p, sample_weight=w))


def test_interval_holds_the_score_and_is_wider_for_cards_than_for_rows():
    y, p, card = _data()
    low, high = card_bootstrap(y, p, card, resamples=300)
    assert low < average_precision(y, p) < high
    row_low, row_high = card_bootstrap(y, p, np.arange(len(y)), resamples=300)
    assert high - low > 1.5 * (row_high - row_low)
