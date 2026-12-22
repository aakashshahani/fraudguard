"""The calibration check, on made-up scores whose true probabilities are known."""
import numpy as np

from scripts.check_calibration import bands, calibration_error, fit_platt, logit, platt


def _world(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.beta(0.3, 4, n)
    return truth, (rng.random(n) < truth).astype(float)


def test_true_probabilities_pass_and_overconfident_ones_do_not():
    truth, y = _world()
    assert calibration_error(y, truth) < 0.003
    assert calibration_error(y, platt(truth, 2.0, 0.0)) > 0.02


def test_platt_recovers_the_distortion_and_keeps_the_order():
    truth, y = _world()
    score = platt(truth, 2.0, 1.0)          # logit(truth) = 0.5 * logit(score) - 0.5
    a, b = fit_platt(score, y)
    assert abs(a - 0.5) < 0.02 and abs(b + 0.5) < 0.05
    ranked = np.sort(score)
    assert (np.diff(platt(ranked, a, b)) >= 0).all()


def test_every_payment_falls_in_one_band():
    p = np.array([0.0, 0.01, 0.5, 0.999, 1.0])
    assert sum(b[2] for b in bands(np.zeros(5), p)) == 5
    assert np.isfinite(logit(p)).all()
