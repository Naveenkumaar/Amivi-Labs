"""Known-answer tests: each metric must return the value worked out by hand, so a wrong formula cannot pass."""
import numpy as np
from pytest import approx
from model_metrics import *

def test_auc_perfect_random_reversed():
    assert auc([0, 0, 1, 1], [.1, .2, .8, .9]) == 1 and auc([0, 1], [.5, .5]) == .5 and auc([0, 0, 1, 1], [.9, .8, .2, .1]) == 0

def test_brier_and_calibration():
    assert brier([1, 0], [1, 0]) == 0 and brier([1, 0], [.5, .5]) == .25
    assert calibration_gap([1, 1, 0, 0], [1, 1, 0, 0]) == 0
    assert calibration_gap([1, 0, 1, 0], [.9] * 4) == approx(.4)            # says 90%, happens 50%

def test_forecast_error_bias_and_value_added():
    assert wape([100, 100], [90, 110]) == approx(.1) and bias([100, 100], [90, 120]) == approx(.05)
    assert forecast_value_added([100, 100], [90, 110], [80, 120]) == approx(.5)   # half the naive error
    assert forecast_value_added([100, 100], [80, 120], [90, 110]) < 0              # worse than naive

def test_interval_coverage():
    assert interval_coverage([1, 2, 3, 4, 5], [0] * 5, [1, 2, 3, 4, 4]) == approx(.8)

def test_review_list_metrics():
    y, s = [1, 0, 1, 0], [.9, .8, .7, .1]
    assert precision_at_k(y, s, 2) == .5 and recall_at_k(y, s, 2) == .5 and recall_at_k(y, s, 3) == 1

def test_psi_detects_drift_and_ignores_noise():
    rng = np.random.default_rng(0); base = rng.normal(0, 1, 5000)
    assert psi(base, rng.normal(0, 1, 5000)) < .1 and psi(base, rng.normal(1.5, 1, 5000)) > .25
