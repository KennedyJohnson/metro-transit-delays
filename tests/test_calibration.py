"""Probability calibration and recency weights: Platt scaling undoes over/under-confidence on held-out scores,
and training rows decay with age."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "model")]
import train  # noqa: E402


def test_fit_calibrator_recovers_coefficients_and_improves_brier():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 50000)
    p_true = 1 / (1 + np.exp(-(0.5 * z + 0.3)))
    y = (rng.random(len(z)) < p_true).astype(int)
    cal = train.fit_calibrator(z, y)
    assert cal["slope"] == pytest.approx(0.5, abs=0.05)
    assert cal["intercept"] == pytest.approx(0.3, abs=0.05)
    raw = 1 / (1 + np.exp(-z))  # uncalibrated sigmoid of the same scores
    fixed = 1 / (1 + np.exp(-(cal["slope"] * z + cal["intercept"])))
    assert brier_score_loss(y, fixed) < brier_score_loss(y, raw)


def test_fit_calibrator_falls_back_without_both_classes():
    assert train.fit_calibrator(np.zeros(500), np.zeros(500, dtype=int)) == {"slope": 1.0, "intercept": 0.0}


def test_recency_weights_decay_by_half_life():
    ref = pd.Timestamp("2026-12-31")
    w = train.recency_weights(pd.Series(ref - pd.to_timedelta([0, 180, 360], unit="D")), ref)
    np.testing.assert_allclose(w, [1.0, 0.5, 0.25])
