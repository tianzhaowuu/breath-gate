import numpy as np
import pytest

from breath_gate.calibration.conformal import Scores, adaptive
from breath_gate.config import read_config
from breath_gate.evaluation.events import stress_cases
from breath_gate.evaluation.intervals import summarize, totals


def test_feedback_only_after_observation_arrives() -> None:
    scores = Scores.from_samples(np.arange(100, dtype=float), np.arange(100))
    t = np.arange(12, dtype=float)
    y = t * 0
    args = (t, t + 3.1, scores, 0.2, {"gamma": 0.1, "alpha_max": 0.5})
    _, hi = adaptive(t * 0, t * 0, y, *args)
    y[0] = 1000
    _, alt = adaptive(t * 0, t * 0, y, *args)
    np.testing.assert_array_equal(hi[:4], alt[:4])
    assert hi[4] < alt[4]
    y[-1] = 2000
    _, last = adaptive(t * 0, t * 0, y, *args)
    np.testing.assert_array_equal(last, alt)


def test_equal_patient_mass() -> None:
    values = np.repeat(np.arange(20, dtype=float), [500] + [1] * 19)
    scores = Scores.from_samples(values, values.astype(int))
    assert scores.cdf[499] == pytest.approx(0.05)
    assert scores.correction(0.05) == 19
    with pytest.raises(ValueError):
        scores.correction(0.01)


def test_hand_coverage_and_score() -> None:
    y = np.array([0.0, 1.0, 2.0, 4.0])
    values = totals(y, y * 0, y * 0 + 2, 0.8)
    np.testing.assert_allclose(values, [4, 3, 8, 28])
    summary = summarize({0: values, 1: np.array([1.0, 0.0, 1.0, 3.0])}, read_config())
    assert summary["coverage"]["mean"] == 0.375
    assert summary["pooled"] == 0.6
    assert summary["worst_decile"] == 0


def test_synthetic_stress_is_separate_and_local() -> None:
    cfg = read_config()
    cases = dict(stress_cases(cfg))
    assert len(cases) == 5
    control = cases["control"]
    for name, tr in cases.items():
        assert tr.record.split == "stress"
        before = tr.time < cfg["events"]["stress_at_s"]
        np.testing.assert_array_equal(control.x[before], tr.x[before])
        if name != "control":
            assert not np.array_equal(control.x, tr.x)
