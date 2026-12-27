from pathlib import Path

import numpy as np
import pytest

from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, prepare
from breath_gate.data.preprocess import align
from breath_gate.data.records import Record, synthetic
from breath_gate.evaluation.metrics import bootstrap, evaluate_points, paired, point_metrics
from breath_gate.models.base import Baseline, Spec, ordered, patient_weights, specs
from breath_gate.models.pipeline import build, train


def test_baseline_and_order() -> None:
    x = np.arange(250, dtype=float)[None, :]
    np.testing.assert_allclose(Baseline("linear", read_config()).point(x), [[261, 272]])
    np.testing.assert_allclose(Baseline("last", read_config()).point(x), [[249, 249]])
    f = ordered(np.array([[[0.0, 1.0, 3.0, 2.0, 4.0, 5.0, 6.0]]]))
    assert f.crossed.all() and f.point.item() == 3
    assert np.all(np.diff(f.quantiles) >= 0)
    np.testing.assert_allclose(patient_weights(np.array([7, 7, 2])), [0.25, 0.25, 0.5])


def test_synthetic_forecast_causality_and_seed(tmp_path: Path) -> None:
    cfg = read_config()
    cfg["signal"]["history_s"] = [10]
    cfg["models"]["names"] = ["last", "linear", "ridge"]
    run = Run(cfg, tmp_path, tmp_path / "unavailable", True)
    audit(run)
    prepare(run)
    train(run)
    evaluate_points(run)
    assert len(run.require("points_tune")["summary"]) == 6
    raw = synthetic(Record(888, 88, "CBCT", "tune"), cfg)
    x = align(raw, cfg["signal"]).windows(np.array([678]), 250)
    raw.mm[raw.time > 678 / 25] = 10000
    y = align(raw, cfg["signal"]).windows(np.array([678]), 250)
    for spec in specs(run):
        model = build(run, spec)
        before, after = model.predict(x), model.predict(y)
        np.testing.assert_array_equal(before.point, after.point)
        np.testing.assert_array_equal(before.quantiles, after.quantiles)
    old = build(run, Spec("ridge", 10)).predict(x)
    new = build(run, Spec("ridge", 10), fit=True).predict(x)
    np.testing.assert_array_equal(old.quantiles, new.quantiles)


def test_paired_statistics() -> None:
    cfg = read_config()
    x = np.array([-3.0, 0.0, 4.0])
    assert point_metrics(x)["rmse"] == pytest.approx(5 / np.sqrt(3))
    assert bootstrap(x, cfg) == bootstrap(x, cfg)
    assert paired({1: 2, 2: 4, 3: 7}, {2: 3, 3: 6, 4: 90}, cfg) == dict(
        n=2, mean=1.0, lo=1.0, hi=1.0
    )
