from pathlib import Path

import numpy as np
import pytest

from breath_gate.config import Run, read_config
from breath_gate.data.preprocess import align
from breath_gate.data.records import Record, synthetic
from breath_gate.gating.simulate import GateStats, Window, reference, select


def test_hand_gate() -> None:
    w = Window(0.0, 2.0)
    future = np.array([0.0, -1.0, 2.0, 5.0, 8.0])
    # Three open samples. Exactly one is outside, one contiguous switch.
    on = np.array([True, True, True, False, False])
    stats = GateStats()
    stats.add(on, w.outside_mm(future), np.arange(5))
    result = stats.metrics(25)
    assert result["efficiency"] == 0.6 and result["miss"] == pytest.approx(1 / 3)
    assert result["p95_mm"] == 1.0 and result["mean_mm"] == 1.0
    assert result["switches_min"] == 300
    stats = GateStats()
    stats.add(~np.ones(5, dtype=bool), w.outside_mm(future), np.arange(5))
    assert np.isnan(stats.metrics(25)["miss"])


def test_effective_time_and_switches() -> None:
    y = np.array([1.0, 1.0, 4.0, 1.0, 5.0, 0.0])
    w = Window(0.0, 2.0)
    current = w.inside(y[:-2])
    stats = GateStats()
    stats.add(current, w.outside_mm(y[2:]), np.array([2, 3, 7, 8]))
    assert stats.on == 3 and stats.misses == 1 and stats.switches == 1
    assert w.contains(np.array([0.0, 1.0]), np.array([2.0, 1.5]), 0.5).tolist() == [False, True]


def test_gate_reference_freezes_at_30_s(tmp_path: Path) -> None:
    cfg = read_config()
    run = Run(cfg, tmp_path, tmp_path / "unused", True)
    raw = synthetic(Record(1, 1, "CBCT", "train"), cfg)
    first = reference(run, align(raw, cfg["signal"]), 0.3)
    raw.mm[raw.time > 30] *= 100
    tr = align(raw, cfg["signal"])
    assert reference(run, tr, 0.3) == first
    with pytest.raises(ValueError, match="unverified"):
        reference(Run(cfg, tmp_path, run.db, False), tr, 0.3)


def test_tuning_does_not_optimize_on_risk() -> None:
    params = dict(efficiencies=[0.1], tolerance=0.01)
    rows = [
        dict(
            rule="limited",
            method="split",
            level=0.9,
            h=12,
            fraction=0.3,
            cap=k,
            efficiency={"mean": e},
            miss={"mean": risk},
        )
        for k, e, risk in [(0.5, 0.099, 0.2), (0.6, 0.11, 0.001)]
    ]
    assert select(rows, params)[0]["cap"] == 0.5
