"""Protocol-level tests use only synthetic or temporary miniature inputs."""

import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from breath_gate.calibration.conformal import calibrate
from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, describe, prepare
from breath_gate.data.records import Raw, Record, database, inventory
from breath_gate.evaluation.events import fit_events
from breath_gate.evaluation.final import final_evaluation, freeze
from breath_gate.evaluation.intervals import evaluate_intervals, pressure_test
from breath_gate.evaluation.metrics import evaluate_points
from breath_gate.evaluation.report import report
from breath_gate.gating.simulate import simulate
from breath_gate.gating.timing import benchmark
from breath_gate.models.pipeline import train


def test_read_only_and_catalogue_discrepancy(tmp_path: Path) -> None:
    db = tmp_path / "mini.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE patient(id INTEGER PRIMARY KEY);
    CREATE TABLE researchnumber(id INTEGER PRIMARY KEY,patient_id INTEGER);
    CREATE TABLE signal(id INTEGER PRIMARY KEY, research_number_id INTEGER,
                       modality TEXT,is_corrupted INTEGER);
    CREATE TABLE deeplearningdataset(signal_id INTEGER,project TEXT,[set] TEXT);
    INSERT INTO patient VALUES(1);
    INSERT INTO researchnumber VALUES(1,1);
    INSERT INTO signal VALUES(1,1,'4DCT',0);
    INSERT INTO signal VALUES(2,1,'4DCT',1);
    INSERT INTO signal VALUES(3,1,'4DCT',0);
    INSERT INTO deeplearningdataset VALUES(1,'short-term-prediction','train');
    INSERT INTO deeplearningdataset VALUES(2,'short-term-prediction','train');
    """)
    con.close()
    cfg = read_config()
    run = Run(cfg, tmp_path, db, False)
    with pytest.raises(ValueError, match="length"):
        with database(run):
            pytest.fail("unverified database opened")
    with patch("breath_gate.data.records.validate"), database(run) as ro:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.execute("INSERT INTO patient VALUES(2)")
        with pytest.raises(ValueError, match="count discrepancy"):
            inventory(ro, cfg["database"])
        tiny = dict(cfg["database"], expected=[3, 1, 1, 1], official=[[1, 1]], approved=False)
        with pytest.raises(ValueError, match="Review required"):
            inventory(ro, tiny)
        result = inventory(ro, dict(tiny, approved=True))
        assert [r.exclusion for r in result] == [None, "corrupt", "unassigned"]


def test_wrong_sampling_rate() -> None:
    x = np.arange(100, dtype=float)
    raw = Raw(Record(1, 1, "CBCT", "train"), x / 25, x)
    assert describe(raw, read_config()["signal"])["rate_mismatch"]


def test_frozen_offline_roundtrip(tmp_path: Path) -> None:
    cfg = read_config(Path("configs/demo.toml"))
    cfg["models"]["names"] = ["ridge"]
    cfg["statistics"]["bootstrap"] = 25
    cfg["gate"]["repeats"] = 3
    run = Run(cfg, tmp_path, tmp_path / "unused.db", True)
    audit(run)
    prepare(run)
    train(run)
    fit_events(run)
    calibrate(run)
    evaluate_points(run)
    evaluate_intervals(run, "tune")
    pressure_test(run)
    benchmark(run)
    simulate(run)
    freeze(run)
    score_path = next((tmp_path / "scores").glob("*.npz"))
    saved = score_path.read_bytes()
    score_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after freeze"):
        final_evaluation(run)
    assert not (tmp_path / "test.started").exists()
    score_path.write_bytes(saved)
    final_evaluation(run)
    with pytest.raises(FileExistsError):
        final_evaluation(run)
    with pytest.raises(ValueError, match="already started"):
        freeze(run)
    report(run)
    result = (tmp_path / "report/REPORT.md").read_text()
    assert "真实患者实验未运行" in result
    assert (tmp_path / "report/tradeoff.png").stat().st_size > 10000
    html = (tmp_path / "report/demo.html").read_text()
    assert "仅供科研，不能用于治疗" in html and "__PAYLOAD__" not in html
    assert run.require("gate_test")["choices"] == run.require("gate_tune")["choices"]
    assert run.require("complete")["digest"] == run.require("frozen")["digest"]
