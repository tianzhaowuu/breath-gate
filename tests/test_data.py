import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, prepare, traces
from breath_gate.data.download import download
from breath_gate.data.preprocess import align, filter_check
from breath_gate.data.records import Raw, Record, assign, synthetic, synthetic_records


@pytest.mark.parametrize("modality", ["4DCT", "CBCT", "LINAC"])
def test_causal_grid(modality: str) -> None:
    cfg = read_config()
    raw = synthetic(Record(1, 1, modality, "train"), cfg)
    a = align(raw, cfg["signal"])
    np.testing.assert_array_equal(a.time, np.arange(len(a.time)) / 25)
    stop = 27.12
    raw.mm[raw.time > stop] += 1000
    b = align(raw, cfg["signal"])
    mask = a.time <= stop
    np.testing.assert_array_equal(a.x[mask], b.x[mask])
    np.testing.assert_array_equal(a.target[a.available <= stop], b.target[a.available <= stop])
    np.testing.assert_array_equal(a.windows(np.array([678]), 250), b.windows(np.array([678]), 250))


def test_delay_and_targets() -> None:
    cfg = read_config()["signal"]
    t = np.arange(660) / 66
    tr = align(Raw(Record(0, 0, "CBCT", "cal"), t, 2 * t + 1), cfg)
    np.testing.assert_allclose(tr.target, 2 * tr.time + 1)
    assert tr.available[1] == 3 / 66
    assert (tr.available >= tr.time).all()
    check = filter_check(cfg)
    assert check["impulse_peak_ms"] == pytest.approx(15000 / 66)
    assert check["stopband_max_db"] < -40


def test_bad_samples_and_gaps() -> None:
    t = np.r_[np.arange(100), np.arange(120, 180)] / 25
    y = t.copy()
    y[10] = np.nan
    tr = align(Raw(Record(1, 1, "4DCT", "train"), t, y), read_config()["signal"])
    assert np.isnan(tr.x[10]) and np.isnan(tr.target[110])
    assert not set(tr.origins(15)) & set(range(120, 134))
    with pytest.raises(ValueError, match="non-monotone"):
        align(Raw(tr.record, t[::-1], y), read_config()["signal"])


def test_patient_split() -> None:
    cfg = read_config()
    records = synthetic_records(cfg)
    a = assign(records, 42)
    assert a == list(reversed(assign(records[::-1], 42)))
    for r in a:
        assert len({x.split for x in a if x.patient == r.patient}) == 1
    assert len({r.patient for r in a if r.split == "tune"}) == 20
    with pytest.raises(ValueError, match="shared"):
        assign(records + [Record(901, 0, "4DCT", "test")], 42)


def test_synthetic_audit(tmp_path: Path) -> None:
    run = Run(read_config(), tmp_path, tmp_path / "absent.db", True)
    audit(run)
    prepare(run)
    assert len(list(traces(run, "train"))) == 10
    assert not (tmp_path / "prepared_test.json").exists()
    assert not (tmp_path / "traces/62.npz").exists()
    with pytest.raises(FileNotFoundError):
        list(traces(run, "test"))
    run.cfg["seed"] += 1
    with pytest.raises(ValueError, match="changed"):
        run.require("audit")


class Partial(BytesIO):
    status = 206
    headers = {"Content-Range": "bytes 3-5/6"}


def test_resume(tmp_path: Path) -> None:
    path = tmp_path / "x.db"
    part = tmp_path / "x.db.part"
    part.write_bytes(b"abc")
    cfg = {
        "md5": hashlib.md5(b"abcdef", usedforsecurity=False).hexdigest(),
        "url": "https://example.invalid/x.db",
        "timeout_s": 1,
        "size": 6,
    }
    with patch("breath_gate.data.download.urlopen", return_value=Partial(b"def")) as mock:
        download(path, cfg)
        assert mock.call_args.args[0].get_header("Range") == "bytes=3-"
    assert path.read_bytes() == b"abcdef"
    assert not part.exists()
    with pytest.raises(ValueError, match="MD5"):
        download(path, dict(cfg, md5="bad"))
    assert path.read_bytes() == b"abcdef"
