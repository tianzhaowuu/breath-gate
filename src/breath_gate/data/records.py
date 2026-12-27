"""Patient manifest and original signals. No real data are written to source control."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from io import BytesIO

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from breath_gate.config import Config, Run
from breath_gate.data.download import PUBLISHED_MD5, validate

Array = NDArray[np.float64]
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Record:
    id: int
    patient: int
    modality: str
    split: str
    corrupt: bool = False

    @property
    def exclusion(self) -> str | None:
        if self.corrupt:
            return "corrupt"
        return None if self.split else "unassigned"


@dataclass
class Raw:
    record: Record
    time: Array
    mm: Array


def assign(records: list[Record], seed: int) -> list[Record]:
    seen: dict[int, str] = {}
    if len({r.id for r in records}) != len(records):
        raise ValueError("Duplicate signal assignment")
    for r in records:
        if r.exclusion:
            continue
        if r.split not in SPLITS or seen.setdefault(r.patient, r.split) != r.split:
            raise ValueError("Unknown group or patient shared between official splits")
    val = sorted(i for i, s in seen.items() if s == "val")
    if len(val) % 2:
        raise ValueError("Validation patients cannot be halved exactly")
    tune = set(np.random.default_rng(seed).permutation(val)[: len(val) // 2])
    return [
        replace(r, split="tune" if r.patient in tune else "cal") if r.split == "val" else r
        for r in records
        if r.exclusion is None
    ]


@contextmanager
def database(run: Run) -> Iterator[sqlite3.Connection]:
    cfg = run.cfg["database"]
    if cfg["md5"] != PUBLISHED_MD5:
        raise ValueError("Unknown RespDB release")
    validate(run.db, cfg)
    with closing(sqlite3.connect(run.db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.execute("PRAGMA query_only=ON")
        yield con


def inventory(con: sqlite3.Connection, cfg: Config) -> list[Record]:
    records = [
        Record(i, p, m, s or "", bool(c))
        for i, p, m, s, c in con.execute(
            """
            SELECT s.id,r.patient_id,s.modality,d.[set],s.is_corrupted FROM signal s
            JOIN researchnumber r ON r.id=s.research_number_id
            JOIN patient p ON p.id=r.patient_id
            LEFT JOIN deeplearningdataset d ON s.id=d.signal_id AND d.project=?
            ORDER BY s.id
        """,
            (cfg["project"],),
        )
    ]
    n_patients = con.execute("SELECT COUNT(*) FROM patient").fetchone()[0]
    n_signals = con.execute("SELECT COUNT(*) FROM signal").fetchone()[0]
    counts = [
        n_signals,
        n_patients,
        sum(r.corrupt for r in records),
        sum(not r.split for r in records),
    ]
    groups = [
        [len(g), len({r.patient for r in g})]
        for s in SPLITS
        if (g := [r for r in records if r.split == s and not r.corrupt])
    ]
    if counts != cfg["expected"] or groups != cfg["official"] or n_signals != len(records):
        raise ValueError(f"Stop: RespDB count discrepancy {counts}, groups {groups}")
    if not cfg["approved"]:
        raise ValueError("Stop: actual RespDB counts differ from the catalogue. Review required.")
    return records


def synthetic_records(cfg: Config) -> list[Record]:
    counts = cfg["synthetic"]["patients"]
    result = []
    for i, group in enumerate(np.repeat(SPLITS, counts)):
        for _ in range(1 + int(i % cfg["synthetic"]["repeat_every"] == 0)):
            j = len(result)
            result.append(Record(j, i, ("4DCT", "CBCT", "LINAC")[j % 3], str(group)))
    return result


def synthetic(r: Record, cfg: Config) -> Raw:
    rng = np.random.default_rng([cfg["seed"], r.id])
    params = cfg["synthetic"]
    rate = cfg["signal"]["hz" if r.modality == "4DCT" else "high_hz"]
    t = np.arange(rate * params["seconds"]) / rate
    phi = 2 * np.pi * t / rng.uniform(*params["period_s"]) + rng.uniform(0, 2 * np.pi)
    y = rng.uniform(*params["span_mm"]) * (0.5 + 0.5 * np.cos(phi)) ** params["exponent"]
    y += params["drift_mm"] * np.sin(t / params["drift_scale_s"]) + rng.normal(
        0, params["noise_mm"], len(t)
    )
    return Raw(r, t, y)


def load_raw(r: Record, run: Run, con: sqlite3.Connection | None) -> Raw:
    if run.synthetic:
        return synthetic(r, run.cfg)
    if con is None:
        raise ValueError("A verified, read-only database is required")
    blob = con.execute("SELECT df_signal FROM signal WHERE id=?", (r.id,)).fetchone()[0]
    frame = pd.read_pickle(BytesIO(blob))
    if not {"time", "amplitude", "beam_on"} <= set(frame.columns):
        raise ValueError("Unexpected columns in the signal payload")
    return Raw(r, frame.time.to_numpy(dtype=float), 10 * frame.amplitude.to_numpy(dtype=float))


def manifest(records: list[Record]) -> list[Config]:
    return [asdict(r) for r in records]
