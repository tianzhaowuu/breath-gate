"""Integrity checks and local diagnostics, kept apart from feature selection."""

import csv
from collections import Counter
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import numpy as np

from breath_gate.config import Config, Run, write_json
from breath_gate.data.preprocess import Trace, align, filter_check
from breath_gate.data.records import (
    Raw,
    Record,
    assign,
    database,
    inventory,
    load_raw,
    manifest,
    synthetic_records,
)


def describe(raw: Raw, cfg: Config) -> Config:
    t, y = raw.time, raw.mm
    if len(t) < 2 or raw.record.modality not in ("4DCT", "CBCT", "LINAC"):
        raise ValueError("Stop: unsupported modality or insufficient raw timestamps")
    dt = np.diff(t)
    lo, hi = np.nanpercentile(y, [25, 75])
    margin = cfg["outlier_iqr"] * (hi - lo)
    expected_hz = cfg["hz" if raw.record.modality == "4DCT" else "high_hz"]
    return {
        "id": raw.record.id,
        "patient": raw.record.patient,
        "modality": raw.record.modality,
        "duration_s": float(t[-1] - t[0]),
        "samples": len(t),
        "dt_min_ms": float(np.min(dt) * 1000),
        "dt_median_ms": float(np.median(dt) * 1000),
        "dt_max_ms": float(np.max(dt) * 1000),
        "rate_mismatch": bool(abs(np.median(dt) * expected_hz - 1) > cfg["rate_tolerance"]),
        "gaps": int((dt > cfg["max_gap_periods"] / expected_hz).sum()),
        "invalid_time": int((~np.isfinite(t)).sum() + (dt <= 0).sum()),
        "missing_mm": int((~np.isfinite(y)).sum()),
        "extremes": int(((y < lo - margin) | (y > hi + margin)).sum()),
    }


def table(path: Path, rows: list[Config]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(run: Run) -> None:
    run.root.mkdir(parents=True, exist_ok=True)
    with nullcontext() if run.synthetic else database(run) as con:
        if con is not None:
            schema = dict(con.execute("SELECT name,sql FROM sqlite_schema WHERE type='table'"))
            write_json(run.root / "schema.json", schema)
            records = inventory(con, run.cfg["database"])
        else:
            records = synthetic_records(run.cfg)
        included = assign(records, run.cfg["seed"])
        # Test data are not used to fit anything, including cleaning parameters.
        counts = Counter(r.patient for r in records)
        table(run.root / "patients.csv", [{"patient": i, "records": n} for i, n in counts.items()])
        diagnostics = [
            describe(load_raw(r, run, con), run.cfg["signal"])
            for r in included
            if r.split != "test"
        ]
        table(run.root / "records.csv", diagnostics)
    summary = {}
    for mode in sorted({r.modality for r in included}):
        rows = [d for d in diagnostics if d["modality"] == mode]
        summary[mode] = {
            "n": len(rows),
            "median_duration_s": float(np.median([d["duration_s"] for d in rows])),
            "median_dt_ms": float(np.median([d["dt_median_ms"] for d in rows])),
            **{
                name: sum(d[name] for d in rows)
                for name in ("gaps", "invalid_time", "missing_mm", "extremes")
            },
        }
    excluded = [
        {"id": r.id, "reason": r.exclusion, "assigned": r.split} for r in records if r.exclusion
    ]
    groups = {
        s: {
            "records": sum(r.split == s for r in included),
            "patients": len({r.patient for r in included if r.split == s}),
        }
        for s in ("train", "tune", "cal", "test")
    }
    if any(d["rate_mismatch"] for d in diagnostics):
        raise ValueError("Stop: sampling interval differs from nominal frequency. See records.csv")
    if any(d["invalid_time"] for d in diagnostics):
        raise ValueError("Stop: invalid timestamps. See records.csv")
    run.save(
        "audit",
        source="synthetic" if run.synthetic else "RespDB 1.0.1",
        units="s, mm (RespDB amplitude in cm multiplied by 10)",
        signals=len(records),
        patients=len(counts),
        groups=groups,
        diagnostic_scope="train, tune, cal only. Test traces audited during final evaluation.",
        modalities=summary,
        exclusions=excluded,
        records=manifest(included),
    )


def cache_file(run: Run, r: Record) -> Path:
    return run.root / "traces" / f"{r.id}.npz"


def prepare(run: Run, *, final: bool = False) -> None:
    info = run.require("audit")
    (run.root / "traces").mkdir(exist_ok=True)
    diagnostics = []
    with nullcontext() if run.synthetic else database(run) as con:
        for item in info["records"]:
            r = Record(**item)
            if (r.split == "test") != final:
                continue
            raw = load_raw(r, run, con)
            if final:
                diagnostic = describe(raw, run.cfg["signal"])
                diagnostics.append(diagnostic)
                if diagnostic["invalid_time"] or diagnostic["rate_mismatch"]:
                    raise ValueError("Stop: held-out timestamps outside specification")
            trace = align(raw, run.cfg["signal"])
            np.savez(
                cache_file(run, r),
                **{f.name: getattr(trace, f.name) for f in fields(trace) if f.name != "record"},
            )
    if final:
        table(run.root / "records_test.csv", diagnostics)
    run.save("prepared_test" if final else "prepared", **filter_check(run.cfg["signal"]))


def traces(run: Run, split: str) -> Iterator[Trace]:
    run.require("prepared_test" if split == "test" else "prepared")
    for item in run.require("audit")["records"]:
        r = Record(**item)
        if r.split == split:
            with np.load(cache_file(run, r), allow_pickle=False) as arrays:
                yield Trace(r, **arrays)
