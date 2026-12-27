"""Simulated decisions are functions of issued predictions; scoring uses later truth."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from breath_gate.calibration.conformal import bands, load_scores
from breath_gate.config import Config, Run
from breath_gate.data.preprocess import Indices, Trace
from breath_gate.data.records import Array
from breath_gate.evaluation.metrics import bootstrap, paired
from breath_gate.models.base import Spec, observations, specs
from breath_gate.models.pipeline import predictions

Mask = NDArray[np.bool_]


class Window(NamedTuple):
    low: float
    high: float

    def inside(self, x: Array) -> Mask:
        return (self.low <= x) & (x <= self.high)

    def contains(self, lo: Array, hi: Array, cap: float = 1.0) -> Mask:
        return (lo >= self.low) & (hi <= self.high) & (hi - lo <= cap * (self.high - self.low))

    def outside_mm(self, x: Array) -> Array:
        return np.maximum(self.low - x, 0) + np.maximum(x - self.high, 0)


def reference(run: Run, tr: Trace, fraction: float) -> Window | None:
    params = run.cfg["gate"]
    direction = "low" if run.synthetic else params["respdb_direction"]
    if direction not in ("low", "high"):
        raise ValueError("RespDB end-expiration direction is unverified. Stop.")
    sec = params["reference_s"]
    y = tr.target[(tr.time < sec) & (tr.available <= sec)]
    if len(y) < sec * run.cfg["signal"]["hz"] or not np.isfinite(y).all() or np.ptp(y) <= 0:
        return None
    size = fraction * np.ptp(y)
    if direction == "low":
        return Window(float(y.min()), float(y.min() + size))
    return Window(float(y.max() - size), float(y.max()))


@dataclass
class GateStats:
    total: int = 0
    on: int = 0
    switches: int = 0
    misses: int = 0
    distances: list[Array] = field(default_factory=list)

    def add(self, open_mask: Mask, distance: Array, indices: Indices) -> None:
        self.total += len(indices)
        self.on += int(open_mask.sum())
        self.switches += int(np.sum((np.diff(indices) == 1) & (open_mask[1:] != open_mask[:-1])))
        errors = distance[open_mask & (distance > 0)]
        if len(errors):
            self.distances.append(errors)
            self.misses += len(errors)

    def metrics(self, hz: int) -> Config:
        distances = np.concatenate(self.distances) if self.distances else np.array([])
        return dict(
            efficiency=self.on / self.total if self.total else np.nan,
            miss=self.misses / self.on if self.on else np.nan,
            mean_mm=float(distances.mean()) if self.misses else np.nan,
            p95_mm=float(np.quantile(distances, 0.95)) if self.misses else np.nan,
            switches_min=self.switches * 60 * hz / self.total if self.total else np.nan,
        )


class Policy(NamedTuple):
    h: int
    fraction: float
    rule: str
    method: str = ""
    level: float = 0.0
    cap: float = 1.0


def gate_records(
    run: Run, spec: Spec, split: str
) -> Iterator[tuple[int, Policy, Mask, Array, Indices]]:
    params = run.cfg["gate"]
    tables = load_scores(run, spec)
    for tr, idx, f in predictions(run, spec, split):
        windows = [(w, reference(run, tr, w)) for w in params["widths"]]
        # No decisions or adaptive feedback for the first 30 s of the gate replay.
        ready = tr.time[idx] >= params["reference_s"]
        idx = idx[ready]
        f = type(f)(f.point[ready], f.quantiles[ready], f.crossed[ready])
        patient = tr.record.patient
        valid = {}
        for j, h in enumerate(run.cfg["signal"]["horizons"]):
            keep, k = observations(tr, idx, h)
            if not len(k):
                continue
            for w, window in windows:
                if window is None:
                    continue
                distance = window.outside_mm(tr.target[k])
                valid[h, w] = (keep, k, distance)
                for rule, mask in (
                    ("current", window.inside(tr.current[idx[keep]])),
                    ("point", window.inside(f.point[keep, j])),
                    ("oracle", distance == 0),
                ):
                    yield patient, Policy(h, w, rule), mask, distance, k
        for b in bands(run, spec, tr, idx, f, tables):
            for w, window in windows:
                if window is None or (b.h, w) not in valid:
                    continue
                keep, k, distance = valid[b.h, w]
                inside = window.contains(b.lo[keep], b.hi[keep])
                yield patient, Policy(b.h, w, "interval", b.method, b.level), inside, distance, k
                width = b.hi[keep] - b.lo[keep]
                for cap in params["caps"]:
                    mask = inside & (width <= cap * (window.high - window.low))
                    yield (
                        patient,
                        Policy(b.h, w, "limited", b.method, b.level, cap),
                        mask,
                        distance,
                        k,
                    )


def summarize(
    run: Run, spec: Spec, split: str
) -> tuple[list[Config], dict[Policy, dict[int, float]]]:
    pool: dict[Policy, dict[int, GateStats]] = defaultdict(lambda: defaultdict(GateStats))
    for patient, key, mask, distance, k in gate_records(run, spec, split):
        pool[key][patient].add(mask, distance, k)
    summary = []
    miss = {}
    for key, stats in pool.items():
        by_patient = {p: s.metrics(run.cfg["signal"]["hz"]) for p, s in stats.items()}
        metrics = {
            m: bootstrap(np.asarray([x[m] for x in by_patient.values()]), run.cfg)
            for m in next(iter(by_patient.values()))
        }
        miss[key] = {p: x["miss"] for p, x in by_patient.items()}
        summary.append(
            {
                "model": spec.tag,
                **key._asdict(),
                **metrics,
                "zero_on": sum(s.on == 0 for s in stats.values()),
            }
        )
    return summary, miss


def select(rows: list[Config], params: Config) -> list[Config]:
    """Tune width caps by distance to target efficiency. Never look at test outcomes."""
    candidates: dict[tuple[int, float, float, str], list[Config]] = defaultdict(list)
    for r in rows:
        if r["rule"] == "limited" and r["efficiency"]["mean"] > 0:
            candidates[r["h"], r["fraction"], r["level"], r["method"]].append(r)
    result = []
    for (h, w, level, method), choices in candidates.items():
        for target in params["efficiencies"]:
            best = min(choices, key=lambda r: (abs(r["efficiency"]["mean"] - target), r["cap"]))
            if abs(best["efficiency"]["mean"] - target) <= params["tolerance"]:
                result.append(
                    dict(
                        h=h, fraction=w, level=level, method=method, cap=best["cap"], target=target
                    )
                )
    return result


def compare(
    run: Run,
    spec: Spec,
    rows: list[Config],
    miss: dict[Policy, dict[int, float]],
    choices: list[Config],
) -> list[Config]:
    efficiencies = {
        Policy(**{k: r[k] for k in Policy._fields}): r["efficiency"]["mean"] for r in rows
    }
    keys = {
        (c["h"], c["fraction"], c["level"], c["target"], c["method"]): Policy(
            c["h"], c["fraction"], "limited", c["method"], c["level"], c["cap"]
        )
        for c in choices
    }
    results = []
    for (h, w, level, target, method), alternative in keys.items():
        base = keys.get((h, w, level, target, "raw"))
        if (
            method == "raw"
            or base is None
            or base not in efficiencies
            or alternative not in efficiencies
        ):
            continue
        a, b = efficiencies[alternative], efficiencies[base]
        estimate = paired(miss[alternative], miss[base], run.cfg)
        matched = abs(a - b) <= run.cfg["gate"]["tolerance"] and estimate["n"] > 0
        results.append(
            dict(
                model=spec.tag,
                h=h,
                fraction=w,
                level=level,
                method=method,
                target=target,
                raw_cap=base.cap,
                cap=alternative.cap,
                raw_efficiency=b,
                efficiency=a,
                matched=matched,
                miss_difference=estimate if matched else None,
            )
        )
    return results


def simulate(run: Run, split: str = "tune") -> None:
    if split not in ("tune", "test"):
        raise ValueError("Unknown gate split")
    timings = run.require("timing")["models"]
    choices = {} if split == "tune" else run.require("gate_tune")["choices"]
    rows, comparisons = [], []
    for spec in specs(run):
        results, miss = summarize(run, spec, split)
        for r in results:
            r["usable"] = (
                None
                if r["rule"] == "oracle"
                else (
                    timings[spec.tag]["budgets"][str(r["h"])]["usable"]
                    if r["rule"] != "current"
                    else run.cfg["gate"]["device_ms"] <= r["h"] * 1000 / run.cfg["signal"]["hz"]
                )
            )
        rows.extend(results)
        if split == "tune":
            choices[spec.tag] = select([r for r in results if r["usable"]], run.cfg["gate"])
        comparisons.extend(compare(run, spec, results, miss, choices[spec.tag]))
    run.save(f"gate_{split}", summary=rows, choices=choices, comparisons=comparisons)
