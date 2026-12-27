"""Empirical calibration for dependent windows. No conditional coverage claim."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from breath_gate.config import Config, Run
from breath_gate.data.preprocess import Indices, Trace
from breath_gate.data.records import Array
from breath_gate.models.base import BASELINES, Forecast, Spec, observations, patient_weights, specs
from breath_gate.models.pipeline import build, cache, predictions

METHODS = ("raw", "split", "adaptive")


def nominal(f: Forecast, j: int, level: float, quantiles: list[float]) -> tuple[Array, Array]:
    k = quantiles.index(round((1 - level) / 2, 6))
    return f.quantiles[:, j, k], f.quantiles[:, j, -k - 1]


@dataclass
class Scores:
    values: Array
    cdf: Array
    patients: int

    @classmethod
    def from_samples(cls, values: Array, patients: Indices) -> "Scores":
        if not len(values) or np.any(~np.isfinite(values)):
            raise ValueError("Missing or non-finite calibration data")
        perm = np.argsort(values)
        cdf = np.cumsum(patient_weights(patients)[perm])
        return cls(values[perm], cdf / cdf[-1], len(np.unique(patients)))

    def correction(self, alpha: float) -> float:
        probability = (1 - alpha) * (1 + 1 / self.patients)
        if probability > 1 + 1e-10:
            raise ValueError("Insufficient independent patients for requested level")
        i = np.searchsorted(self.cdf, min(1.0, probability), side="left")
        return float(self.values[i])


def adaptive(
    lo: Array,
    hi: Array,
    y: Array,
    issued: Array,
    due: Array,
    scores: Scores,
    alpha: float,
    params: Config,
) -> tuple[Array, Array]:
    """Feedback is read at maturity, not when a prediction is issued."""
    if np.any(np.diff(issued) < 0) or np.any(due[1:] < due[:-1]) or np.any(due < issued):
        raise ValueError("Invalid feedback clock")
    out_lo, out_hi = np.empty(len(lo)), np.empty(len(hi))
    gamma = params["gamma"]
    lower = 1 / (scores.patients + 1)
    upper = params["alpha_max"]
    state = alpha
    correction = lru_cache(maxsize=4096)(scores.correction)
    pending = 0
    for i, now in enumerate(issued):
        while pending < i and due[pending] <= now:
            truth = y[pending]
            if np.isfinite(truth):
                miss = float(truth < out_lo[pending] or truth > out_hi[pending])
                state = min(upper, max(lower, state + gamma * (alpha - miss)))
            pending += 1
        radius = max(correction(round(state, 12)), (lo[i] - hi[i]) / 2)
        out_lo[i] = lo[i] - radius
        out_hi[i] = hi[i] + radius
    return out_lo, out_hi


def fit_scores(run: Run, spec: Spec) -> None:
    params = run.cfg
    for j, h in enumerate(params["signal"]["horizons"]):
        levels = params["calibration"]["levels"]
        pool: list[list[Array]] = [[] for _ in levels]
        patients = []
        for tr, idx, f in predictions(run, spec, "cal"):
            keep, k = observations(tr, idx, h)
            patients.append(np.full(len(k), tr.record.patient))
            for z, level in enumerate(levels):
                if spec.name in BASELINES:
                    values = abs(tr.target[k] - f.point[keep, j])
                else:
                    low, high = nominal(f, j, level, params["models"]["quantiles"])
                    values = np.maximum(low[keep] - tr.target[k], tr.target[k] - high[keep])
                pool[z].append(values)
        ids = np.concatenate(patients)
        for level, samples in zip(levels, pool, strict=True):
            scores = Scores.from_samples(np.concatenate(samples), ids)
            scores.correction(1 - level)
            np.savez(
                run.root / "scores" / f"{spec.tag}-{h}-{level}.npz",
                values=scores.values,
                cdf=scores.cdf,
                patients=scores.patients,
            )


def load_scores(run: Run, spec: Spec) -> dict[tuple[int, float], Scores]:
    run.require("calibrated")
    tables = {}
    for h in run.cfg["signal"]["horizons"]:
        for level in run.cfg["calibration"]["levels"]:
            with np.load(run.root / "scores" / f"{spec.tag}-{h}-{level}.npz") as a:
                tables[h, level] = Scores(a["values"], a["cdf"], int(a["patients"]))
    return tables


def calibrate(run: Run) -> None:
    run.require("trained")
    (run.root / "scores").mkdir(exist_ok=True)
    for spec in specs(run):
        print("Calibrating", spec.tag, flush=True)
        cache(run, spec, build(run, spec), "cal")
        fit_scores(run, spec)
    run.save("calibrated", methods=list(METHODS))


@dataclass
class Band:
    h: int
    level: float
    method: str
    lo: Array
    hi: Array


def bands(
    run: Run,
    spec: Spec,
    tr: Trace,
    idx: Indices,
    f: Forecast,
    tables: dict[tuple[int, float], Scores],
) -> Iterator[Band]:
    params = run.cfg["calibration"]
    for j, h in enumerate(run.cfg["signal"]["horizons"]):
        # Include every issued forecast. Unobserved tail remains pending forever.
        valid = idx + h < len(tr.time)
        y = np.full(len(idx), np.nan)
        due = np.full(len(idx), np.inf)
        y[valid] = tr.target[idx[valid] + h]
        due[valid] = tr.available[idx[valid] + h]
        for level in params["levels"]:
            lower, upper = nominal(f, j, level, run.cfg["models"]["quantiles"])
            yield Band(h, level, "raw", lower, upper)
            if spec.name in BASELINES:
                lower = upper = f.point[:, j]
            scores = tables[h, level]
            delta = np.maximum(scores.correction(1 - level), (lower - upper) / 2)
            yield Band(h, level, "split", lower - delta, upper + delta)
            lo, hi = adaptive(lower, upper, y, tr.time[idx], due, scores, 1 - level, params)
            yield Band(h, level, "adaptive", lo, hi)
