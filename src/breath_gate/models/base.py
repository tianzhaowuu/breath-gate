"""Predictors consume one or more independent history windows, never future rows."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from breath_gate.config import Config, Run
from breath_gate.data.audit import traces
from breath_gate.data.preprocess import Indices, Trace
from breath_gate.data.records import Array

BASELINES = ("last", "linear", "ridge")


@dataclass(frozen=True)
class Spec:
    name: str
    seconds: int

    @property
    def tag(self) -> str:
        return f"{self.name}-{self.seconds}s"

    def width(self, run: Run) -> int:
        return self.seconds * run.cfg["signal"]["hz"]


def specs(run: Run) -> Iterator[Spec]:
    for model in run.cfg["models"]["names"]:
        for length in run.cfg["signal"]["history_s"]:
            yield Spec(model, length)


@dataclass
class Forecast:
    point: Array  # [window, horizon]
    quantiles: Array  # [window, horizon, level]
    crossed: NDArray[np.bool_]


class Predictor(Protocol):
    def predict(self, history: Array) -> Forecast: ...


def ordered(q: Array, point: Array | None = None) -> Forecast:
    if not np.all(np.isfinite(q)):
        raise ValueError("Nonfinite forecast")
    crossed = np.any(np.diff(q, axis=-1) < 0, axis=-1)
    sorted_q = np.sort(q, axis=-1)
    return Forecast(sorted_q[..., 3] if point is None else point, sorted_q, crossed)


def normalize(x: Array, floor: float) -> tuple[Array, Array, Array]:
    loc = x[:, -1:]
    scale = x.std(axis=1, keepdims=True).clip(min=floor)
    return (x - loc) / scale, loc, scale


def training_samples(run: Run, spec: Spec) -> Iterator[tuple[Array, Array]]:
    horizons = np.asarray(run.cfg["signal"]["horizons"])
    for tr in traces(run, "train"):
        idx = tr.origins(spec.width(run))
        idx = idx[idx + horizons.max() < len(tr.time)]
        idx = idx[np.all(np.isfinite(tr.target[idx[:, None] + horizons]), axis=1)]
        if not len(idx):
            continue
        rng = np.random.default_rng([run.cfg["seed"], tr.record.id, spec.seconds])
        chosen = rng.choice(
            idx, size=min(len(idx), run.cfg["models"]["samples_per_record"]), replace=False
        )
        yield tr.windows(chosen, spec.width(run)), tr.target[chosen[:, None] + horizons]


def patient_weights(patients: Indices) -> Array:
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def weighted(values: Array, weights: Array, levels: Array) -> Array:
    if not len(values) or np.any(~np.isfinite(values)):
        raise ValueError("No valid empirical distribution")
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    loc = np.searchsorted(cdf, levels * cdf[-1], side="left")
    return values[order[loc.clip(0, len(order) - 1)]]


def observations(tr: Trace, idx: Indices, horizon: int) -> tuple[Indices, Indices]:
    """Indices into the prediction array and trace respectively, for scoring only."""
    target = idx + horizon
    keep = np.flatnonzero(target < len(tr.time))
    keep = keep[np.isfinite(tr.target[target[keep]])]
    return keep, target[keep]


class Baseline:
    def __init__(
        self, name: str, config: Config, coef: Array | None = None, residuals: Array | None = None
    ) -> None:
        self.name = name
        self.h = np.asarray(config["signal"]["horizons"])
        self.params = config["models"]
        self.coef = coef
        self.residuals = residuals

    def point(self, x: Array) -> Array:
        if self.name == "last":
            return np.repeat(x[:, -1:], len(self.h), axis=1)
        if self.name == "linear":
            n = self.params["linear_points"]
            time = np.arange(n) - (n - 1) / 2
            slope = (x[:, -n:] @ time) / (time @ time)
            return x[:, -n:].mean(axis=1, keepdims=True) + slope[:, None] * (self.h + (n - 1) / 2)
        if self.name == "ridge" and self.coef is not None:
            z, loc, scale = normalize(x, self.params["scale_floor_mm"])
            return loc + scale * (z @ self.coef)
        raise ValueError(f"Unknown or unfitted model: {self.name}")

    def predict(self, history: Array) -> Forecast:
        if self.residuals is None:
            raise ValueError("Missing tuning residuals")
        p = self.point(history)
        return ordered(p[..., None] + self.residuals, p)


def fit_baseline(run: Run, spec: Spec) -> Baseline:
    model = Baseline(spec.name, run.cfg)
    if spec.name == "ridge":
        n = spec.width(run)
        gram = np.eye(n) * model.params["ridge_penalty"]
        xy = np.zeros((n, len(model.h)))
        for x, y in training_samples(run, spec):
            z, loc, scale = normalize(x, model.params["scale_floor_mm"])
            gram += z.T @ z
            xy += z.T @ ((y - loc) / scale)
        model.coef = np.linalg.solve(gram, xy)
    errors: list[list[Array]] = [[] for _ in model.h]
    patients: list[list[Indices]] = [[] for _ in model.h]
    for tr in traces(run, "tune"):
        idx = tr.origins(spec.width(run))
        if not len(idx):
            continue
        pred = model.point(tr.windows(idx, spec.width(run)))
        for j, h in enumerate(model.h):
            keep, k = observations(tr, idx, h)
            errors[j].append(tr.target[k] - pred[keep, j])
            patients[j].append(np.full(len(k), tr.record.patient))
    model.residuals = np.stack(
        [
            weighted(
                np.concatenate(e),
                patient_weights(np.concatenate(p)),
                np.asarray(model.params["quantiles"]),
            )
            for e, p in zip(errors, patients, strict=True)
        ]
    )
    return model
