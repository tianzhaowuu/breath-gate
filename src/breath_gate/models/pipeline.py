"""Model persistence and per-record, forecast-origin indexed predictions."""

from collections.abc import Iterator

import numpy as np

from breath_gate.config import Run
from breath_gate.data.audit import traces
from breath_gate.data.preprocess import Indices, Trace
from breath_gate.models.base import (
    BASELINES,
    Baseline,
    Forecast,
    Predictor,
    Spec,
    fit_baseline,
    specs,
)


def build(run: Run, spec: Spec, *, fit: bool = False) -> Predictor:
    path = run.root / "models" / (spec.tag + ".npz")
    if spec.name in BASELINES:
        if fit:
            model = fit_baseline(run, spec)
            np.savez(
                path,
                residuals=model.residuals,
                coef=model.coef if model.coef is not None else np.empty(0),
            )
            return model
        with np.load(path) as arrays:
            return Baseline(spec.name, run.cfg, arrays["coef"], arrays["residuals"])
    if spec.name in ("gru", "chronos"):
        from breath_gate.models.neural import Neural

        return Neural(run, spec, fit)
    raise ValueError(f"Unknown model: {spec.name}")


def predict_trace(run: Run, spec: Spec, model: Predictor, tr: Trace) -> tuple[Indices, Forecast]:
    width = spec.width(run)
    idx = tr.origins(width)
    batch = run.cfg["models"]["batch"]
    if not len(idx):
        empty = np.empty((0, len(run.cfg["signal"]["horizons"])))
        return idx, Forecast(empty, np.empty((*empty.shape, 7)), empty.astype(bool))
    frames = [
        model.predict(tr.windows(idx[i : i + batch], width)) for i in range(0, len(idx), batch)
    ]
    return idx, Forecast(
        np.concatenate([f.point for f in frames]),
        np.concatenate([f.quantiles for f in frames]),
        np.concatenate([f.crossed for f in frames]),
    )


def cache(run: Run, spec: Spec, model: Predictor, split: str) -> None:
    root = run.root / "forecasts" / spec.tag
    root.mkdir(exist_ok=True, parents=True)
    for tr in traces(run, split):
        idx, f = predict_trace(run, spec, model, tr)
        np.savez(
            root / f"{tr.record.id}.npz", idx=idx, point=f.point, q=f.quantiles, crossed=f.crossed
        )


def predictions(run: Run, spec: Spec, split: str) -> Iterator[tuple[Trace, Indices, Forecast]]:
    run.require("trained")
    for tr in traces(run, split):
        with np.load(run.root / "forecasts" / spec.tag / f"{tr.record.id}.npz") as arr:
            yield tr, arr["idx"], Forecast(arr["point"], arr["q"], arr["crossed"])


def train(run: Run) -> None:
    run.require("prepared")
    (run.root / "models").mkdir(exist_ok=True)
    for spec in specs(run):
        print("Fitting", spec.tag, flush=True)
        predictor = build(run, spec, fit=True)
        cache(run, spec, predictor, "tune")
    run.save("trained", models=[s.tag for s in specs(run)])
