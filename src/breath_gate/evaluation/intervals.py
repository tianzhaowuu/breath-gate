"""Descriptive coverage and interval scores with patient-level uncertainty."""

from collections import defaultdict

import numpy as np

from breath_gate.calibration.conformal import Band, bands, load_scores
from breath_gate.config import Config, Run
from breath_gate.data.preprocess import Indices, Trace
from breath_gate.data.records import Array
from breath_gate.evaluation.events import EVENTS, labels, stress_cases
from breath_gate.evaluation.metrics import bootstrap, paired
from breath_gate.models.base import observations, specs
from breath_gate.models.pipeline import build, predict_trace, predictions


def totals(y: Array, lo: Array, hi: Array, level: float) -> Array:
    width = hi - lo
    outside = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return np.array(
        [
            len(y),
            np.count_nonzero(outside == 0),
            width.sum(),
            (width + 2 * outside / (1 - level)).sum(),
        ]
    )


def summarize(rows: dict[int, Array], cfg: Config) -> Config:
    values = np.stack(list(rows.values()))
    coverage, width, score = (values[:, 1:] / values[:, :1]).T
    worst = np.sort(coverage)[: int(np.ceil(len(coverage) / 10))]
    return {
        "patients": len(coverage),
        "windows": int(values[:, 0].sum()),
        "pooled": float(values[:, 1].sum() / values[:, 0].sum()),
        "coverage": bootstrap(coverage, cfg),
        "width": bootstrap(width, cfg),
        "score": bootstrap(score, cfg),
        "worst_decile": float(worst.mean()),
        "patient_percentiles": np.percentile(coverage, [0, 10, 25, 50, 75, 90, 100]).tolist(),
    }


def evaluate_intervals(run: Run, split: str) -> None:
    thresholds = run.require("events")["thresholds"]
    summaries = []
    individual = []
    for spec in specs(run):
        tables = load_scores(run, spec)
        aggregate: dict[tuple[int, float, str, str], dict[int, Array]] = defaultdict(
            lambda: defaultdict(lambda: np.zeros(4))
        )
        for tr, idx, f in predictions(run, spec, split):
            groups = labels(tr, run.cfg, np.array([thresholds[e] for e in EVENTS]))
            for band in bands(run, spec, tr, idx, f, tables):
                keep, k = observations(tr, idx, band.h)
                for name, group in groups.items():
                    mask = group[k]
                    if not mask.any():
                        continue
                    key = (band.h, band.level, band.method, name)
                    subset = keep[mask]
                    aggregate[key][tr.record.patient] += totals(
                        tr.target[k[mask]], band.lo[subset], band.hi[subset], band.level
                    )
        for (h, level, method, group), rows in aggregate.items():
            meta = {"model": spec.tag, "h": h, "level": level, "method": method, "group": group}
            info = summarize(rows, run.cfg)
            compare = aggregate.get((h, level, "raw", group), {})
            current = {p: a[1] / a[0] for p, a in rows.items()}
            info["coverage_minus_raw"] = paired(
                current, {p: a[1] / a[0] for p, a in compare.items()}, run.cfg
            )
            for col, stat in ((2, "width"), (3, "score")):
                info[f"{stat}_minus_raw"] = paired(
                    {p: a[col] / a[0] for p, a in rows.items()},
                    {p: a[col] / a[0] for p, a in compare.items()},
                    run.cfg,
                )
            regular = aggregate.get((h, level, method, "regular"), {})
            info["coverage_minus_regular"] = paired(
                current, {p: a[1] / a[0] for p, a in regular.items()}, run.cfg
            )
            summaries.append({**meta, **info})
            if group == "all":
                individual.append({**meta, "coverage": current})
    run.save(f"intervals_{split}", summary=summaries)
    run.save(f"individual_{split}", values=individual)


def affected(run: Run, tr: Trace, idx: Indices, band: Band) -> Array:
    keep, k = observations(tr, idx, band.h)
    p = run.cfg["events"]
    mask = (tr.time[k] >= p["stress_at_s"]) & (
        tr.time[k] < p["stress_at_s"] + p["stress_length_s"]
    )
    return totals(tr.target[k[mask]], band.lo[keep[mask]], band.hi[keep[mask]], band.level)


def pressure_test(run: Run) -> None:
    results = []
    for spec in specs(run):
        model = build(run, spec)
        tables = load_scores(run, spec)
        for name, tr in stress_cases(run.cfg):
            idx, f = predict_trace(run, spec, model, tr)
            for band in bands(run, spec, tr, idx, f, tables):
                n, c, w, s = affected(run, tr, idx, band)
                if n:
                    results.append(
                        dict(
                            model=spec.tag,
                            case=name,
                            method=band.method,
                            h=band.h,
                            level=band.level,
                            coverage=c / n,
                            width=w / n,
                            score=s / n,
                        )
                    )
    run.save("stress", source="synthetic", summary=results)
