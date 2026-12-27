"""All primary estimands use the patient as the resampling unit."""

from collections import defaultdict

import numpy as np

from breath_gate.config import Config, Run
from breath_gate.data.records import Array
from breath_gate.models.base import observations, specs
from breath_gate.models.pipeline import predictions


def bootstrap(values: Array, cfg: Config) -> Config:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if not n:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    if n == 1:
        return {"n": 1, "mean": float(values[0]), "lo": None, "hi": None}
    params = cfg["statistics"]
    alpha = (1 - params["confidence"]) / 2
    rng = np.random.default_rng(cfg["seed"])
    means = values[rng.integers(n, size=(params["bootstrap"], n))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return {"n": n, "mean": float(values.mean()), "lo": float(lo), "hi": float(hi)}


def paired(a: dict[int, float], b: dict[int, float], cfg: Config) -> Config:
    return bootstrap(np.asarray([a[i] - b[i] for i in sorted(a.keys() & b.keys())]), cfg)


def point_metrics(diff: Array) -> Config:
    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(abs(diff))),
        "p99": float(np.quantile(abs(diff), 0.99)),
    }


def evaluate_points(run: Run, split: str = "tune") -> None:
    summary = []
    references: dict[tuple[int, int], dict[str, dict[int, Config]]] = defaultdict(dict)
    for spec in specs(run):
        for j, h in enumerate(run.cfg["signal"]["horizons"]):
            diffs: dict[int, list[Array]] = defaultdict(list)
            crossing = total = 0
            for tr, idx, f in predictions(run, spec, split):
                keep, k = observations(tr, idx, h)
                if len(k):
                    diffs[tr.record.patient].append(f.point[keep, j] - tr.target[k])
                    crossing += int(f.crossed[keep, j].sum())
                    total += len(k)
            if not total:
                raise ValueError(f"No observations for {spec.tag}, {h}")
            patient = {p: point_metrics(np.concatenate(d)) for p, d in diffs.items()}
            key = (spec.seconds, h)
            result = {
                "model": spec.tag,
                "h": h,
                "crossing_rate": crossing / total,
                "n_windows": total,
            }
            for metric in ("rmse", "mae", "p99"):
                current = {p: m[metric] for p, m in patient.items()}
                result[metric] = bootstrap(np.array(list(current.values())), run.cfg)
                for name, reference in references[key].items():
                    result[f"{metric}_minus_{name}"] = paired(
                        current, {p: m[metric] for p, m in reference.items()}, run.cfg
                    )
            references[key][spec.name] = patient
            summary.append(result)
    run.save(f"points_{split}", summary=summary)
