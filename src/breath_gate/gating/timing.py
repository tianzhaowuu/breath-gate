"""Single-window warm-up and steady-state timing, distinct from offline throughput."""

import platform
import subprocess
from time import perf_counter_ns

import numpy as np

from breath_gate.calibration.conformal import load_scores
from breath_gate.config import Config, Run
from breath_gate.data.audit import traces
from breath_gate.data.preprocess import kernel
from breath_gate.data.records import Array
from breath_gate.gating.simulate import reference
from breath_gate.models.base import BASELINES, specs
from breath_gate.models.pipeline import build


def describe_time(t: Array) -> Config:
    return {
        "n": len(t),
        "median_ms": float(np.median(t)),
        "p99_ms": float(np.quantile(t, 0.99)),
        "max_ms": float(np.max(t)),
    }


def benchmark(run: Run) -> None:
    params = run.cfg["gate"]
    hardware = platform.machine()
    if platform.system() == "Darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    results = {}
    for spec in specs(run):
        width = spec.width(run)
        tr = next(
            tr
            for tr in traces(run, "tune")
            if len(tr.origins(width)) and reference(run, tr, params["widths"][0])
        )
        window = reference(run, tr, params["widths"][0])
        assert window is not None
        model = build(run, spec)
        tab = load_scores(run, spec)
        idx = tr.origins(width)
        times = []
        taps = kernel(run.cfg["signal"])
        h = run.cfg["signal"]["horizons"][0]
        level = run.cfg["calibration"]["levels"][0]
        for j in range(params["warmup"] + params["repeats"]):
            i = idx[j % len(idx)]
            start = perf_counter_ns()
            x = tr.x[i - width + 1 : i + 1].copy()
            # Charge for a single FIR step on a ring buffer as well as a full prediction.
            _ = taps @ x[-len(taps) :]
            f = model.predict(x[None, :])
            delta = tab[h, level].correction(1 - level)
            if spec.name in BASELINES:
                lo = hi = f.point[:, 0]
            else:
                lo, hi = f.quantiles[:, 0, 2], f.quantiles[:, 0, 4]
            _ = window.contains(lo - delta, hi + delta)
            times.append((perf_counter_ns() - start) * 1e-6)
        start_up, steady = np.split(np.asarray(times), [params["warmup"]])
        budgets = {}
        for h in run.cfg["signal"]["horizons"]:
            limit_ms = h * 1000 / run.cfg["signal"]["hz"]
            total = steady + params["device_ms"]
            budgets[str(h)] = {
                "usable": bool(np.max(total) <= limit_ms),
                "late_fraction": float(np.mean(total > limit_ms)),
                "spare_ms_p99": float(limit_ms - np.quantile(total, 0.99)),
            }
        result = {
            "warmup": describe_time(start_up),
            "steady": describe_time(steady),
            "budgets": budgets,
            "device": "cpu",
            "exceeds_tick_fraction": float(np.mean(steady > 1000 / run.cfg["signal"]["hz"])),
        }
        if spec.name == "chronos":
            from breath_gate.models.neural import device_for

            result["device"] = device_for(run.cfg["neural"]["device"])
        results[spec.tag] = result
    run.save(
        "timing",
        hardware=hardware,
        system=platform.platform(),
        models=results,
        device_ms=params["device_ms"],
    )
