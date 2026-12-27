"""Offline group annotations, never features. Definitions are proxies, not diagnoses."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from breath_gate.config import Config, Run
from breath_gate.data.audit import traces
from breath_gate.data.preprocess import Trace, align
from breath_gate.data.records import Array, Raw, Record, synthetic

EVENTS = ("drift", "amplitude", "period", "hold")


def features(y: Array, cfg: Config) -> Array:
    """Compare 5 s blocks to preceding history. One feature vector per block."""
    hz = cfg["signal"]["hz"]
    params = cfg["events"]
    n, ref = params["block_s"] * hz, params["reference_s"] * hz
    output = np.full(((len(y) + n - 1) // n, len(EVENTS)), np.nan)
    for i in range(ref, len(y) - n + 1, n):
        hist = y[i - ref : i]
        block = y[i : i + n]
        if not np.all(np.isfinite(y[i - ref : i + n])):
            continue
        a, b = np.quantile(hist, params["span_quantiles"])
        c, d = np.quantile(block, params["span_quantiles"])
        span = max(b - a, cfg["models"]["scale_floor_mm"])
        output[i // n, [0, 1, 3]] = [
            abs(c - a) / span,
            abs((d - c) / span - 1),
            1 - (d - c) / span,
        ]
        peaks, _ = find_peaks(
            y[i - ref : i + n],
            distance=hz * params["min_peak_s"],
            prominence=params["peak_prominence"] * span,
        )
        periods = np.diff(peaks)
        before = periods[peaks[1:] < ref]
        after = periods[peaks[1:] >= ref]
        if len(before) and len(after):
            output[i // n, 2] = abs(np.median(after) / np.median(before) - 1)
    return output


def labels(tr: Trace, cfg: Config, thresholds: Array) -> dict[str, NDArray[np.bool_]]:
    values = features(tr.target, cfg)
    n = cfg["events"]["block_s"] * cfg["signal"]["hz"]
    groups = {
        name: np.repeat(values[:, j] > thresholds[j], n)[: len(tr.time)]
        for j, name in enumerate(EVENTS)
    }
    known = np.repeat(np.all(np.isfinite(values), axis=1), n)[: len(tr.time)]
    groups["regular"] = known & ~np.logical_or.reduce(list(groups.values()))
    groups["all"] = np.ones(len(tr.time), dtype=bool)
    return groups


def fit_events(run: Run) -> None:
    data = np.concatenate([features(tr.target, run.cfg) for tr in traces(run, "train")])
    thresholds = np.nanquantile(data, run.cfg["events"]["quantile"], axis=0)
    # A quiet block must also be flatter than the high quantile of single-step
    # changes in typical training records. This separates small span drops from holds.
    q = run.cfg["events"]["quantile"]
    motion = []
    for tr in traces(run, "train"):
        low, high = np.nanquantile(tr.target, [1 - q, q])
        span = max(high - low, run.cfg["models"]["scale_floor_mm"])
        motion.append(np.nanquantile(np.abs(np.diff(tr.target)), q) / span)
    thresholds[3] = max(thresholds[3], 1 - np.nanquantile(motion, q))
    run.save("events", thresholds=dict(zip(EVENTS, thresholds.tolist(), strict=True)))


def review(run: Run) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = run.require("events")
    thresholds = np.array([settings["thresholds"][e] for e in EVENTS])
    # Randomly select 50 distinct recordings from non-test partitions.
    ids = [r["id"] for r in run.require("audit")["records"] if r["split"] != "test"]
    rng = np.random.default_rng(run.cfg["seed"])
    selected = set(rng.choice(ids, run.cfg["events"]["review"], replace=False))
    folder = run.root / "review"
    folder.mkdir(exist_ok=True)
    colors = ["#D97706", "#A53E72", "#2563EB", "#15803D"]
    for split in ("train", "tune", "cal"):
        for tr in traces(run, split):
            if tr.record.id not in selected:
                continue
            groups = labels(tr, run.cfg, thresholds)
            fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
            ax.plot(tr.time, tr.target, lw=1, color="#172940")
            for j, name in enumerate(EVENTS):
                ax.fill_between(
                    tr.time,
                    0.045 * j,
                    0.045 * j + 0.035,
                    where=groups[name],
                    transform=ax.get_xaxis_transform(),
                    color=colors[j],
                    label=name,
                )
            lo, hi = ax.get_ylim()
            ax.set(
                ylim=(lo - 0.28 * (hi - lo), hi),
                xlabel="Time (s)",
                ylabel="Displacement (mm)",
                title=f"Offline proxy review · {split} · {tr.record.modality}",
            )
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncols=4, frameon=False)
            fig.savefig(folder / f"review-{tr.record.id}.png", dpi=110)
            plt.close(fig)


def stress_cases(cfg: Config) -> Iterator[tuple[str, Trace]]:
    """One deterministic synthetic control and four isolated disturbances."""
    raw = synthetic(Record(10001, -1, "4DCT", "stress"), cfg)
    p = cfg["events"]
    t = raw.time
    start = p["stress_at_s"]
    duration = p["stress_length_s"]
    mask = (t >= start) & (t < start + duration)
    for name in ("control", *EVENTS):
        y = raw.mm.copy()
        if name == "drift":
            y += p["drift_mm"] * np.clip((t - start) / duration, 0, 1)
        if name == "amplitude":
            y[mask] *= p["amplitude_factor"]
        if name == "period":
            y[mask] = np.interp(start + (t[mask] - start) / p["period_factor"], t, raw.mm)
        if name == "hold":
            y[mask] = raw.mm[np.searchsorted(t, start)]
        yield name, align(Raw(raw.record, t, y), cfg["signal"])
