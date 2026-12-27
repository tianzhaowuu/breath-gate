"""Self-contained local replay of anonymous development traces. No browser uploads."""

import json
from pathlib import Path

from breath_gate.calibration.conformal import bands, load_scores
from breath_gate.config import Config, Run
from breath_gate.gating.simulate import reference
from breath_gate.models.base import Forecast, Spec, observations
from breath_gate.models.pipeline import predictions


def demo_data(run: Run) -> Config:
    settings = run.cfg["gate"]
    signal = run.cfg["signal"]
    seconds = signal["history_s"][0]
    names = run.cfg["models"]["names"]
    model = "chronos" if "chronos" in names else names[-1]
    spec = Spec(model, seconds)
    tables = load_scores(run, spec)
    records = []
    for tr, idx, f in predictions(run, spec, "tune"):
        windows = {int(100 * w): reference(run, tr, w) for w in settings["widths"]}
        if any(w is None for w in windows.values()):
            continue
        ready = tr.time[idx] >= settings["reference_s"]
        f = Forecast(f.point[ready], f.quantiles[ready], f.crossed[ready])
        idx = idx[ready]
        if len(idx) <= max(signal["horizons"]):
            continue
        by_h = {}
        for j, h in enumerate(signal["horizons"]):
            keep, k = observations(tr, idx, h)
            if not len(k):
                break
            by_h[h] = dict(
                time=tr.time[k].round(5).tolist(),
                truth=tr.target[k].tolist(),
                point=f.point[keep, j].tolist(),
                q={},
            )
        if len(by_h) != len(signal["horizons"]):
            continue
        for b in bands(run, spec, tr, idx, f, tables):
            keep, _ = observations(tr, idx, b.h)
            by_h[b.h]["q"][f"{b.method}-{round(100 * b.level)}"] = [
                b.lo[keep].tolist(),
                b.hi[keep].tolist(),
            ]
        records.append(dict(modality=tr.record.modality, windows=windows, horizons=by_h))
        if len(records) == settings["demo_records"]:
            break
    if not records:
        raise ValueError("No complete reference for demonstration")
    return {
        "records": records,
        "model": spec.tag,
        "hz": signal["hz"],
        "synthetic": run.synthetic,
        "levels": [round(100 * c) for c in run.cfg["calibration"]["levels"]],
    }


def demo(run: Run, path: Path) -> None:
    template = Path(__file__).with_name("replay.html").read_text()
    payload = json.dumps(demo_data(run), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    path.write_text(template.replace("__PAYLOAD__", payload))
