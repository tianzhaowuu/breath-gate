"""Freeze the experiment before materializing any held-out forecast inputs."""

import hashlib
from pathlib import Path

from breath_gate.config import Config, Run, fingerprint
from breath_gate.data.audit import prepare
from breath_gate.evaluation.intervals import evaluate_intervals
from breath_gate.evaluation.metrics import evaluate_points
from breath_gate.gating.simulate import simulate
from breath_gate.models.base import specs
from breath_gate.models.pipeline import build, cache


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(run: Run) -> Config:
    names = (
        "audit",
        "prepared",
        "trained",
        "calibrated",
        "events",
        "points_tune",
        "intervals_tune",
        "timing",
        "gate_tune",
    )
    for name in names:
        run.require(name)
    files = [run.root / f"{n}.json" for n in names]
    for folder in ("models", "scores"):
        files.extend(sorted((run.root / folder).glob("*")))
    source = Path(__file__).resolve().parents[1]
    logic = {
        str(p.relative_to(source)): digest(p)
        for p in source.rglob("*.py")
        if p.stem not in ("report", "demo", "figure", "cli")
    }
    return {
        "configuration": run.key,
        "logic": logic,
        "artifacts": {str(p.relative_to(run.root)): digest(p) for p in files},
    }


def freeze(run: Run) -> None:
    if (run.root / "test.started").exists():
        raise ValueError("Held-out evaluation already started")
    if not run.synthetic:
        if not run.cfg["database"]["approved"] or run.cfg["gate"]["respdb_direction"] not in (
            "low",
            "high",
        ):
            raise ValueError("Real data clearance and confirmed signal direction required")
    frozen = snapshot(run)
    run.save("frozen", digest=fingerprint(frozen), manifest=frozen, configuration=run.cfg)


def final_evaluation(run: Run) -> None:
    previous = run.require("frozen")
    if fingerprint(snapshot(run)) != previous["digest"]:
        raise ValueError("Inputs changed after freeze")
    with (run.root / "test.started").open("x") as marker:
        marker.write(previous["digest"] + "\n")
    prepare(run, final=True)
    for spec in specs(run):
        print(f"Held-out prediction {spec.tag}", flush=True)
        cache(run, spec, build(run, spec), "test")
    evaluate_points(run, "test")
    evaluate_intervals(run, "test")
    simulate(run, "test")
    run.save("complete", digest=previous["digest"])
