"""Run one stage in an isolated work directory."""

import argparse
from pathlib import Path

from breath_gate.calibration.conformal import calibrate
from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, prepare
from breath_gate.data.download import download
from breath_gate.evaluation.events import fit_events, review
from breath_gate.evaluation.intervals import evaluate_intervals, pressure_test
from breath_gate.evaluation.metrics import evaluate_points
from breath_gate.gating.figure import tradeoff
from breath_gate.gating.simulate import simulate
from breath_gate.gating.timing import benchmark
from breath_gate.models.pipeline import train

COMMANDS = ["download", "audit", "prepare", "train", "calibrate", "evaluate", "gate"]


def main() -> None:
    parser = argparse.ArgumentParser(prog="breath-gate", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", type=Path, default=Path("configs/study.toml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--db", type=Path, default=Path("work/open_access_rpm_signals_master.db"))
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    root = args.work or Path("work/synthetic" if args.synthetic else "work/respdb")
    run = Run(read_config(args.config), root, args.db, args.synthetic)
    if args.command == "download":
        if run.synthetic:
            parser.error("Synthetic mode needs no download")
        download(run.db, run.cfg["database"])
    elif args.command == "audit":
        audit(run)
    elif args.command == "prepare":
        prepare(run)
    elif args.command == "train":
        train(run)
    elif args.command == "calibrate":
        fit_events(run)
        calibrate(run)
        review(run)
        pressure_test(run)
    elif args.command == "gate":
        benchmark(run)
        simulate(run)
        tradeoff(run, "tune", run.root / "tradeoff_tune.png")
    elif args.command == "evaluate":
        evaluate_points(run)
        if (run.root / "calibrated.json").exists():
            evaluate_intervals(run, "tune")
    print(f"{args.command} complete ({'synthetic' if run.synthetic else 'RespDB'}): {root}")
