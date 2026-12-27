"""Run one stage in an isolated work directory."""

import argparse
from pathlib import Path

from breath_gate.config import Run, read_config
from breath_gate.data.audit import audit, prepare
from breath_gate.data.download import download

COMMANDS = ["download", "audit", "prepare"]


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
    print(f"{args.command} complete ({'synthetic' if run.synthetic else 'RespDB'}): {root}")
