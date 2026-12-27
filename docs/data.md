# Replaying the data pipeline

From the repository root with uv installed, run the offline fixture first.

```sh
uv sync --locked
uv run pytest -q
uv run breath-gate audit --synthetic
uv run breath-gate prepare --synthetic
```

Local output under `work/synthetic` includes the patient manifest and exclusions in `audit.json`, record and patient CSVs, the measured FIR response in `prepared.json` and per-record arrays. Test waveforms stay out of the prepared development set. The signal generator uses patient-separated groups and a seed plus record index.

For [RespDB 1.0.1](https://doi.org/10.25592/uhhfdm.17691), run `scripts/download.sh` again to resume, then `uv run breath-gate audit`. An interrupted download keeps the .part file. Never unpickle an arbitrary database. The reader checks the published digest, opens SQLite read-only and refuses to continue when inventory or grouping checks fail. The release discrepancy in PLAN.md requires resolution before proceeding. The default database path is work/open_access_rpm_signals_master.db. Supply the same `--db PATH` on all steps when using an external data directory.

For 66 Hz, filter in acquisition order and use the latest filtered value at or before each grid time. A gap resets the filter. The first taps without sufficient history are excluded. The impulse delay measures signal lag, not CPU time. At 25 Hz there is no low-pass filter. The current-value policy uses the last available raw measurement. The raw forecast target is linearly interpolated only between adjacent valid observations, with online feedback delayed to the right endpoint. No input is advanced by the filter delay.

Diagnostics flag samples beyond the outer IQR fences per recording for inspection only. They never enter model inputs or filtering. No model selection uses test diagnostics. All diagnostic files are local.

The initial diagnostics cover only train, tune, and calibration. The sealed evaluation writes records_test.csv separately. Patient linkage and aggregate enrolment counts are verified before model training. The marker test.started prevents opening a second evaluation in the same run. See [the catalogue discrepancy](respdb.md) for the current stop condition.
