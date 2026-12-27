#!/bin/sh
# Synthetic data only. The real cohort has separate eligibility checks.
set -eu
profile="${1:-demo}"
case "$profile" in
  demo) extra="" ;;
  study) extra="--extra neural" ;;
  *) echo "Usage: scripts/reproduce.sh [demo|study] [work-directory]" >&2; exit 2 ;;
esac
out="${2:-work/synthetic-$profile}"
if test -e "$out/test.started"; then
  echo "This run is locked. Use report to regenerate its outputs." >&2
  exit 1
fi
uv sync --locked $extra
step() {
  uv run --locked $extra breath-gate "$@" --synthetic --config "configs/$profile.toml" --work "$out"
}
for command in audit prepare train calibrate evaluate gate; do
  step "$command"
done
step evaluate --final
step report
printf 'Report: %s/report/REPORT.md\nReplay: %s/report/demo.html\n' "$out" "$out"
