#!/bin/sh
set -eu
exec uv run --locked breath-gate download "$@"
