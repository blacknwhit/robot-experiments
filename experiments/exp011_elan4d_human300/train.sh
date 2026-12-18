#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${POLICY_PY:?Set the verified policy interpreter}"
: "${ROBOT_EXPERIMENTS_HOME:?Set the read-only resource root}"
: "${ROBOT_EXPERIMENTS_RUN_ROOT:?Set the persistent POSIX output root}"
export TMPDIR="${TMPDIR:-/tmp}"
if (( ${#TMPDIR} > 60 )); then
    TMPDIR=$(mktemp -d /tmp/elan.XXXXXXXX)
fi
args=(--home "$ROBOT_EXPERIMENTS_HOME" --run-root "$ROBOT_EXPERIMENTS_RUN_ROOT")
if [[ -n "${EXP011_RESOURCES:-}" ]]; then args+=(--resources "$EXP011_RESOURCES"); fi
exec "$POLICY_PY" -B -m experiments.exp011_elan4d_human300.run "${args[@]}" "$@"
