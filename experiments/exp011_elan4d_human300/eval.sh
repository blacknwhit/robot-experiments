#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ROBOT_EXPERIMENTS_HOME:?Set the read-only resource root}"
: "${POLICY_PY:?Set the policy interpreter}"
: "${SIM_PY:?Set the RoboCasa simulator interpreter or wrapper}"
mode="${1:?smoke or full}"
spec="${2:?Absolute path to model_spec.json}"
output="${3:?New or matching output directory}"
case "$mode" in
  smoke)
    args=(--tasks CloseBlenderLid,CoffeeSetupMug --diagnostic-episodes 0,1
          --diagnostic-max-replans 2 --gpu-ids 0 --egl-device-ids "${SMOKE_EGL_DEVICE_ID:-0}" --n-envs 4)
    ;;
  full)
    args=(--all-tasks --gpu-ids "${EVAL_GPU_IDS:-0,1,2,3}"
          --egl-device-ids "${EVAL_EGL_DEVICE_IDS:-0,1,2,3}" --n-envs "${EVAL_ENVS:-16}")
    ;;
  *) exit 2 ;;
esac
if [[ $# == 4 && "$4" == --dry-run ]]; then
    args+=(--dry-run)
elif [[ $# != 3 ]]; then
    exit 2
fi
exec "$POLICY_PY" -B scripts/evaluate_parallel.py --home "$ROBOT_EXPERIMENTS_HOME" \
  --sim-python "$SIM_PY" --model-spec "$spec" --output "$output" --tasks-per-gpu 2 \
  --rgb-schedule final --initial-rgb deferred --timeout 172800 "${args[@]}"
