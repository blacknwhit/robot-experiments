#!/usr/bin/env bash
# One invocation per training arm or per single-GPU shard. Never allocates resources.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
usage() {
  echo "Use bash experiments/exp014_codec_pair/run.sh <stage> [args]" >&2
  echo "Smoke: smoke-data | smoke-train U|C | smoke-check | smoke-eval" >&2
  echo "Full:  plan | replay INDEX COUNT | seal | train U|C | check | eval INDEX COUNT | report" >&2
  exit 2
}
[[ $# -gt 0 ]] || usage
stage=$1
shift
case "$stage" in
  smoke-data|smoke-check|smoke-eval|plan|seal|check|report) [[ $# == 0 ]] || usage ;;
  smoke-train|train) [[ $# == 1 && "$1" =~ ^[UC]$ ]] || usage ;;
  replay|eval) [[ $# == 2 && "$1" =~ ^[0-9]+$ && "$2" =~ ^[1-9][0-9]*$ ]] || usage ;;
  *) usage ;;
esac
H=${ROBOT_EXPERIMENTS_HOME:?set ROBOT_EXPERIMENTS_HOME}
E=${ROBOT_EXPERIMENTS_RUN_ROOT:?set ROBOT_EXPERIMENTS_RUN_ROOT}
P=${POLICY_PY:?set POLICY_PY}
S=${SIM_PY:-}
R=${EXP014_SOURCE:-"$H/source"}
G=${EXP014_SMOKE_GPUS:-4}
[[ "$G" =~ ^[124]$ && "$H" == /* && "$E" == /* && "$E" != / && "$P" == /* && -x "$P" ]] || usage
case "$stage" in
  smoke-data|replay|smoke-eval|eval)
    [[ "$S" == /* && -x "$S" ]] || usage
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    : "${MUJOCO_EGL_DEVICE_ID:?select the EGL device allocated to this worker}"
    ;;
esac
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42
unset PYTHONOPTIMIZE EXP014_EVAL PAIR_AUDIT_CHILD
M=experiments.exp014_codec_pair
CACHE="$E/full"
if [[ "$stage" == smoke-* ]]; then
  CACHE="$E/smoke"
fi
policy() { "$P" -Bu -m "$M.$1" "${@:2}"; }
render() {
  local -a extra=()
  if [[ -n ${EXP014_SIM_PRELOAD:-} ]]; then
    extra+=("LD_PRELOAD=$EXP014_SIM_PRELOAD")
  fi
  env "${extra[@]}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH="${EXP014_SIM_PATH:-}" "$S" -Bu -m "$M.replay" --cache "$CACHE" --source "$R" "$@"
}
case "$stage" in
  smoke-data|plan)
    flags=()
    if [[ "$stage" == smoke-data ]]; then flags+=(--smoke); fi
    policy plan --cache "$CACHE" --data "$H/data/robocasa365" "${flags[@]}"
    policy source --cache "$CACHE" --source "$R"
    if [[ "$stage" == smoke-data ]]; then
      policy reference --cache "$CACHE" --data "$H/data/robocasa365"
      if [[ ! -f "$CACHE/PAIRED.json" ]]; then render; fi
      policy replay --cache "$CACHE" --seal
      policy audit --cache "$CACHE" --inputs-only
    fi
    ;;
  replay)
    render --worker "$1" --workers "$2"
    ;;
  seal)
    policy replay --cache "$CACHE" --seal
    policy audit --cache "$CACHE" --inputs-only
    ;;
  smoke-train|train)
    common=(--home "$H" --runs "$E/runs" --cache "$CACHE" --arm "$1")
    if [[ "$stage" == smoke-train ]]; then
      common+=(--gpus "$G" --smoke)
      policy train "${common[@]}"
      policy train "${common[@]}" --cold
    else
      policy train "${common[@]}" --gpus 4
    fi
    ;;
  smoke-check)
    policy audit --runs "$E/runs" --smoke --gpus "$G"
    ;;
  check)
    policy audit --runs "$E/runs" --gpus 4
    ;;
  smoke-eval|eval)
    : "${CUDA_VISIBLE_DEVICES:?give this worker exactly one visible GPU}"
    common=(--sim-python "$S" --sim-path "${EXP014_SIM_PATH:-}" --runs "$E/runs")
    if [[ "$stage" == smoke-eval ]]; then
      policy evaluate "${common[@]}" --gpus "$G" --smoke --out "$E/smoke-eval-$G"
    else
      policy evaluate "${common[@]}" --gpus 4 --worker "$1" --workers "$2" --out "$E/eval"
    fi
    ;;
  report)
    policy panel "$E/eval"
    ;;
esac
