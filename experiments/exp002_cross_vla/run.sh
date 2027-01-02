#!/usr/bin/env bash
# One real-data cross-VLA smoke. Run from a dedicated Python environment.
set -euo pipefail
case "${1:-}" in alpha|groot) arm=$1 ;; *) echo 'usage: bash run.sh alpha|groot' >&2; exit 2;; esac
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
q=$repo/runtimes/query_fixed
lib=$q/playground/Code/openpi_robocasa365
: "${CROSS_HOME:?Set CROSS_HOME to the directory containing panel.json, original/, teacher/ and model folders}"
PY=$(command -v "${PY:-python}")
PY=$("$PY" -c 'import sys; print(sys.executable)')
# Never import the pi0.5 Transformers overlay into a Qwen or Eagle process.
export PYTHONPATH="$src:$src/vendor/alpha:$lib/src:$lib/packages/openpi-client/src:$q/starVLA/dataloader/gr00t_lerobot${CROSS_EXTRA_PATH:+:$CROSS_EXTRA_PATH}"
if [[ "$arm" == groot ]]; then
    : "${GROOT_SRC:?Set GROOT_SRC to the RoboCasa Isaac-GR00T checkout}"
    test -f "$GROOT_SRC/gr00t/model/policy.py"
    export PYTHONPATH="$(cd "$GROOT_SRC" && pwd):$PYTHONPATH"
fi
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$CROSS_HOME"
test -f panel.json && test -f teacher/model.safetensors && test -f "$arm/config.json" || {
    echo 'Check panel.json, teacher/model.safetensors and student files in CROSS_HOME' >&2; exit 1; }
export CROSS_RESULTS="${CROSS_RESULTS:-$PWD/results}"
mkdir -p "$CROSS_RESULTS"
# A failed retry must not appear to be an accepted previous run.
if [[ -e "$CROSS_RESULTS/${arm}_smoke.json" ]]; then
    echo 'Select a new CROSS_RESULTS directory for a new run.' >&2; exit 1
fi
"$PY" -B -u "$src/smoke.py" "$arm" 2>&1 | tee "$CROSS_RESULTS/${arm}.log"
