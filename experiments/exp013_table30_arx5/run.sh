#!/usr/bin/env bash
# Single-process JAX. Scheduler resource selection belongs to the target cluster.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
: "${E:?set E to an absolute, persistent EXP-013 directory}"
[[ "$E" = /* ]] || { echo "E must be absolute" >&2; exit 2; }
py="${PYTHON:-python}"
mode="${1:?base, appearance, change or both}"
stage="${2:?gate, gate-resume, train or resume}"
shift 2
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$E/assets}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "$py" "$here/launch.py" "$mode" "$stage" --root "$E" \
  --base "${BASE:?set BASE to pi05_base/params}" --gpus "${N:-8}" --workers "${WORKERS:-8}" \
  --cache "${CACHE:-$E/cache}" --run "${RUN:-arx7-s42}" "$@"
