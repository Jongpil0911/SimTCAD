#!/usr/bin/env bash
# Sequential CPU single-thread, CPU multithread, and GPU comparison.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CAMPAIGN="${CAMPAIGN:-results/bench/compare_$(date +%Y%m%d_%H%M)}"
SIZES="${SIZES:-500,1000,2000,5000,10000,20000,50000,100000,200000}"
MULTI_THREADS="${MULTI_THREADS:-4}"
DEVICES="${DEVICES:-diode,mosfet}"
TIMEOUT="${TIMEOUT:-3600}"
PYTHON="${PYTHON:-.venv/bin/python}"
mkdir -p "$CAMPAIGN"
echo "[compare] campaign=$CAMPAIGN"
status=0

run_phase() {
  local phase="$1" threads="$2" backends="$3"
  shift 3
  echo "[compare] starting $phase (threads=$threads)"
  export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
  export NUMEXPR_NUM_THREADS="$threads" VECLIB_MAXIMUM_THREADS="$threads"
  nice -n 10 "$PYTHON" scripts/bench_scaling.py \
    --sizes "$SIZES" --max-nodes 1000000 --devices "$DEVICES" \
    --threads "$threads" --timeout "$TIMEOUT" --parallel-sweeps 1 \
    --backends "$backends" --out-dir "$CAMPAIGN/$phase" --tag "$phase" "$@" \
    2>&1 | tee "$CAMPAIGN/$phase.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "[compare] phase $phase exited with status $rc"
    status=1
  fi
}

run_phase cpu1 1 superlu,umfpack,pardiso,gmres_ilu,bicgstab_ilu
run_phase cpu_multi "$MULTI_THREADS" superlu,umfpack,pardiso,gmres_ilu,bicgstab_ilu
if nvidia-smi >/dev/null 2>&1; then
  run_phase gpu 1 cupy_spsolve,cupy_gmres_ilu,cupy_gmres_jacobi,cudss --skip-devsim
else
  echo "[compare] nvidia-smi unavailable; skipping GPU phase"
fi
echo "[compare] finished campaign=$CAMPAIGN status=$status"
exit "$status"
