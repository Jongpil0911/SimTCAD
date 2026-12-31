#!/usr/bin/env bash
# Create/refresh a virtual environment and run the full pytest suite in parallel.
# Works with uv-created virtual environments that do not contain pip.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
  elif [[ -x "$HOME/.local/bin/uv" ]]; then
    echo "$HOME/.local/bin/uv"
  fi
}

UV_BIN="$(find_uv || true)"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[run_full_tests] Creating virtual environment at $VENV_DIR"
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" venv "$VENV_DIR"
  elif "$PYTHON_BIN" -m venv "$VENV_DIR" 2>/dev/null; then
    :
  elif "$PYTHON_BIN" -m virtualenv "$VENV_DIR"; then
    :
  else
    echo "[run_full_tests] Cannot create a virtual environment (need uv, python venv, or virtualenv)" >&2
    exit 1
  fi
fi

install() {
  # install <packages...>
  if "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
    "$VENV_DIR/bin/python" -m pip install "$@" >/dev/null
  elif [[ -n "$UV_BIN" ]]; then
    VIRTUAL_ENV="$VENV_DIR" "$UV_BIN" pip install "$@" >/dev/null
  else
    echo "[run_full_tests] Neither pip in $VENV_DIR nor uv is available to install packages" >&2
    exit 1
  fi
}

install -e ".[dev]" pytest-xdist

# Prevent BLAS/OpenMP oversubscription across xdist worker processes.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

echo "[run_full_tests] Running full pytest suite with -n auto"
exec "$VENV_DIR/bin/pytest" -n auto "$@"
