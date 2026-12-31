#!/usr/bin/env bash
# SimTCAD multi-language build & verification script (Rust + C ABI + Python + TypeScript)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/.cargo/bin:$PATH"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MATURIN="${MATURIN:-$ROOT/.venv/bin/maturin}"

echo "=== [1/6] Build Rust workspace (simtcad-core, simtcad-capi) ==="
cargo build -p simtcad-core -p simtcad-capi --release
cargo test -p simtcad-core --release

echo "=== [2/6] Generate C ABI header (include/simtcad.h) ==="
if command -v cbindgen >/dev/null 2>&1; then
  mkdir -p include
  cbindgen --config crates/simtcad-capi/cbindgen.toml --crate simtcad-capi --output include/simtcad.h
else
  echo "cbindgen not found; using committed include/simtcad.h"
fi

echo "=== [3/6] Build & run C example (examples/c/diode.c) ==="
CC="${CC:-cc}"
$CC -O2 -Wall -Wextra -std=c99 -Iinclude -o examples/c/diode examples/c/diode.c   -Ltarget/release -Wl,-rpath,"$ROOT/target/release" -lsimtcad -lm -lpthread -ldl
./examples/c/diode | head -n 10

echo "=== [4/6] Build PyO3 Python extension (simtcad._core) ==="
if [ -x "$MATURIN" ]; then
  VIRTUAL_ENV="$ROOT/.venv" "$MATURIN" develop --release
else
  echo "maturin not found at $MATURIN; skipping Python extension build"
fi

echo "=== [5/6] Build TypeScript Web UI (web/) ==="
if command -v npm >/dev/null 2>&1; then
  (cd web && [ -d node_modules ] || npm install --no-audit --no-fund)
  (cd web && npm run build)
else
  echo "npm not found; skipping web UI build"
fi

echo "=== [6/6] Run Python test suite (pytest -q) ==="
if [ -x "$PYTHON" ]; then
  "$PYTHON" -m pytest -q
else
  pytest -q
fi

echo "=== All SimTCAD build & test stages completed ==="
