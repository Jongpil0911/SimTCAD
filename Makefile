.PHONY: all rust header c-example python web test bench serve clean

PYTHON ?= .venv/bin/python
MATURIN ?= .venv/bin/maturin
CC ?= cc

all: rust header c-example python web

rust:
	cargo build -p simtcad-core -p simtcad-capi --release

header:
	mkdir -p include
	cbindgen --config crates/simtcad-capi/cbindgen.toml --crate simtcad-capi --output include/simtcad.h

c-example: rust header
	$(CC) -O2 -Wall -Wextra -std=c99 -Iinclude -o examples/c/diode examples/c/diode.c 		-Ltarget/release -Wl,-rpath,$(abspath target/release) -lsimtcad -lm -lpthread -ldl
	./examples/c/diode

python:
	VIRTUAL_ENV=$(abspath .venv) $(MATURIN) develop --release

web:
	cd web && npm install --no-audit --no-fund && npm run build

test:
	cargo test -p simtcad-core --release
	$(PYTHON) -m pytest -q

bench:
	$(PYTHON) scripts/bench_rust_vs_python.py --sizes 5000,20000 --mt-threads 8

serve:
	$(PYTHON) -m simtcad.cli serve --host 127.0.0.1 --port 8000

clean:
	cargo clean
	rm -f examples/c/diode src/simtcad/_core*.so src/simtcad/_core*.pyd
	rm -rf web/dist
