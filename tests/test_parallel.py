"""Tests for parallel parameter sweeps and failure reporting."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from simtcad.flow import FlowRunner, run_deck_file
from simtcad.parallel import ParallelFailure, ParallelRunError, run_curves, run_parallel


def _delayed_square(x):
    time.sleep(0.05 * (3 - x) if x < 3 else 0.0)
    return x * x


def _worker_info(x):
    import ctypes

    blas = []
    maps = Path("/proc/self/maps")
    if maps.is_file():
        libs = set()
        for line in maps.read_text().splitlines():
            fields = line.split(None, 5)
            if len(fields) == 6 and "openblas" in Path(fields[5]).name.lower():
                libs.add(fields[5])
        for path in libs:
            lib = ctypes.CDLL(path)
            for name in (
                "scipy_openblas_get_num_threads64_",
                "scipy_openblas_get_num_threads",
                "openblas_get_num_threads64_",
                "openblas_get_num_threads",
            ):
                fn = getattr(lib, name, None)
                if fn is not None:
                    blas.append(int(fn()))
                    break
    keys = (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS",
    )
    return {
        "pid": os.getpid(),
        "env": {k: os.environ.get(k) for k in keys},
        "blas": blas,
        "module": str(Path(sys.modules["simtcad"].__file__).resolve()),
    }


def _occasionally_fail(x):
    if x == 1:
        raise ValueError("intentional worker failure")
    return x + 10


def _crash(x):
    if x == 1:
        time.sleep(0.2)
        os._exit(3)
    time.sleep(0.4)
    return x


def _deck(tmp_path: Path, kind: str = "diode", parallel: str = "", fail: bool = False) -> Path:
    if kind == "diode":
        text = """[project]
name = "diode"
[device]
type = "pn_diode"
nx_half = 12
ny = 2
[solve]
terminal = "anode"
start = 0.0
stop = 0.5
steps = 4
[sweep]
Na = [1.0e16, 2.0e16, 4.0e16]
"""
    else:
        text = """[project]
name = "mosfet"
[device]
type = "mosfet"
workfunction_shift = -0.56
nx_sd = 3
nx_ch = 6
ny_si_surf = 4
ny_si_bulk = 3
ny_ox = 2
[solve]
terminal = "gate"
start = 0.0
stop = 1.0
steps = 3
fixed_biases = { drain = 0.05 }
[sweep]
t_ox_nm = [10.0, 15.0]
"""
    if fail:
        text = text.replace("Na = [1.0e16, 2.0e16, 4.0e16]", "Na = [1.0e16, 'invalid', 4.0e16]")
    path = tmp_path / f"{kind}.toml"
    path.write_text(text + parallel, encoding="utf-8")
    return path


def _assert_equal(serial, parallel):
    assert [n.node_id for n in serial.nodes] == [n.node_id for n in parallel.nodes]
    for a, b in zip(serial.nodes, parallel.nodes):
        assert a.params == b.params
        assert a.converged == b.converged
        np.testing.assert_allclose(a.bias_values, b.bias_values, rtol=1e-12, atol=0)
        assert a.currents.keys() == b.currents.keys()
        for key in a.currents:
            np.testing.assert_allclose(b.currents[key], a.currents[key], rtol=1e-12, atol=0)
        assert a.metrics.keys() == b.metrics.keys()
        for key in a.metrics:
            np.testing.assert_allclose(b.metrics[key], a.metrics[key], rtol=1e-12, atol=0, equal_nan=True)
        if a.last_state is not None:
            for key in ("psi", "n", "p"):
                np.testing.assert_allclose(
                    getattr(b.last_state, key), getattr(a.last_state, key), rtol=1e-12, atol=0
                )


@pytest.mark.parametrize("kind", ["diode", "mosfet"])
def test_parallel_flow_matches_serial(tmp_path, kind):
    deck = _deck(tmp_path, kind)
    serial = run_deck_file(deck, output_root=tmp_path / "serial")
    parallel = run_deck_file(deck, output_root=tmp_path / "parallel", jobs=2)
    assert not parallel.failures
    assert all(n.converged for n in parallel.nodes)
    _assert_equal(serial, parallel)
    manifest = json.loads(Path(parallel.manifest_path).read_text())
    assert [n["node_id"] for n in manifest["nodes"]] == [n.node_id for n in serial.nodes]
    assert "failures" not in manifest
    for n in parallel.nodes:
        assert Path(n.csv_path).is_file()


def test_default_and_single_job_remain_in_process(tmp_path, monkeypatch):
    deck = _deck(tmp_path)
    calls = []
    original = FlowRunner._execute_single

    def record(self, node_id, *args):
        calls.append((node_id, os.getpid()))
        return original(self, node_id, *args)

    def no_pool(*args, **kwargs):
        raise AssertionError("serial execution must not start a process pool")

    monkeypatch.setattr(FlowRunner, "_execute_single", record)
    monkeypatch.setattr("simtcad.parallel.ProcessPoolExecutor", no_pool)
    before = dict(os.environ)
    first = run_deck_file(deck, output_root=tmp_path / "default")
    second = run_deck_file(deck, output_root=tmp_path / "one", jobs=1)
    assert calls == [(n, os.getpid()) for n in ("n000", "n001", "n002")] * 2
    assert dict(os.environ) == before
    _assert_equal(first, second)

    def fail(*args):
        raise ValueError("serial failure")

    monkeypatch.setattr(FlowRunner, "_execute_single", fail)
    with pytest.raises(ValueError, match="serial failure"):
        run_deck_file(deck, output_root=tmp_path / "fail")


def test_ordering_and_thread_limits():
    before = dict(os.environ)
    assert run_parallel(_delayed_square, [0, 1, 2, 3], jobs=2) == [0, 1, 4, 9]
    info = run_parallel(_worker_info, range(2), jobs=2)
    for item in info:
        assert item["pid"] != os.getpid()
        assert set(item["env"].values()) == {"1"}
        assert all(n == 1 for n in item["blas"])
        assert item["module"].startswith(str(Path(__file__).resolve().parents[1] / "src"))
    custom = run_parallel(_worker_info, [0], jobs=2, threads_per_worker=2)[0]
    assert set(custom["env"].values()) == {"2"}
    assert dict(os.environ) == before
    assert run_parallel(_delayed_square, [], jobs=2) == []


def test_flow_failure_is_recorded_and_other_nodes_continue(tmp_path):
    deck = _deck(tmp_path, fail=True)
    with pytest.warns(RuntimeWarning, match="n001 failed"):
        result = run_deck_file(deck, output_root=tmp_path / "out", jobs=2)
    assert [n.node_id for n in result.nodes] == ["n000", "n002"]
    assert [f["node_id"] for f in result.failures] == ["n001"]
    manifest = json.loads(Path(result.manifest_path).read_text())
    assert manifest["failures"][0]["node_id"] == "n001"
    assert manifest["failures"][0]["params"] == {"Na": "invalid"}
    assert manifest["failures"][0]["error"]


def test_api_errors_and_worker_crash():
    with pytest.raises(ParallelRunError) as exc:
        run_parallel(_occasionally_fail, [0, 1, 2], jobs=2)
    assert exc.value.results[0] == 10
    assert exc.value.results[2] == 12
    assert exc.value.failures[0].error_type == "ValueError"

    collected = run_parallel(_occasionally_fail, [0, 1, 2], jobs=1, return_errors=True)
    assert isinstance(collected[1], ParallelFailure)

    crashed = run_parallel(_crash, [0, 1, 2], jobs=2, return_errors=True)
    assert crashed[0] == 0
    assert isinstance(crashed[1], ParallelFailure)
    assert crashed[1].error_type == "WorkerCrashError"
    assert crashed[2] == 2


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_jobs(bad):
    with pytest.raises(ValueError, match="jobs"):
        run_parallel(abs, [1], jobs=bad)


def test_multiple_curves(tmp_path):
    kwargs = dict(
        device_type="mosfet",
        curves=[{"fixed_biases": {"drain": vd}} for vd in (0.05, 0.1)],
        device=dict(workfunction_shift=-0.56, nx_sd=3, nx_ch=6,
                    ny_si_surf=4, ny_si_bulk=3, ny_ox=2),
        solve=dict(terminal="gate", start=0.0, stop=1.0, steps=3),
    )
    serial = run_curves(output_root=tmp_path / "serial", **kwargs)
    parallel = run_curves(output_root=tmp_path / "parallel", jobs=2, **kwargs)
    _assert_equal(serial, parallel)
    assert [n.settings["solve"]["fixed_biases"]["drain"] for n in parallel.nodes] == [0.05, 0.1]


def _cli(deck, output, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    return subprocess.run(
        [sys.executable, "-m", "simtcad.cli", "run", str(deck), "-o", str(output), *args],
        capture_output=True, text=True, env=env, timeout=120,
    )


def test_cli_and_toml_options(tmp_path):
    deck = _deck(tmp_path, parallel="[parallel]\njobs = 2\nthreads_per_worker = 1\n")
    proc = _cli(deck, tmp_path / "toml")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["nodes"] == 3

    proc = _cli(deck, tmp_path / "override", "--jobs", "1")
    assert proc.returncode == 0, proc.stderr

    proc = _cli(deck, tmp_path / "invalid", "--jobs", "0")
    assert proc.returncode == 2

    failing = _deck(tmp_path, fail=True)
    proc = _cli(failing, tmp_path / "fail", "--jobs", "2")
    assert proc.returncode == 1, proc.stderr
    assert json.loads(proc.stdout)["failures"][0]["node_id"] == "n001"
