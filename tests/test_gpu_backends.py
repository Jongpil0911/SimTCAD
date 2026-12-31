"""Offline GPU backend tests: emulate CuPy on CPU and verify graceful skipping."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spl

from simtcad.device import linsolve as ls


ROOT = Path(__file__).resolve().parents[1]


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_scaling_gpu_test", ROOT / "scripts" / "bench_scaling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mock_gpu(monkeypatch):
    cp = types.ModuleType("cupy")
    cp.ndarray = np.ndarray
    cp.asarray = np.asarray
    cp.asnumpy = np.asarray
    cp.float64 = np.float64
    cp.abs = np.abs
    cp.where = np.where
    cp.isfinite = np.isfinite
    sync = []
    runtime = types.SimpleNamespace(
        getDeviceCount=lambda: 1, getDevice=lambda: 0,
        getDeviceProperties=lambda i: {"name": b"Mock CUDA GPU"},
    )
    cp.cuda = types.SimpleNamespace(
        runtime=runtime,
        get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: sync.append(True)),
    )

    cs = types.ModuleType("cupyx.scipy.sparse")
    cs.csr_matrix = lambda data, shape: sparse.csr_matrix(data, shape=shape)
    csl = types.ModuleType("cupyx.scipy.sparse.linalg")
    calls = []

    def spsolve(A, b):
        calls.append("spsolve")
        return spl.spsolve(A.tocsc(), b)

    def gmres(A, b, x0=None, *, rtol=1e-5, atol=0.0, restart=None, maxiter=None, M=None):
        calls.append("gmres")
        return spl.gmres(A, b, x0=x0, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter, M=M)

    def cg(A, b, x0=None, *, rtol=1e-5, atol=0.0, maxiter=None, M=None):
        calls.append("cg")
        return spl.cg(A, b, x0=x0, rtol=rtol, atol=atol, maxiter=maxiter, M=M)

    def spilu(A, **kwargs):
        calls.append("spilu")
        return spl.spilu(A.tocsc(), drop_tol=kwargs["drop_tol"], fill_factor=kwargs["fill_factor"])

    csl.spsolve, csl.gmres, csl.cg, csl.spilu = spsolve, gmres, cg, spilu
    csl.LinearOperator = spl.LinearOperator

    modules = {
        "cupy": cp,
        "cupyx": types.ModuleType("cupyx"),
        "cupyx.cusolver": types.ModuleType("cupyx.cusolver"),
        "cupyx.scipy": types.ModuleType("cupyx.scipy"),
        "cupyx.scipy.sparse": cs,
        "cupyx.scipy.sparse.linalg": csl,
    }
    modules["cupyx.cusolver"].check_availability = lambda name: True
    nv = types.ModuleType("nvmath")
    nvs = types.ModuleType("nvmath.sparse")
    adv = types.ModuleType("nvmath.sparse.advanced")

    def direct_solver(A, b):
        calls.append("cudss")
        assert b.ndim == 2
        return spl.spsolve(A.tocsc(), b[:, 0])[:, None]

    adv.direct_solver = direct_solver
    modules.update({"nvmath": nv, "nvmath.sparse": nvs, "nvmath.sparse.advanced": adv})
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(modules[parent], child, mod)
    monkeypatch.setattr(ls, "_find", lambda name: name in ("cupy", "nvmath"))
    monkeypatch.setattr(ls.ctypes.util, "find_library", lambda name: "libcudss.so" if name == "cudss" else None)
    monkeypatch.setattr(ls, "_GPU_AVAILABILITY", {})
    return types.SimpleNamespace(cp=cp, csl=csl, calls=calls, sync=sync)


@pytest.mark.parametrize("backend", ls.GPU_BACKENDS)
def test_gpu_backends_solve_emulated(mock_gpu, backend):
    A = sparse.csr_matrix(np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]))
    if backend != "cupy_cg":
        A = A.tolil()
        A[0, 2] = 0.5
        A = A.tocsr()
    expected = np.array([1.0, -2.0, 3.0])
    got = ls.solve_linear(A, A @ expected, backend)
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)
    assert mock_gpu.sync
    ok, detail = ls.backend_available(backend)
    assert ok and "Mock CUDA GPU" in detail


def test_gpu_ilu_fallback_zero_rhs_and_failures(mock_gpu):
    A = sparse.eye(3, format="csr") * 2.0

    def broken(*args, **kwargs):
        raise RuntimeError("ILU breakdown")

    mock_gpu.csl.spilu = broken
    with pytest.warns(RuntimeWarning, match="Jacobi"):
        got = ls.solve_linear(A, np.ones(3), "cupy_gmres_ilu")
    np.testing.assert_allclose(got, np.full(3, 0.5))
    np.testing.assert_array_equal(ls.solve_linear(A, np.zeros(3), "cupy_gmres_jacobi"), np.zeros(3))

    mock_gpu.csl.spsolve = lambda A, b: np.full(3, np.nan)
    with pytest.raises(ls.LinearSolverError, match="failed"):
        ls.solve_linear(A, np.ones(3), "cupy_spsolve")

    nonsym = sparse.csr_matrix(np.array([[2.0, 1.0], [0.0, 2.0]]))
    with pytest.raises(ls.LinearSolverError, match="symmetric positive definite"):
        ls.solve_linear(nonsym, np.ones(2), "cupy_cg")


def test_gpu_legacy_cupy_tolerance(mock_gpu):
    def old_gmres(A, b, x0=None, tol=1e-5, restart=None, maxiter=None, M=None):
        return spl.gmres(A, b, rtol=tol, atol=0.0, restart=restart, maxiter=maxiter, M=M)

    mock_gpu.csl.gmres = old_gmres
    A = sparse.eye(2, format="csr") * 3
    np.testing.assert_allclose(ls.solve_linear(A, np.array([3.0, 6.0]), "cupy_gmres_jacobi"), [1.0, 2.0])


@pytest.mark.parametrize("reason", ["missing", "no_device"])
def test_gpu_unavailable_is_skipped(mock_gpu, monkeypatch, tmp_path, capsys, reason):
    if reason == "missing":
        monkeypatch.setattr(ls, "_find", lambda name: False)
    else:
        mock_gpu.cp.cuda.runtime.getDeviceCount = lambda: 0
    for backend in ls.GPU_BACKENDS:
        ok, detail = ls.backend_available(backend)
        assert not ok
        assert "unavailable" in detail and ".[gpu,cudss]" in detail
        with pytest.raises(ls.LinearSolverError, match="unavailable"):
            ls.solve_linear(sparse.eye(2), np.ones(2), backend)

    bench = load_bench()
    # The benchmark imports the same module unless ROOT puts another checkout first.
    import simtcad.device.linsolve as imported

    monkeypatch.setattr(imported, "backend_available", ls.backend_available)
    monkeypatch.setattr(ls, "configure_cpu_threads", lambda n: {})
    monkeypatch.setattr(bench, "gpu_info", lambda: {"available": False, "devices": []})
    monkeypatch.setattr(sys, "argv", [
        "bench_scaling.py", "--sizes", "500", "--devices", "diode", "--skip-devsim",
        "--backends", "gpu,cupy_cg", "--out-dir", str(tmp_path),
    ])
    monkeypatch.setattr(bench, "make_plots", lambda rows, prefix: [])
    assert bench.main() == 0
    import json

    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert [r["backend"] for r in data["rows"]] == [
        "cupy_spsolve", "cupy_gmres_ilu", "cupy_gmres_jacobi", "cudss", "cupy_cg"
    ]
    assert all(r["status"] == "skipped" for r in data["rows"])
    assert "skipped" in capsys.readouterr().out


def test_nvidia_smi_metadata_and_thread_configuration(monkeypatch):
    bench = load_bench()
    import os

    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        returncode=0, stdout="0, NVIDIA Test GPU, 24576, 555.1" + chr(10), stderr=""))
    info = bench.gpu_info()
    assert info["available"]
    assert info["devices"][0]["name"] == "NVIDIA Test GPU"

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(bench.subprocess, "run", missing)
    assert bench.gpu_info()["available"] is False

    for key in bench.THREAD_VARS + ("MKL_DYNAMIC", "SIMTCAD_CPU_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    ls.configure_cpu_threads(3)
    assert all(os.environ[k] == "3" for k in bench.THREAD_VARS)
    with pytest.raises(ValueError):
        ls.configure_cpu_threads(0)
