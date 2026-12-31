"""Regression tests for optional UMFPACK libraries and incomplete LaTeX installations."""

import importlib.util
import os
from pathlib import Path
import shutil

import matplotlib
from matplotlib.figure import Figure
import numpy as np
import pytest
from scipy import sparse

from simtcad.device import linsolve as ls
from simtcad.viz import plotter


@pytest.fixture
def reset_umfpack(monkeypatch):
    monkeypatch.setattr(ls, "_umf_selected", None)
    monkeypatch.setattr(ls, "_umf_lib", None)


def test_unavailable_umfpack_skips(reset_umfpack, monkeypatch):
    monkeypatch.setattr(ls, "_umfpack_candidates", lambda: ["libsimtcad-missing-umfpack.so"])
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "scikits.umfpack":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(ls.importlib.util, "find_spec", find_spec)
    ok, detail = ls.backend_available("umfpack")
    assert not ok
    assert "unavailable" in detail
    with pytest.raises(ls.LinearSolverError):
        ls.solve_linear(sparse.eye(2, format="csc"), np.ones(2), backend="umfpack")


def test_umfpack_prefers_scikit(reset_umfpack, monkeypatch, tmp_path):
    # A standalone stand-in module exercises the actual import in the verification subprocess.
    package = tmp_path / "scikits"
    module = package / "umfpack"
    module.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (module / "__init__.py").write_text(
        "import numpy as np\n"
        "from scipy.sparse.linalg import spsolve as _solve\n"
        "def spsolve(A, b):\n"
        "    return np.asarray(_solve(A, b))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    import sys

    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "scikits" or k.startswith("scikits.")}
    try:
        importlib.invalidate_caches()
        monkeypatch.setattr(ls, "_bind_umfpack_ctypes", lambda *a: pytest.fail("ctypes must not be preferred"))
        monkeypatch.setattr(ls, "_umfpack_candidates", lambda: ["libsimtcad-missing-umfpack.so"])
        assert ls.umfpack_source() == "scikit-umfpack"
        A = sparse.csc_matrix([[2.0, 0.0], [0.0, 4.0]])
        np.testing.assert_allclose(ls.solve_linear(A, np.array([2.0, 8.0]), backend="umfpack"), [1.0, 2.0])
    finally:
        for k in list(sys.modules):
            if k == "scikits" or k.startswith("scikits."):
                del sys.modules[k]
        sys.modules.update(saved)
        importlib.invalidate_caches()


@pytest.mark.skipif(shutil.which("cc") is None or os.name != "posix", reason="requires a POSIX C compiler")
@pytest.mark.parametrize("failure", ["missing_symbols", "unknown_version", "crash"])
def test_incompatible_ctypes_libraries_are_isolated(tmp_path, failure):
    import subprocess

    if failure == "missing_symbols":
        body = "int umfpack_di_symbolic(void) { return 0; }\n"
    elif failure == "unknown_version":
        body = """
int umfpack_dl_symbolic(void) { return 0; }
int umfpack_dl_numeric(void) { return 0; }
int umfpack_dl_solve(void) { return 0; }
int umfpack_dl_free_symbolic(void) { return 0; }
int umfpack_dl_free_numeric(void) { return 0; }
void umfpack_version(int *v) { v[0] = 99; v[1] = 0; v[2] = 0; }
"""
    else:
        body = """
#include <stdlib.h>
int umfpack_dl_symbolic(void) { abort(); return 0; }
int umfpack_dl_numeric(void) { return 0; }
int umfpack_dl_solve(void) { return 0; }
int umfpack_dl_free_symbolic(void) { return 0; }
int umfpack_dl_free_numeric(void) { return 0; }
void umfpack_version(int *v) { v[0] = 6; v[1] = 0; v[2] = 0; }
"""
    source = tmp_path / "fake.c"
    library = tmp_path / "fake.so"
    source.write_text(body)
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(library)], check=True, capture_output=True)

    candidates = [("ctypes", str(library))]
    candidates += [("ctypes", c) for c in ls._umfpack_candidates()]
    selected, errors = ls._run_umf_probes(candidates)
    # _run_umf_probes stores the successful library; restore global state afterwards.
    assert errors and str(library) in errors[0]
    if failure == "crash":
        assert "verification process exited" in errors[0]
    if selected is not None:
        assert selected["ok"]
        assert selected["path"] != str(library)


@pytest.fixture(autouse=True)
def restore_solver_library():
    previous = ls._umf_lib
    yield
    ls._umf_lib = previous


@pytest.mark.parametrize("latex", ["missing", "broken", "working"])
def test_latex_style_is_checked_once(monkeypatch, tmp_path, latex):
    monkeypatch.setenv("SIMTCAD_USE_LATEX", "1")  # LaTeX rendering is opt-in
    monkeypatch.setattr(plotter, "_latex_available", None)
    real_which = shutil.which
    monkeypatch.setattr(plotter.shutil, "which", lambda name, *a, **kw: (
        (None if latex == "missing" else "/fake/latex") if name == "latex" else real_which(name, *a, **kw)
    ))
    original = Figure.savefig
    probes = []

    def savefig(self, *args, **kwargs):
        if matplotlib.rcParams["text.usetex"]:
            probes.append(1)
            if latex == "broken":
                raise RuntimeError("Missing cm-super package, required by Matplotlib.")
            if latex == "working":
                # Simulate a working TeX installation without requiring one.
                return None
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", savefig)
    with matplotlib.rc_context():
        first = plotter.apply_ieee_style()
        second = plotter.apply_ieee_style()
        expected = ["science", "ieee"] if latex == "working" else ["science", "ieee", "no-latex"]
        assert first == second == expected
        assert matplotlib.rcParams["text.usetex"] == (latex == "working")
        assert len(probes) == (0 if latex == "missing" else 1)


def test_all_plot_paths_fall_back_without_cm_super(monkeypatch, tmp_path):
    from simtcad.report import figures, generate

    bench_path = Path(__file__).resolve().parents[1] / "scripts" / "bench_scaling.py"
    spec = importlib.util.spec_from_file_location("bench_scaling_portability", bench_path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    monkeypatch.setenv("SIMTCAD_USE_LATEX", "1")  # exercise the opt-in LaTeX probe and fallback
    monkeypatch.setattr(plotter, "_latex_available", None)
    real_which = shutil.which
    monkeypatch.setattr(plotter.shutil, "which", lambda name, *a, **kw: (
        "/fake/latex" if name == "latex" else real_which(name, *a, **kw)
    ))
    from matplotlib import texmanager

    calls = []

    def missing(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("Missing cm-super package, required by Matplotlib.")

    monkeypatch.setattr(texmanager.TexManager, "make_dvi", classmethod(missing))

    with matplotlib.rc_context():
        x = np.linspace(0.0, 1.0, 5)
        y = np.linspace(1e-6, 1e-3, 5)
        p1 = plotter.plot_diode_validation(x, y, y, y, tmp_path / "validation.png")
        p2 = figures.save_png(
            {"name": "report", "kind": "bench", "title": "Report", "series": {"a": [[100, 1.0], [200, 2.0]]}},
            tmp_path,
        )
        p3 = bench.make_plots(
            [{"device": "diode", "backend": backend, "nodes": 100, "status": "ok",
              "wall_time_s": 1.0, "peak_rss_mb": 10.0, "threads": 1}
             for backend in ("superlu", "devsim")],
            tmp_path / "bench",
        )
        pdf = tmp_path / "fallback.pdf"
        generate._pdf_fallback([("h1", "Report")], tmp_path, pdf)
        for path in [p1, p2, pdf, *map(Path, p3)]:
            assert Path(path).stat().st_size > 0
        assert len(calls) == 1


def test_latex_is_not_used_without_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("SIMTCAD_USE_LATEX", raising=False)
    monkeypatch.setattr(plotter, "_latex_available", None)
    with matplotlib.rc_context():
        assert plotter.apply_ieee_style() == ["science", "ieee", "no-latex"]
        assert matplotlib.rcParams["text.usetex"] is False
