"""Pluggable sparse linear-solver backends for the 2D Newton solver.

Backends (name -> implementation):
  - "superlu"      : scipy.sparse.linalg.spsolve (SuperLU, default, original behaviour)
  - "umfpack"      : scikit-umfpack if importable, otherwise a verified ctypes wrapper around
                     the 64-bit interface of system libumfpack (SuiteSparse)
  - "pardiso"      : Intel MKL PARDISO via pypardiso
  - "gmres_ilu"    : GMRES preconditioned by scipy spilu (ILUT)
  - "bicgstab_ilu" : BiCGSTAB preconditioned by scipy spilu (ILUT)
  - "gmres_amg"    : EXPERIMENTAL - GMRES preconditioned by a pyamg root-node AMG hierarchy
                     (often fails to converge; excluded from the default benchmark)

  - "cupy_spsolve"      : optional GPU direct solve (CuPy / cuSOLVER QR)
  - "cupy_gmres_ilu"    : optional GPU GMRES, ILU preconditioner (Jacobi fallback if ILU fails)
  - "cupy_gmres_jacobi" : optional GPU GMRES with diagonal preconditioner
  - "cupy_cg"           : optional GPU CG for symmetric positive definite systems (Jacobi)
  - "cudss"             : optional GPU direct solve (nvmath-python / NVIDIA cuDSS)

The default path calls ``spsolve`` exactly as before, so results and speed of existing
runs are unchanged. Optional backends are imported lazily and report availability.
"""

from __future__ import annotations

import ctypes
import json
import importlib
import inspect
import os
import ctypes.util
import importlib.util
import subprocess
import sys
import tempfile
import threading
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres, spilu, spsolve

GPU_BACKENDS = ("cupy_spsolve", "cupy_gmres_ilu", "cupy_gmres_jacobi", "cupy_cg", "cudss")
BACKENDS = ("superlu", "umfpack", "pardiso", "gmres_ilu", "bicgstab_ilu", "gmres_amg") + GPU_BACKENDS

_ALIASES = {
    "default": "superlu",
    "scipy": "superlu",
    "spsolve": "superlu",
    "superlu": "superlu",
    "umfpack": "umfpack",
    "pardiso": "pardiso",
    "pypardiso": "pardiso",
    "mkl_pardiso": "pardiso",
    "gmres_ilu": "gmres_ilu",
    "bicgstab_ilu": "bicgstab_ilu",
    "gmres_amg": "gmres_amg",
    "amg": "gmres_amg",
}


_ALIASES.update({name: name for name in GPU_BACKENDS})


class LinearSolverError(RuntimeError):
    """Raised when a linear solve fails or an iterative solver does not converge."""


def normalize_backend(name: str | None) -> str:
    key = (name or "superlu").strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unknown linear solver '{name}'. Choose one of {BACKENDS}.")
    return _ALIASES[key]


# --------------------------------------------------------------------------- UMFPACK
_umf_lib = None
_umf_selected: dict | None = None
_umf_lock = threading.RLock()
_UMF_SUPPORTED_MAJORS = (5, 6)


def _umfpack_candidates() -> list[str]:
    candidates = []
    try:
        found = ctypes.util.find_library("umfpack")
        if found:
            candidates.append(found)
    except Exception:
        pass
    candidates += ["libumfpack.so.6", "libumfpack.so.5", "libumfpack.so", "libumfpack_lgpl.so"]
    # DEVSIM ships a private UMFPACK build; use it only as a last resort.
    try:
        from pathlib import Path

        spec = importlib.util.find_spec("devsim")
        if spec is not None and spec.origin:
            p = Path(spec.origin).parent / "umfpack" / "libumfpack_lgpl.so"
            if p.exists():
                candidates.append(str(p))
    except Exception:
        pass
    return list(dict.fromkeys(candidates))


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


def _bind_umfpack_ctypes(candidate: str):
    """Bind only the exact 64-bit UMFPACK interface of a known major version."""
    if sys.platform == "win32" or ctypes.sizeof(ctypes.c_long) != 8:
        raise LinearSolverError("ctypes UMFPACK requires an LP64 POSIX platform")
    lib = ctypes.CDLL(candidate)
    names = [f"umfpack_dl_{n}" for n in ("symbolic", "numeric", "solve", "free_symbolic", "free_numeric")]
    funcs = {name: getattr(lib, name) for name in ["umfpack_version", *names]}

    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    origins = set()
    for name, fn in funcs.items():
        info = _DlInfo()
        if not dladdr(ctypes.cast(fn, ctypes.c_void_p), ctypes.byref(info)) or not info.dli_fname:
            raise LinearSolverError(f"cannot identify UMFPACK symbol {name}")
        origins.add((os.fsdecode(info.dli_fname), info.dli_fbase))
    if len(origins) != 1:
        raise LinearSolverError("UMFPACK symbols come from different libraries")
    origin = next(iter(origins))[0]

    version = (ctypes.c_int * 3)()
    lib.umfpack_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.umfpack_version.restype = None
    lib.umfpack_version(version)
    ver = tuple(int(v) for v in version)
    if ver[0] not in _UMF_SUPPORTED_MAJORS or any(v < 0 for v in ver):
        raise LinearSolverError(f"unverified UMFPACK version {ver}")

    i64 = ctypes.c_int64
    i64p = ctypes.POINTER(i64)
    dblp = ctypes.POINTER(ctypes.c_double)
    vp = ctypes.c_void_p
    lib.umfpack_dl_symbolic.restype = ctypes.c_int
    lib.umfpack_dl_symbolic.argtypes = [i64, i64, i64p, i64p, dblp, ctypes.POINTER(vp), dblp, dblp]
    lib.umfpack_dl_numeric.restype = ctypes.c_int
    lib.umfpack_dl_numeric.argtypes = [i64p, i64p, dblp, vp, ctypes.POINTER(vp), dblp, dblp]
    lib.umfpack_dl_solve.restype = ctypes.c_int
    lib.umfpack_dl_solve.argtypes = [ctypes.c_int, i64p, i64p, dblp, dblp, dblp, vp, dblp, dblp]
    for free in (lib.umfpack_dl_free_symbolic, lib.umfpack_dl_free_numeric):
        free.restype = None
        free.argtypes = [ctypes.POINTER(vp)]
    lib._ot_source = origin
    lib._ot_version = ver
    return lib


def _umfpack_solve_with(lib, A: sparse.csc_matrix, b: np.ndarray) -> np.ndarray:
    A = sparse.csc_matrix(A)
    if A.has_canonical_format is False or not A.has_sorted_indices:
        A = A.copy()
        A.sum_duplicates()
        A.sort_indices()
    n = A.shape[0]
    if A.shape != (n, n) or np.ndim(b) != 1 or len(b) != n:
        raise LinearSolverError("UMFPACK requires a square matrix and a matching vector")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    Ap = np.ascontiguousarray(A.indptr, dtype=np.int64)
    Ai = np.ascontiguousarray(A.indices, dtype=np.int64)
    Ax = np.ascontiguousarray(A.data, dtype=np.float64)
    bb = np.ascontiguousarray(b, dtype=np.float64)
    x = np.zeros(n, dtype=np.float64)
    i64p = ctypes.POINTER(ctypes.c_int64)
    dblp = ctypes.POINTER(ctypes.c_double)
    sym = ctypes.c_void_p()
    num = ctypes.c_void_p()
    info = (ctypes.c_double * 90)()
    try:
        st = lib.umfpack_dl_symbolic(
            n, n, Ap.ctypes.data_as(i64p), Ai.ctypes.data_as(i64p), Ax.ctypes.data_as(dblp),
            ctypes.byref(sym), None, info,
        )
        if st < 0:
            raise LinearSolverError(f"UMFPACK symbolic failed (status {st})")
        if info[5] != 8 or info[6] != ctypes.sizeof(ctypes.c_void_p):
            raise LinearSolverError("UMFPACK reported an incompatible integer or pointer size")
        st = lib.umfpack_dl_numeric(
            Ap.ctypes.data_as(i64p), Ai.ctypes.data_as(i64p), Ax.ctypes.data_as(dblp),
            sym, ctypes.byref(num), None, None,
        )
        if st < 0:
            raise LinearSolverError(f"UMFPACK numeric failed (status {st})")
        st = lib.umfpack_dl_solve(
            0, Ap.ctypes.data_as(i64p), Ai.ctypes.data_as(i64p), Ax.ctypes.data_as(dblp),
            x.ctypes.data_as(dblp), bb.ctypes.data_as(dblp), num, None, None,
        )
        if st < 0:
            raise LinearSolverError(f"UMFPACK solve failed (status {st})")
    finally:
        if num.value:
            lib.umfpack_dl_free_numeric(ctypes.byref(num))
        if sym.value:
            lib.umfpack_dl_free_symbolic(ctypes.byref(sym))
    return x


def _umf_probe_child(kind: str, candidate: str, output: str) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    result: dict = {"ok": False}
    try:
        A = sparse.csc_matrix(np.array([[4.0, 1.0, 0.0], [2.0, 3.0, 1.0], [0.0, -1.0, 5.0]]))
        b = np.array([1.0, 2.0, 3.0])
        if kind == "scikit":
            import scikits.umfpack as um

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x = np.asarray(um.spsolve(A, b))
            detail = {"kind": "scikit", "source": "scikit-umfpack"}
        elif kind == "ctypes":
            lib = _bind_umfpack_ctypes(candidate)
            x = _umfpack_solve_with(lib, A, b)
            detail = {"kind": "ctypes", "path": lib._ot_source, "version": list(lib._ot_version),
                      "source": f"ctypes:{lib._ot_source} (UMFPACK {'.'.join(map(str, lib._ot_version))}, int64)"}
        else:
            raise ValueError(f"unknown UMFPACK probe {kind}")
        if x.shape != b.shape or not np.all(np.isfinite(x)) or not np.allclose(A @ x, b, rtol=1e-10, atol=1e-10):
            raise LinearSolverError("UMFPACK verification solve returned an incorrect result")
        result = {"ok": True, **detail}
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f)


def _umf_probe_batch(probes_json: str, output: str) -> None:
    from pathlib import Path

    for index, (kind, candidate) in enumerate(json.loads(probes_json)):
        with open(output, "a", encoding="utf-8") as f:
            f.write(json.dumps({"start": index}) + "\n")
        single = output + ".single"
        _umf_probe_child(kind, candidate, single)
        result = json.loads(Path(single).read_text(encoding="utf-8"))
        with open(output, "a", encoding="utf-8") as f:
            f.write(json.dumps({"done": index, "result": result}) + "\n")
        if result.get("ok"):
            break


def _run_umf_probes(probes: list[tuple[str, str]]) -> tuple[dict | None, list[str]]:
    from pathlib import Path

    errors: list[str] = []
    offset = 0
    root = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from simtcad.device.linsolve import _umf_probe_batch; "
        "_umf_probe_batch(*sys.argv[2:])"
    )
    env = dict(os.environ)
    env.pop("PYTHONWARNINGS", None)
    while offset < len(probes):
        remaining = probes[offset:]
        current = None
        completed = 0
        failure = "verification process ended unexpectedly"
        try:
            with tempfile.TemporaryDirectory(prefix="simtcad-umfpack-") as td:
                output = str(Path(td) / "probe.jsonl")
                try:
                    cp = subprocess.run(
                        [sys.executable, "-c", code, root, json.dumps(remaining), output],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=60, env=env, check=False,
                    )
                    failure = f"verification process exited with code {cp.returncode}"
                except subprocess.TimeoutExpired:
                    failure = "verification process timed out"
                if Path(output).exists():
                    for line in Path(output).read_text(encoding="utf-8").splitlines():
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if "start" in event:
                            current = int(event["start"])
                        elif "done" in event:
                            index = int(event["done"])
                            result = event["result"]
                            kind, candidate = remaining[index]
                            label = "scikit-umfpack" if kind == "scikit" else candidate
                            completed = index + 1
                            current = None
                            if result.get("ok"):
                                try:
                                    if kind == "scikit":
                                        import scikits.umfpack as um

                                        if not callable(getattr(um, "spsolve", None)):
                                            raise ImportError("scikits.umfpack.spsolve is missing")
                                    else:
                                        global _umf_lib
                                        lib = _bind_umfpack_ctypes(result["path"])
                                        if list(lib._ot_version) != result["version"]:
                                            raise LinearSolverError("UMFPACK library version changed after verification")
                                        _umf_lib = lib
                                    return result, errors
                                except Exception as exc:
                                    errors.append(f"{label}: {type(exc).__name__}: {exc}")
                            else:
                                errors.append(f"{label}: {result.get('error', 'unavailable')}")
        except Exception as exc:
            errors.append(f"verification failed: {type(exc).__name__}: {exc}")
            return None, errors
        if current is not None:
            kind, candidate = remaining[current]
            label = "scikit-umfpack" if kind == "scikit" else candidate
            errors.append(f"{label}: {failure}")
            offset += current + 1
        elif completed < len(remaining):
            # The verification process could not start or initialize.
            errors.append(failure)
            return None, errors
        else:
            offset += completed
    return None, errors


def _select_umfpack() -> dict:
    global _umf_selected
    with _umf_lock:
        if _umf_selected is not None:
            return _umf_selected
        probes: list[tuple[str, str]] = []
        try:
            if importlib.util.find_spec("scikits.umfpack") is not None:
                probes.append(("scikit", ""))
        except Exception:
            pass
        probes += [("ctypes", candidate) for candidate in _umfpack_candidates()]
        selected, errors = _run_umf_probes(probes)
        if selected is None:
            selected = {
                "ok": False,
                "source": None,
                "error": "UMFPACK unavailable: install scikit-umfpack or a compatible 64-bit UMFPACK 5/6 library"
                         + ("; " + "; ".join(errors) if errors else ""),
            }
        _umf_selected = selected
        return selected


def _load_umfpack_ctypes():
    selected = _select_umfpack()
    if selected.get("ok") and selected.get("kind") == "ctypes":
        return _umf_lib
    return None


def _umfpack_ctypes_solve(A: sparse.csc_matrix, b: np.ndarray) -> np.ndarray:
    lib = _load_umfpack_ctypes()
    if lib is None:
        raise LinearSolverError(_select_umfpack().get("error") or "ctypes UMFPACK is not the selected backend")
    return _umfpack_solve_with(lib, A, b)


def _has_scikit_umfpack() -> bool:
    selected = _select_umfpack()
    return bool(selected.get("ok") and selected.get("kind") == "scikit")


def umfpack_source() -> str | None:
    selected = _select_umfpack()
    return selected.get("source") if selected.get("ok") else None


# --------------------------------------------------------------------------- availability
def backend_available(name: str) -> tuple[bool, str]:
    """Return (available, detail) for a backend name."""
    b = normalize_backend(name)
    if b in GPU_BACKENDS:
        return _gpu_available(b)
    if b == "superlu":
        return True, "scipy.sparse.linalg.spsolve"
    if b == "umfpack":
        src = umfpack_source()
        return (src is not None), (src or _select_umfpack().get("error") or "UMFPACK not found")
    if b == "pardiso":
        if importlib.util.find_spec("pypardiso") is None:
            return False, "pypardiso not installed"
        try:
            import pypardiso  # noqa: F401

            return True, "pypardiso (Intel MKL PARDISO)"
        except Exception as exc:  # MKL missing etc.
            return False, f"pypardiso import failed: {exc}"
    if b in ("gmres_ilu", "bicgstab_ilu"):
        return True, "scipy.sparse.linalg"
    if b == "gmres_amg":
        if importlib.util.find_spec("pyamg") is None:
            return False, "pyamg not installed"
        return True, "pyamg root-node AMG"
    return False, "unknown"



# --------------------------------------------------------------------------- optional GPU
_GPU_AVAILABILITY: dict[str, tuple[bool, str]] = {}


def _find(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _gpu_available(b: str) -> tuple[bool, str]:
    if b in _GPU_AVAILABILITY:
        return _GPU_AVAILABILITY[b]
    hint = ' Install with: uv pip install -e ".[gpu,cudss]"'
    result: tuple[bool, str]
    try:
        if not _find("cupy"):
            raise RuntimeError("CuPy is not installed." + hint)
        if b == "cudss" and not _find("nvmath"):
            raise RuntimeError("nvmath-python is not installed." + hint)
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA device is available." + hint)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        name = props.get("name", "CUDA device")
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        import cupyx.scipy.sparse.linalg as _csl  # noqa: F401

        if b == "cupy_spsolve":
            import cupyx.cusolver

            if not cupyx.cusolver.check_availability("csrlsvqr"):
                raise RuntimeError("cuSOLVER sparse QR is not available." + hint)
        if b == "cudss":
            adv = importlib.import_module("nvmath.sparse.advanced")
            if not hasattr(adv, "direct_solver"):
                raise RuntimeError("this nvmath-python version has no sparse direct_solver.")
            lib = ctypes.util.find_library("cudss")
            loaded = bool(lib)
            if not loaded:
                try:
                    ctypes.CDLL("libcudss.so.0")
                    loaded = True
                except OSError:
                    pass
            if not loaded:
                # Pip wheels place cuDSS under nvidia/cu12, nvidia/cu13, or nvidia/cudss.
                from pathlib import Path
                import sysconfig

                roots = {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
                for root in roots:
                    base = Path(root) / "nvidia"
                    if base.exists() and any(base.glob("**/libcudss.so*")):
                        loaded = True
                        break
            if not loaded:
                raise RuntimeError("NVIDIA cuDSS library was not found." + hint)
        result = (True, f"{b}: NVIDIA {name}")
    except Exception as exc:
        message = str(exc)
        if not message.startswith(f"{b} unavailable:"):
            message = f"{b} unavailable: {message}"
        result = (False, message)
    _GPU_AVAILABILITY[b] = result
    return result


def _gpu_csr(cp, cs, A):
    A = sparse.csr_matrix(A, dtype=np.float64, copy=True)
    A.sum_duplicates()
    A.sort_indices()
    if A.shape[0] != A.shape[1]:
        raise LinearSolverError("GPU solver requires a square matrix")
    if A.nnz >= 2**31 - 1 or max(A.shape) >= 2**31 - 1:
        raise LinearSolverError("matrix is too large for 32-bit GPU sparse indices")
    return cs.csr_matrix(
        (cp.asarray(A.data), cp.asarray(A.indices.astype(np.int32, copy=False)),
         cp.asarray(A.indptr.astype(np.int32, copy=False))),
        shape=A.shape,
    )


def _jacobi_gpu(cp, csl, A):
    d = A.diagonal()
    safe = cp.where((cp.abs(d) > 0) & cp.isfinite(d), d, 1.0)
    inv = 1.0 / safe
    return csl.LinearOperator(A.shape, matvec=lambda x: inv * x, dtype=np.float64)


def _gpu_solve(A, b: np.ndarray, backend: str, rtol: float, maxiter: int) -> np.ndarray:
    ok, detail = _gpu_available(backend)
    if not ok:
        raise LinearSolverError(detail)
    import cupy as cp
    import cupyx.scipy.sparse as cs
    import cupyx.scipy.sparse.linalg as csl

    try:
        if backend == "cudss":
            adv = importlib.import_module("nvmath.sparse.advanced")
            ga = _gpu_csr(cp, cs, A)
            gb = cp.asarray(np.asarray(b, dtype=np.float64).copy())
            x = adv.direct_solver(ga, gb.reshape(-1, 1))
            out = np.asarray(cp.asnumpy(x), dtype=np.float64).reshape(-1)
            info = 0
        elif backend == "cupy_spsolve":
            ga = _gpu_csr(cp, cs, A)
            gb = cp.asarray(np.asarray(b, dtype=np.float64).copy())
            x = csl.spsolve(ga, gb)
            out = np.asarray(cp.asnumpy(x), dtype=np.float64).reshape(-1)
            info = 0
        else:
            if backend == "cupy_cg":
                # Preserve symmetry for CG.
                As, bs = sparse.csr_matrix(A, dtype=np.float64), np.asarray(b, dtype=np.float64)
            else:
                As, bs = _row_scaled(sparse.csr_matrix(A, dtype=np.float64), np.asarray(b, dtype=np.float64))
            bn = float(np.linalg.norm(bs))
            if bn == 0.0:
                return np.zeros_like(bs)
            ga = _gpu_csr(cp, cs, As)
            gb = cp.asarray(bs / bn)
            if backend == "cupy_cg":
                diff = As - As.T
                asym = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
                scale = float(np.max(np.abs(As.data))) if As.nnz else 0.0
                if asym > 1e-10 * max(scale, 1e-300):
                    raise LinearSolverError(
                        "cupy_cg requires a symmetric positive definite matrix; coupled drift-diffusion "
                        "is generally nonsymmetric. Use cudss, cupy_spsolve, or cupy_gmres_ilu."
                    )
            M = None
            if backend == "cupy_gmres_ilu":
                try:
                    if hasattr(csl, "spilu"):
                        ilu = csl.spilu(ga.tocsc(), drop_tol=1e-5, fill_factor=20.0)
                        M = csl.LinearOperator(ga.shape, matvec=ilu.solve, dtype=np.float64)
                except Exception as exc:
                    warnings.warn(f"GPU ILU setup failed ({exc}); using Jacobi preconditioner.", RuntimeWarning)
            if M is None:
                M = _jacobi_gpu(cp, csl, ga)
            method = csl.cg if backend == "cupy_cg" else csl.gmres
            params = inspect.signature(method).parameters
            kw = {"M": M}
            if "atol" in params:
                kw["atol"] = 0.0
            # CuPy renamed tol to rtol; support both released APIs.
            kw["rtol" if "rtol" in params else "tol"] = rtol
            if backend == "cupy_cg":
                kw["maxiter"] = maxiter * 100
            else:
                kw.update(restart=50, maxiter=maxiter * 4)
            x, info = method(ga, gb, **kw)
            out = np.asarray(cp.asnumpy(x), dtype=np.float64).reshape(-1) * bn
            info = int(info)
        cp.cuda.get_current_stream().synchronize()
        residual = float(np.linalg.norm(sparse.csr_matrix(A) @ out - b))
        norm_b = float(np.linalg.norm(b))
        relative = residual / norm_b if norm_b > 0 else residual
        limit = max(rtol * 10.0, 1e-8)
        if not np.all(np.isfinite(out)) or not np.isfinite(relative) or relative > limit:
            raise LinearSolverError(
                f"{backend} failed: info={info}, true relative residual={relative:.3e} (limit {limit:.3e})"
            )
        return out
    except LinearSolverError:
        raise
    except Exception as exc:
        raise LinearSolverError(f"{backend} GPU solve failed: {type(exc).__name__}: {exc}") from exc


def configure_cpu_threads(threads: int) -> dict:
    """Set CPU threading limits; call before loading numerical libraries when possible."""
    if threads < 1:
        raise ValueError("threads must be >= 1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["SIMTCAD_CPU_THREADS"] = str(threads)
    return {"requested_threads": threads}


def _apply_pardiso_threads() -> None:
    value = os.environ.get("SIMTCAD_CPU_THREADS")
    if not value:
        return
    import pypardiso

    lib = getattr(getattr(pypardiso, "ps", None), "libmkl", None)
    if lib is None:
        return
    try:
        n = ctypes.c_int(int(value))
        if hasattr(lib, "MKL_Set_Dynamic"):
            lib.MKL_Set_Dynamic.argtypes = [ctypes.c_int]
            lib.MKL_Set_Dynamic.restype = None
            lib.MKL_Set_Dynamic(0)
        if hasattr(lib, "MKL_Set_Num_Threads"):
            lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]
            lib.MKL_Set_Num_Threads.restype = None
            lib.MKL_Set_Num_Threads(n)
    except (AttributeError, TypeError, ValueError):
        pass


# --------------------------------------------------------------------------- iterative helpers
def _row_scaled(A: sparse.csr_matrix, b: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Equilibrate rows by their max abs entry (helps ILU on the DD Jacobian)."""
    absA = abs(A)
    rmax = np.asarray(absA.max(axis=1).todense()).ravel()
    rmax[rmax == 0.0] = 1.0
    D = sparse.diags(1.0 / rmax)
    return (D @ A).tocsr(), b / rmax


def _ilu_precond(A: sparse.csr_matrix) -> LinearOperator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ilu = spilu(A.tocsc(), drop_tol=1e-5, fill_factor=20.0)
    return LinearOperator(A.shape, matvec=ilu.solve, dtype=np.float64)


def _amg_precond(A: sparse.csr_matrix) -> LinearOperator:
    import pyamg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # root-node AMG handles the nonsymmetric drift-diffusion Jacobian better than
        # plain smoothed aggregation.
        ml = pyamg.rootnode_solver(A.tocsr(), symmetry="nonsymmetric", max_levels=15)
    M = ml.aspreconditioner(cycle="V")
    return LinearOperator(A.shape, matvec=lambda r: np.asarray(M.matvec(r)).ravel(), dtype=np.float64)


def _iterative(A, b, method: str, precond: str, rtol: float, maxiter: int) -> np.ndarray:
    A = sparse.csr_matrix(A)
    As, bs = _row_scaled(A, np.asarray(b, dtype=np.float64))
    try:
        M = _ilu_precond(As) if precond == "ilu" else _amg_precond(As)
    except Exception as exc:
        raise LinearSolverError(f"{precond} preconditioner setup failed: {exc}") from exc
    bn = float(np.linalg.norm(bs))
    if bn == 0.0:
        return np.zeros_like(bs)
    # Normalize the RHS: BiCGSTAB's breakdown tests use absolute inner-product
    # thresholds, which falsely trigger when the Newton RHS is ~1e-13.
    bhat = bs / bn
    if method == "gmres":
        x, info = gmres(As, bhat, M=M, rtol=rtol, atol=0.0, restart=200, maxiter=maxiter)
    else:
        x, info = bicgstab(As, bhat, M=M, rtol=rtol, atol=0.0, maxiter=maxiter * 100)
    x = x * bn
    if info != 0 and np.all(np.isfinite(x)):
        # BiCGSTAB reports a breakdown (-10/-11) when the (near-converged) Newton
        # right-hand side is ~0; accept the iterate if the true residual is small.
        rel = float(np.linalg.norm(As @ x - bs)) / bn
        if rel <= max(rtol * 10.0, 1e-8):
            info = 0
    if info != 0 or not np.all(np.isfinite(x)):
        raise LinearSolverError(f"{method}+{precond} did not converge (info={info})")
    return x


# --------------------------------------------------------------------------- public API
def solve_linear(
    A,
    b: np.ndarray,
    backend: str = "superlu",
    rtol: float = 1e-10,
    maxiter: int = 50,
) -> np.ndarray:
    """Solve A x = b with the selected backend."""
    be = normalize_backend(backend)
    if be in GPU_BACKENDS:
        return _gpu_solve(A, b, be, rtol, maxiter)
    if be == "superlu":
        return spsolve(A, b)
    if be == "umfpack":
        if _has_scikit_umfpack():
            import scikits.umfpack as um

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.asarray(um.spsolve(sparse.csc_matrix(A), np.asarray(b, dtype=np.float64)))
        return _umfpack_ctypes_solve(sparse.csc_matrix(A), np.asarray(b, dtype=np.float64))
    if be == "pardiso":
        import pypardiso

        _apply_pardiso_threads()
        return np.asarray(pypardiso.spsolve(sparse.csr_matrix(A), np.asarray(b, dtype=np.float64)))
    if be == "gmres_ilu":
        return _iterative(A, b, "gmres", "ilu", rtol, maxiter)
    if be == "bicgstab_ilu":
        return _iterative(A, b, "bicgstab", "ilu", rtol, maxiter)
    if be == "gmres_amg":
        return _iterative(A, b, "gmres", "amg", rtol, maxiter)
    raise ValueError(f"Unknown linear solver backend '{backend}'")
