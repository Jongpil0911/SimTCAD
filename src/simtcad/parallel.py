"""Process-parallel execution of independent simulations and complete bias curves.

Bias points within a single continuation sweep remain sequential because each
bias point uses the previous solution as its initial guess.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
import multiprocessing
import operator
import os
from pathlib import Path
import pickle
import tempfile
import threading
import traceback
from typing import Any, Callable, Iterable

__all__ = ["ParallelFailure", "ParallelRunError", "run_parallel", "run_curves"]

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "SIMTCAD_CPU_THREADS",
    "MKL_DYNAMIC",
)
_env_lock = threading.RLock()


@dataclass
class ParallelFailure:
    """An error reported by one item; other items continue to run."""

    index: int
    error_type: str
    message: str
    traceback: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "error_type": self.error_type,
            "message": self.message,
            "traceback": self.traceback,
        }


class ParallelRunError(RuntimeError):
    """Raised after all items finish if one or more parallel items failed."""

    def __init__(self, results: list[Any]):
        self.results = results
        self.failures = [r for r in results if isinstance(r, ParallelFailure)]
        details = "; ".join(
            f"item {f.index}: {f.error_type}: {f.message}" for f in self.failures
        )
        super().__init__(f"{len(self.failures)} parallel item(s) failed: {details}")


@dataclass
class _Outcome:
    value: Any
    failed: bool = False


def positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        n = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from None
    if n < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(n)


def _thread_settings(threads: int) -> dict[str, str]:
    settings = {name: str(threads) for name in _THREAD_VARS}
    settings["MKL_DYNAMIC"] = "FALSE"
    return settings


@contextmanager
def _worker_environment(threads: int):
    """Set limits before spawning, because numerical libraries read them on import."""
    with _env_lock:
        settings = _thread_settings(threads)
        src = str(Path(__file__).resolve().parents[1])
        existing = os.environ.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        settings["PYTHONPATH"] = os.pathsep.join([src] + [p for p in parts if p != src])
        saved = {name: os.environ.get(name) for name in settings}
        os.environ.update(settings)
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


_worker_fn: Callable[[Any], Any] | None = None
_worker_tracking: str = ""


def _limit_loaded_blas(threads: int) -> None:
    """Apply limits to OpenBLAS libraries already loaded by a Linux worker."""
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return
    import ctypes

    try:
        lines = maps.read_text(errors="ignore").splitlines()
    except OSError:
        return
    libs: set[str] = set()
    for line in lines:
        fields = line.split(None, 5)
        if len(fields) == 6:
            path = fields[5]
            if "openblas" in Path(path).name.lower() and path.startswith("/"):
                libs.add(path)
    for path in sorted(libs):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for symbol in (
            "scipy_openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads",
            "openblas_set_num_threads64_",
            "openblas_set_num_threads",
        ):
            fn = getattr(lib, symbol, None)
            if fn is not None:
                fn.argtypes = [ctypes.c_int]
                fn.restype = None
                fn(threads)
                break


def _init_worker(fn: Callable[[Any], Any], threads: int, tracking: str) -> None:
    global _worker_fn, _worker_tracking
    os.environ.update(_thread_settings(threads))
    _limit_loaded_blas(threads)
    _worker_fn = fn
    _worker_tracking = tracking


def _failure(index: int, exc: BaseException, tb: str = "") -> ParallelFailure:
    return ParallelFailure(index, type(exc).__name__, str(exc), tb)


def _call_worker(index: int, param: Any) -> _Outcome:
    (Path(_worker_tracking) / str(index)).touch()
    try:
        assert _worker_fn is not None
        value = _worker_fn(param)
    except Exception as exc:
        return _Outcome(_failure(index, exc, traceback.format_exc()), True)
    try:
        pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        return _Outcome(
            ParallelFailure(
                index,
                type(exc).__name__,
                f"Worker result could not be serialized: {exc}",
                traceback.format_exc(),
            ),
            True,
        )
    return _Outcome(value)


@dataclass
class _Batch:
    outcomes: dict[int, _Outcome] = field(default_factory=dict)
    lost: list[int] = field(default_factory=list)
    started: set[int] = field(default_factory=set)


def _execute_batch(
    fn: Callable[[Any], Any],
    items: list[Any],
    indices: list[int],
    jobs: int,
    threads: int,
) -> _Batch:
    batch = _Batch()
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="simtcad-parallel-") as tracking:
        futures = {}
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(indices)),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(fn, threads, tracking),
        ) as pool:
            for index in indices:
                try:
                    futures[index] = pool.submit(_call_worker, index, items[index])
                except BrokenProcessPool:
                    batch.lost.append(index)
        for index, future in futures.items():
            try:
                batch.outcomes[index] = future.result()
            except BrokenProcessPool:
                batch.lost.append(index)
            except Exception as exc:
                batch.outcomes[index] = _Outcome(_failure(index, exc, traceback.format_exc()), True)
        batch.started = {i for i in batch.lost if (Path(tracking) / str(i)).exists()}
    batch.lost.sort()
    return batch


def run_parallel(
    fn: Callable[[Any], Any],
    params: Iterable[Any],
    jobs: int = 1,
    *,
    threads_per_worker: int = 1,
    return_errors: bool = False,
) -> list[Any]:
    """Apply fn to each independent item and return results in input order.

    With jobs=1 the function is called directly in the current process.
    With jobs>1 each item runs in a spawned worker process; fn, the parameters
    and the results must be picklable. Scripts must use an
    if __name__ == "__main__" guard and define fn at module level.

    If a parallel item raises an exception, the remaining items still run.
    By default a ParallelRunError containing all results is raised afterwards.
    With return_errors=True, a ParallelFailure is returned at each failed
    position instead.
    """
    jobs = positive_int(jobs, "jobs")
    threads_per_worker = positive_int(threads_per_worker, "threads_per_worker")
    items = list(params)

    if jobs == 1:
        serial: list[Any] = []
        for i, item in enumerate(items):
            if return_errors:
                try:
                    serial.append(fn(item))
                except Exception as exc:
                    serial.append(_failure(i, exc, traceback.format_exc()))
            else:
                serial.append(fn(item))
        return serial
    if not items:
        return []

    outcomes: dict[int, _Outcome] = {}
    try:
        pickle.dumps(fn)
    except Exception as exc:
        raise TypeError(
            "Parallel execution requires a picklable function, usually defined at module level. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    pending: list[int] = []
    for i, item in enumerate(items):
        try:
            pickle.dumps(item)
        except Exception as exc:
            outcomes[i] = _Outcome(
                ParallelFailure(i, type(exc).__name__, f"Input could not be serialized: {exc}"),
                True,
            )
            continue
        pending.append(i)

    def crashed(i: int, message: str) -> _Outcome:
        return _Outcome(ParallelFailure(i, "WorkerCrashError", message), True)

    if pending:
        suspicious: list[int] = []
        with _worker_environment(threads_per_worker):
            while pending:
                batch = _execute_batch(fn, items, pending, jobs, threads_per_worker)
                outcomes.update(batch.outcomes)
                if not batch.lost:
                    break
                if len(pending) == 1:
                    i = pending[0]
                    outcomes[i] = crashed(i, "Worker process terminated unexpectedly")
                    break
                if not batch.started:
                    for i in batch.lost:
                        outcomes[i] = crashed(
                            i, "Worker process pool terminated unexpectedly during startup"
                        )
                    break
                if len(batch.started) == 1:
                    i = next(iter(batch.started))
                    outcomes[i] = crashed(i, "Worker process terminated unexpectedly")
                else:
                    suspicious.extend(sorted(batch.started))
                pending = [i for i in batch.lost if i not in batch.started]

            if suspicious:
                # Several workers were active when a process died. Retry only
                # those interrupted items separately to identify the culprit.
                def isolated(i: int) -> tuple[int, _Outcome]:
                    b = _execute_batch(fn, items, [i], 1, threads_per_worker)
                    if i in b.outcomes:
                        return i, b.outcomes[i]
                    return i, crashed(i, "Worker process terminated unexpectedly")

                with ThreadPoolExecutor(max_workers=min(jobs, len(suspicious))) as recovery:
                    for i, outcome in recovery.map(isolated, suspicious):
                        outcomes[i] = outcome

    results = [outcomes[i].value for i in range(len(items))]
    if not return_errors and any(outcomes[i].failed for i in range(len(items))):
        raise ParallelRunError(results)
    return results


def run_curves(
    device_type: str,
    curves: Iterable[dict[str, Any]],
    output_root: str | Path = "results",
    *,
    device: dict[str, Any] | None = None,
    physics: dict[str, Any] | None = None,
    solve: dict[str, Any] | None = None,
    jobs: int = 1,
    threads_per_worker: int = 1,
):
    """Run independent complete bias curves, each starting from equilibrium.

    Each curve is a dictionary using the same parameter rules as a TOML
    [sweep] section, for example {"fixed_biases": {"drain": 0.1}}.
    Points within each curve are solved sequentially.
    """
    from .flow.runner import FlowRunner

    return FlowRunner(output_root=output_root).run_curves(
        device_type,
        list(curves),
        device=device,
        physics=physics,
        solve=solve,
        jobs=jobs,
        threads_per_worker=threads_per_worker,
    )
