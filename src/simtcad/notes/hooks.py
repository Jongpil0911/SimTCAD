"""Non-fatal hooks invoked after simulation and analysis runs."""

from __future__ import annotations

import contextvars
import functools
import sys
from typing import Any, Callable

_defer = contextvars.ContextVar("simtcad_notes_defer", default=False)


def _notify(callback: Callable[[], Any], label: str) -> Any:
    try:
        from .config import find_config, get_status, load_config
        if find_config() is None:
            return None
        cfg = load_config()
        if not cfg.enabled:
            return None
        st, _ = get_status(cfg)
        if not st["active"]:
            print("simtcad notes: " + st["message"], file=sys.stderr)
            return {"skipped": True, "message": st["message"]}
        result = callback()
        if result and not result.get("skipped") and result.get("path"):
            print("simtcad notes: " + result["path"], file=sys.stderr)
        if result and result.get("quartz_build") == "failed":
            print("simtcad notes: Quartz build failed: " + result.get("quartz_error", ""), file=sys.stderr)
        return result
    except Exception as e:
        try:
            from .sanitize import scrub
            msg = scrub(str(e))
        except Exception:
            msg = type(e).__name__
        print(f"simtcad notes: could not write {label} note: {msg}. "
              "The original result is unchanged; retry with 'simtcad notes sync'.", file=sys.stderr)
        return {"error": str(e.__class__.__name__)}


def after_run(result: Any) -> Any:
    """Create a simulation note if research notes and an AI CLI are enabled."""
    if _defer.get():
        return None
    from .core import write_simulation
    return _notify(lambda: write_simulation(result), "simulation")


def after_comparison(result: Any) -> Any:
    from .core import write_comparison
    return _notify(lambda: write_comparison(result), "comparison")


def after_literature(source: Any) -> Any:
    from .core import write_literature
    return _notify(lambda: write_literature(source), "literature")


def deferred_run(fn: Callable) -> Callable:
    """Run the outer workflow and write one note after its snapshots are saved."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _defer.get():
            return fn(*args, **kwargs)
        token = _defer.set(True)
        try:
            result = fn(*args, **kwargs)
        finally:
            _defer.reset(token)
        after_run(result)
        return result
    return wrapper


def completed_run(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        after_run(result)
        return result
    return wrapper
