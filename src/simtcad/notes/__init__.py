"""Optional, CLI-gated research notes for Obsidian and Quartz."""

from importlib import import_module

_EXPORTS = {
    "NotesConfig": "config",
    "NotesDisabled": "config",
    "load_config": "config",
    "Notebook": "core",
    "status": "core",
    "write_comparison": "core",
    "write_decision": "core",
    "write_literature": "core",
    "write_simulation": "core",
    "after_comparison": "hooks",
    "after_literature": "hooks",
    "after_run": "hooks",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module("." + _EXPORTS[name], __name__), name)
    raise AttributeError(name)
