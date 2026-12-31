"""Clean-room compatibility layer for existing TCAD decks, interactive REPL, and open output formats."""

from simtcad.compat.exporters import (
    export_csv,
    export_iv_plt_from_csv,
    export_plt,
    export_vtk,
    read_plt,
)
from simtcad.compat.loader import (
    LoadedDeck,
    detect_deck_kind,
    discover_default_params,
    discover_structure_files,
    load_deck,
    run_compatible_deck,
)

from simtcad.compat.repl import SimTCADShell, start_shell
from simtcad.compat.session import Session

__all__ = [
    "LoadedDeck",
    "detect_deck_kind",
    "discover_default_params",
    "discover_structure_files",
    "load_deck",
    "run_compatible_deck",
    "export_csv",
    "export_plt",
    "export_iv_plt_from_csv",
    "read_plt",
    "export_vtk",
    "Session",
    "SimTCADShell",
    "start_shell",
]
