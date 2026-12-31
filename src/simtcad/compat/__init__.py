"""Clean-room compatibility layer for existing TCAD decks, interactive REPL, and open output formats."""

from simtcad.compat.deckbuild import (
    AtlasDeck,
    atlas_to_toml,
    detect_in_deck_kind,
    parse_atlas_deck,
    run_athena_deck,
)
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
from simtcad.compat.structure_loader import (
    LoadedStructure,
    load_sde_structure,
    load_structure_file,
)

__all__ = [
    "AtlasDeck",
    "LoadedDeck",
    "LoadedStructure",
    "atlas_to_toml",
    "detect_deck_kind",
    "detect_in_deck_kind",
    "discover_default_params",
    "discover_structure_files",
    "load_deck",
    "load_sde_structure",
    "load_structure_file",
    "parse_atlas_deck",
    "run_athena_deck",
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
