"""SimTCAD Browser 2D Structure Editor (HTTP server + native Structure2D round-trip)."""

from simtcad.web.editor.model import (
    PRESETS,
    editor_model_to_structure,
    export_editor_formats,
    import_editor_payload,
    preview_editor_mesh,
    run_editor_simulation,
    structure_to_editor_model,
)
from simtcad.web.editor.server import create_editor_server, serve_editor

__all__ = [
    "PRESETS",
    "editor_model_to_structure",
    "structure_to_editor_model",
    "export_editor_formats",
    "import_editor_payload",
    "preview_editor_mesh",
    "run_editor_simulation",
    "create_editor_server",
    "serve_editor",
]
