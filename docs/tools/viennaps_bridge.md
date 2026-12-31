# ViennaPS / ViennaLS External-Process Bridge

`simtcad.fab.viennaps_bridge` connects SimTCAD's 2D/3D process workflow to TU Wien's level-set topography simulator **ViennaPS / ViennaLS** via an isolated external subprocess.

## License Isolation (Apache-2.0 vs GPL-3.0)

SimTCAD is licensed under **Apache-2.0**, while ViennaPS and ViennaLS are licensed under **GNU GPL-3.0**. SimTCAD never imports `viennaps` in-process and never links against its C++/Python binaries. All communication happens strictly via `subprocess.run` and plain JSON recipe / surface-profile files in a temporary directory.

## API

- `detect_viennaps()`: checks external availability without raising if missing.
- `run_viennaps_subprocess(recipe, allow_skip=True)`: runs a `TopographyRecipe` externally and parses the returned `SurfaceProfile`.
- `apply_surface_to_process_2d(profile, state)`: applies a returned 2D surface height profile to `ProcessState2D`.
