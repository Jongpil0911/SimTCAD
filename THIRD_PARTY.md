# Third-Party Software Notices

SimTCAD is licensed under the Apache License, Version 2.0.

## DEVSIM

- **Project:** DEVSIM (https://github.com/devsim/devsim, https://devsim.org)
- **Copyright:** Copyright 2013–2026 DEVSIM LLC
- **License:** Apache License, Version 2.0
- **Trademark:** DEVSIM is a registered trademark of DEVSIM LLC.
- **How used in SimTCAD:**
  1. `src/simtcad/geom/gmsh_mesh2d.py` adapts the Gmsh physical-group mapping
     and 2D Voronoi circumcenter edge-couple / node-volume formulas from
     `src/meshing/GmshLoader.cc`, `src/GeomModels/TriangleEdgeCouple.cc`, and
     `src/GeomModels/TriangleNodeVolume.cc`.
  2. `src/simtcad/device/symbolic_model.py` implements a SymPy-based user-defined
     equation and automatic differentiation API inspired by DEVSIM's
     `AutoEquation` symbolic model framework.
  3. `src/simtcad/device/extended_precision.py` implements an optional
     extended-precision (34-digit / quad-precision) Scharfetter–Gummel & Newton
     refinement path inspired by DEVSIM's `float128` mode.
  4. `src/simtcad/device/devsim_backend.py` provides an optional cross-check
     runner that invokes the `devsim` Python package only when installed.
