# Browser 2D Structure Editor

`simtcad editor` launches a self-contained, zero-dependency local web application (served via Python `http.server` from `src/simtcad/web/editor/`) for interactive 2D semiconductor device geometry drawing, doping/contact/mesh definition, native format import/export, and local 2D drift-diffusion solving.

## Launching

```bash
simtcad editor --host 127.0.0.1 --port 8765 --open
```

## Features

- **Interactive 2D Canvas**: draw material rectangles and polygons (`Si`, `SiO2`, `SiN`, `GaN`, `AlGaN`, `SiC`, `Ge`, `GaAs`), doping boxes (uniform, Gaussian, erf), contacts (ohmic, gate, Schottky), and mesh refinement boxes.
- **Starter Presets**: 2D PN diode, 2D planar NMOS, and 2D Schottky barrier diode.
- **Native Import / Export**: lossless round-trip with SimTCAD `.ots` (`simtcad-structure` JSON), reproducible Python `Structure2D` scripts, TOML simulation deck snippets, and Scheme-style `*_dvs.cmd` structure scripts.
- **Local 2D Solver & Live Overlay**: calls `DeviceSolver2D` locally for equilibrium, bias points, and IV sweeps, displaying inline IV curves and 2D field overlays ($\psi$, $\log_{10} n$, $\log_{10} p$).
- **3D Visualization Compatibility**: exported structures and results remain compatible with SimTCAD VTK (`.vtu`/`.vts`) export for ParaView inspection. The `/api/run` response also includes the last solved bias point as VTK XML text (`vtk_vtu`), written by the same exporter as `simtcad export-vtk`.

## HTTP API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Static HTML5 Canvas structure editor SPA |
| `GET` | `/api/health` | Server status and supported materials |
| `GET` | `/api/presets` | Built-in starter device structures |
| `POST` | `/api/export` | Export `.ots` JSON, Python script, and TOML deck |
| `POST` | `/api/import` | Import `.ots` JSON, editor JSON, or `*_dvs.cmd` |
| `POST` | `/api/mesh-preview` | Generate structured 2D mesh lines and node counts |
| `POST` | `/api/run` | Run local `DeviceSolver2D` equilibrium/bias/IV sweep |
