# TCAD Deck Syntax Compatibility Guide

SimTCAD follows an *"Octave is to MATLAB"* compatibility model: existing TCAD device, process, and structure command decks can be executed directly through `simtcad run` or `simtcad.compat.Session` without manual rewriting. All parsers are clean-room implementations based exclusively on publicly documented TCAD syntax conventions.

## Supported Input Formats

| Format | Extension / Signature | Loader Kind | Execution Path |
|---|---|---|---|
| Native SimTCAD TOML | `.toml` | `toml` | `FlowRunner.run_toml` |
| Native Device Deck | `.otd` | `otd` | `FlowRunner.run_native` |
| Native Process Deck | `.otp` | `otp` | `run_process_deck` (1D/2D) |
| Block-structured Device Deck | `.cmd` (`Electrode`/`Physics`/`Solve`) | `external_device` | `parse_device_deck` → `convert` → `FlowRunner` |
| Line-oriented Device Deck | `.in` (`go <device-simulator>`, `x.mesh`, `region`, `electrode`, `doping`, `models`, `solve`) | `atlas_in` | `parse_atlas_deck` → `atlas_to_toml` → `FlowRunner` |
| Process Command Deck (1D/2D) | `*_fps.cmd` (`line`, `init`, `mask`, `photo`, `deposit`, `etch`, `implant`, `diffuse`, `struct`) | `external_process` | `run_process_subset_deck` (1D or 2D `ProcessState2D`) |
| Line-oriented Process Deck (1D/2D) | `.in` (`go <process-simulator>`, `line`, `init`, `deposit`, `etch`, `implant`, `diffus`, `extract`) | `athena_in` | `run_athena_deck` (1D or 2D `ProcessState2D`) |
| Standalone Structure Script | `*_dvs.cmd` (`(geo:create-rectangle ...)`-style geometry statements), `.ots` | `structure` | `load_sde_structure` → `Structure2D` + `Mesh2D` + Python script + optional VTK `.vtu` |

## Examples

```bash
# Run a line-oriented device deck (.in) directly with parameter override
simtcad run diode.in -p VMAX=0.7 --export-plt --export-vtk

# Run a 1D or 2D line-oriented process deck (.in)
simtcad run nmos_process.in -o results

# Load a standalone Scheme-style structure deck and export VTK mesh + reproducible Python script
simtcad run structure_dvs.cmd -p Lg=1.0 --export-vtk
```

## Output Compatibility

- **CSV**: standard tabular curves (`export_csv`)
- **DF-ISE plain-text curve (`.plt`)**: round-trip readable via `export_plt` / `read_plt`
- **VTK XML (`.vtu`) and legacy (`.vtk`)**: 2D and 3D fields directly viewable in ParaView, VisIt, or PyVista
