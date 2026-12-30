# SimTCAD Deck Triage Tool

**English** | [한국어](triage_ko.md)


This tool reads a commercial TCAD workbench project or a folder of decks and **runs with SimTCAD every simulation that SimTCAD can run, while singling out, with reasons, only those runs that genuinely need a commercial TCAD licence**.

> Only the block structure of commercial TCAD input files is read, for interoperability-oriented classification. No commercial code or manual text is used.

## Usage

~~~bash
# Classification only (default, dry run): builds converted decks and writes reports, but does not simulate
simtcad triage ./tcad_projects -o triage_out

# Actually compute the runs that SimTCAD can handle (4 parallel jobs, 600 s limit per run)
simtcad triage ./tcad_projects --run --jobs 4 --timeout 600 -o triage_out
~~~

The input can be a single TCAD project, a folder containing several projects (a TCAD project database), or loose deck files and folders.

## Processing flow

1. **Scan** (triage/deck_project.py): if gtree.dat is present, the tool chain and experiment tree are read to reconstruct the parameters of each node, and `@param@` / `@<expression>@` substitutions are applied to the tool templates (label_des.cmd, label_dvs.cmd, label_fps.cmd). If preprocessed pp<N>_*.cmd files exist, they are used first. If there is no gtree.dat, the decks in the folder are grouped with the n<N>_des.log/.plt results. Result files (.plt/.tdr), success status and wall-clock time from the logs are read as well.
2. **Feature extraction** (triage/deck_device.py): equations, mobility and recombination models, traps, polarisation, heterointerfaces, incomplete ionisation, tunnelling, quantum corrections, self-heating, optics, analysis type (Quasistationary/Transient/ACCoupled), contact type (Schottky, etc.) and mixed mode are extracted from the File/Electrode/Physics/Math/Solve/System blocks. Structure inputs are checked for 2D/3D and materials, and process inputs for process steps.
3. **Capability table** (triage/capabilities.py): each feature is marked supported / approximated / unsupported.
4. **Decision** (triage/decide.py): one of the categories below is assigned.
5. **Conversion and execution** (triage/convert.py, triage/runner.py): runs assigned to SimTCAD are converted to TOML decks and, with `--run`, executed in a process pool. Conversion failures, timeouts and convergence failures are promoted to UNSUPPORTED with a reason of the form "SimTCAD failure: …".
6. **Calibration comparison** (triage/calibrate.py): if an existing .plt result is available for the same run, Vth (constant-current method), SS, the Ion/Ioff ratio and the RMS error of the log current (in decades) are compared, and a confidence level (high/medium/low) is recorded.
7. **Reports** (triage/report.py): Markdown/HTML reports (with Plotly bar charts), CSV, JSON and a batch list of runs that need a commercial licence.

## Categories

| Category | Meaning |
|---|---|
| RUN_SIMTCAD | SimTCAD supports all features |
| RUN_SIMTCAD_WITH_CAVEAT | Can be run with approximate models (for example Lombardi surface mobility not included, Boltzmann instead of Fermi statistics, default values used because structure parameters were not found) |
| UNSUPPORTED | Contains unsupported physics, or the SimTCAD run failed. The blocking features, the required licence features and the reason are recorded |
| HAVE_RESULT | The condition would need a commercial licence, but an existing .plt result for the same condition is already available, so it need not be rerun |
| STRUCTURE_ONLY | Structure-generation node of the structure editor. Not a device simulation, so excluded from the licence decision |

Duplicate handling: if decks are identical after substitution, only one representative is computed and the others are linked through `duplicate_of`. Decks that differ only in numbers (same physics, different parameters) are grouped into a `physics_group`, and the batch size is recorded.

## Capability table

| Feature | Status | Notes |
|---|---|---|
| Poisson + electron/hole continuity equations, quasi-stationary DC sweeps | supported | |
| Mobility: constant, doping-dependent (Caughey–Thomas), high-field saturation (Canali) | supported | |
| Mobility: Lombardi/Enormal, IALMob, PhuMob, etc. | approximated | Surface-scattering degradation not included |
| SRH, Auger recombination | supported | Doping/temperature-dependent lifetimes are approximated |
| Polarisation charge, heterointerface thermionic emission, traps (steady state), incomplete ionisation, Schottky contacts, AlGaN mole fraction | supported | See [GaN HEMT](../models/gan_hemt.md) |
| Fermi–Dirac statistics, band-gap narrowing | approximated | Boltzmann statistics, BGN not included |
| Transient analysis, trap dynamics, AC small signal | supported | See [transient](../models/transient.md) |
| Impact ionisation (breakdown), band-to-band tunnelling, trap-assisted tunnelling, gate tunnelling | supported | See [breakdown](../models/breakdown.md) and [tunnelling](../models/tunneling.md); validation status is given per model |
| Self-heating / thermal electrodes | in development | Lattice heat equation implemented; electrothermal coupling not yet validated |
| Optical generation | in development | Thin-film optics and optical generation for solar cells and LEDs |
| Hydrodynamic transport, quantum corrections, radiation effects | unsupported | Roadmap |
| Mixed-mode circuits, current/charge boundary electrodes | unsupported | Roadmap (circuit coupling is part of the planned DTCO flow) |
| 3D device simulation | supported | See [3D solver](../models/solver3d.md); 3D process simulation is not supported |
| Process-deck process simulation | partly supported | 1D/2D implant, diffusion and oxidation and a standard process-deck subset (see [process](../models/process.md)); 3D process and etch/deposition topography are not supported |
| Structure-editor structures | excluded from the licence decision | Not dropped: these nodes only build geometry, which SimTCAD reads as the structure input of device runs |

GaN decisions: the classification treats GaN features as supported. However, if the installed code has no GaN solver (before the merge), the dry run marks the run as "conversion deferred", and with `--run` it is promoted to UNSUPPORTED because it cannot be executed. After the merge, such runs are converted and executed automatically.

## Licence-time estimation

- The commercial TCAD time of each run is taken from the wall-clock time in its log (or from .sta if absent); if neither exists, the average over runs that have logs is used (or 1800 s if there are none).
- The "time replaceable by SimTCAD" is the sum of the times of RUN_SIMTCAD and RUN_SIMTCAD_WITH_CAVEAT runs.
- The list of runs needing a licence shows seat-hours per feature and the waiting time obtained by dividing by the number of available seats. The default seat counts are 1 each for device, hetero, traps and parallel, and 3 for structure.
- Priority: runs that failed in SimTCAD first, then larger physics batches, then shorter runs.

## Output files

| File | Content |
|---|---|
| triage_report.md / .html, triage_report_ko.md | Reports (English and Korean) |
| triage_runs.csv / .json | Per-run category, reason, converted deck, run result, calibration result |
| unsupported_runs.sh | List of runs that need a commercial licence, in priority order (commands are only shown with echo) |
| decks/*.toml | Converted SimTCAD decks |
| runs/ | Results of `--run` executions |

## Integration with tcadctl

The scanner works independently of tcadctl. To use a tcadctl index, build a list of `triage.deck_project.Run` objects and pass it to `run_triage(opts, runs=...)` (RunIndex protocol).

## Limitations

- Structure conversion is template based. SimTCAD can only generate diode, planar MOSFET and depletion-mode/p-GaN gate HEMT templates, so arbitrary geometries such as field plates or recesses are either approximated by a template or fail conversion.
- Structure parameters (tox, Lg, doping) are inferred from TCAD project parameter names and `define` statements in the structure input. If they are not found, defaults are used and a caveat is attached. They may differ from the real geometry, so check the calibration comparison.
- For decks that sweep several electrodes in sequence, only the last sweep is reproduced; the others are fixed at their final bias.
- Deck parsing assumes the usual block structure. Decks whose physics changes through Tcl variables or conditionals may not be parsed completely, and unknown keywords are treated conservatively as approximations.
- Until validation on a real laboratory TCAD project database, the tool has been tested only with synthetic examples.
