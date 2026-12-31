# SimTCAD documentation

**English** | [한국어](README.ko.md)

## design/ — project design and planning (read in order)
- [01. SimTCAD Project Overview](design/01_overview.md)
- [02. System Architecture](design/02_architecture.md)
- [03. 3–5 Year Development Roadmap](design/03_roadmap.md)
- [04. Validation Plan](design/04_validation_plan.md)
- [05. TCAD Tool Feature Matrix](design/05_feature_matrix.md)
- [06. AI Design Agent and ML Surrogate Research Strategy](design/06_ai_ml_surrogate.md)
- [07. SimTCAD Native Command Deck Format](design/07_command_deck_format.md)
- [08. SimTCAD Multi-Language Architecture (Rust · C ABI · Python · TypeScript)](design/08_language_architecture.md)

## models/ — physical models: equations, validation, usage, limitations
- [Impact Ionisation and Breakdown Voltage](models/breakdown.md)
- [SimTCAD Fermi–Dirac Carrier Statistics Model (`statistics = "fermi"`)](models/fermi_dirac.md)
- [AlGaN/GaN HEMT Physics Models (SimTCAD)](models/gan_hemt.md)
- [SimTCAD Process Simulation Module (`simtcad.fab`)](models/process.md)
- [SimTCAD 3D Device Solver (DeviceSolver3D)](models/solver3d.md)
- [SimTCAD Transient Analysis, Trap Dynamics and AC Small-Signal Analysis](models/transient.md)
- [Band-to-Band Tunnelling, Trap-Assisted Tunnelling and Gate Tunnelling](models/tunneling.md)
- [Non-Volatile Memory Cell Design and Literature Validation](models/memory.md)
- [4H-SiC Power Devices](models/sic_power.md)
- [GaN Power HEMT Design](models/gan_power.md)
- [Self-Heating and Channel Thermal Resistance](selfheat.md)

## tools/ — workflow tools
- [SimTCAD Deck Triage Tool](tools/triage.md)
- [DTCO Flow: Device TCAD to BSIM4 and ngspice](tools/dtco.md)
- [Parallel Simulation Sweeps](tools/parallel.md)
- [Selective DEVSIM Capability Port](tools/devsim_port.md)
- [Mixed-Mode Device-Circuit Simulation](tools/mixed_mode.md)

Figures are in `figures/` and diagrams in `diagrams/`. The `.excalidraw` files can be opened and edited at excalidraw.com.
