# 07. SimTCAD Native Command Deck Format

**English** | [한국어](07_command_deck_format_ko.md)


In addition to modern TOML decks (`.toml`), SimTCAD provides its **own native command deck format**, designed so that engineers familiar with existing commercial TCAD workflows can use it naturally.

- **Device simulation deck (`.otd`)**: block-section based (`Workspace`, `Terminal`, `Models`, `Numerics`, `Output`, `Sequence`)
- **Structure definition deck (`.ots`)**: sequential-command based (`region`, `contact`, `profile`, `refine`, `build_mesh`)
- **Workbench parameter substitution**: supports `@param_name@` substitution (undefined parameters and syntax errors produce precise `Line, Col` diagnostic messages)

> All keywords and syntax are defined by SimTCAD's independently designed and implemented recursive-descent parser (`simtcad.deck.parser`); no commercial tool syntax or manual text is copied.

---

## 1. Structure deck (`.ots`) example

`decks/pn_diode_2d.ots`:

```text
# 2D Planar Silicon PN Junction Diode Structure Deck
region "silicon" material="Silicon" box=(0.0, 0.0, 2.0, 0.5)
contact "anode" kind="ohmic" edge="left"
contact "cathode" kind="ohmic" edge="right"
profile "p_well" species="Acceptor" conc=1.0e16 box=(0.0, 0.0, 1.0, 0.5)
profile "n_well" species="Donor" conc=1.0e16 box=(1.0, 0.0, 2.0, 0.5)
refine "junction_win" x=(0.8, 1.2) spacing=0.015
build_mesh nx_half=30 ny=5
```

| Command | Main arguments | Description |
|---|---|---|
| `region` | `material`, `box=(x0,y0,x1,y1)`, `thickness_nm`, `L_gate_um` | Defines semiconductor (`Silicon`) and insulator (`SiO2`) regions |
| `contact` | `kind="ohmic"\|"gate"`, `edge` | Defines the position and type of electrode boundary conditions |
| `profile` | `species="Acceptor"\|"Donor"`, `conc`, `box`/`depth` | Adds a uniform or analytic doping profile |
| `refine` | `x=(a,b)` / `y=(a,b)`, `spacing` | Mesh-refinement window at junctions or the channel surface |
| `build_mesh` | `nx_half`, `ny`, `nx_ch`, `ny_si_surf` | Requests generation of the 2D finite-volume mesh |

---

## 2. Device deck (`.otd`) example

`decks/mosfet_2d.otd`:

```text
Workspace {
    name = "mosfet_native"
    device_type = "mosfet"
    structure = "mosfet_2d.ots"
    workfunction_shift = -0.56
}

Terminal {
    source { bias = 0.0 }
    drain  { bias = 0.05 }
    gate   { bias = 0.0 }
    bulk   { bias = 0.0 }
}

Models {
    T = 300.0
    mobility_model = "caughey_thomas"
    enable_srh = true
}

Numerics {
    max_newton_iter = 60
    psi_tol = 1.0e-8
}

Output {
    Potential, ElectronDensity, HoleDensity
}

Sequence {
    Equilibrium { Poisson }
    Bias(terminal="drain", value=0.05)
    Ramp(terminal="gate", start=0.0, stop=2.0, steps=21) {
        Coupled { Poisson Electron Hole }
    }
}
```

---

## 3. Workbench `@param@` substitution and execution

```python
from simtcad.flow import run_deck_file

# Placeholders such as @NA@ and @TOX@ are substituted at run time
res = run_deck_file("decks/pn_diode_2d.otd", output_root="results", params={"NA": 2.0e16})
```

Or run directly from the CLI:

```bash
simtcad run decks/pn_diode_2d.otd -o results
simtcad run decks/mosfet_2d.toml -o results
```

---

## 4. Future plan: converter for existing TCAD deck formats

In roadmap Phases 1–2, a CLI converter (`simtcad import-deck`) is planned that parses structure and device command files written in existing commercial TCAD deck formats and maps them automatically to the SimTCAD `.ots`/`.otd` and `.toml` formats.
