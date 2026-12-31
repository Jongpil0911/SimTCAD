"""Generate small synthetic commercial-TCAD-style projects for triage tests (original content).

The generated files are written next to this script when the tests run and are not
committed.  The following constants are input-format keywords (see simtcad.triage._deckfmt).
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

_DEV = "sdevice"  # input-format keyword
_STR = "sde"  # input-format keyword
_GEO = "sdegeo:"  # input-format keyword
_DR = "sdedr:"  # input-format keyword

DIODE = """# Si PN diode reverse/forward sweep (synthetic fixture)
File {
  Grid = "n@node@_msh.tdr"
  Current = "n@node@_des.plt"
}
Electrode {
  { Name="anode"   Voltage=0.0 }
  { Name="cathode" Voltage=0.0 }
}
Physics {
  Temperature = 300
  Mobility ( DopingDependence )
  Recombination ( SRH )
}
Math { Iterations = 30 }
Solve {
  Coupled { Poisson }
  Coupled { Poisson Electron Hole }
  Quasistationary ( InitialStep=0.01 MaxStep=0.05
    Goal { Name="anode" Voltage=@Va@ } ) { Coupled { Poisson Electron Hole } }
}
"""

DIODE_STRUCT = """; Si PN diode structure (synthetic fixture)
(""" + _GEO + """create-rectangle (position 0 0 0) (position 2.0 0.5 0) "Silicon" "R.Si")
(""" + _DR + """define-constant-profile "P" "BoronActiveConcentration" @Na@)
(""" + _DR + """define-constant-profile "N" "PhosphorusActiveConcentration" @Nd@)
(""" + _GEO + """define-contact-set "anode")
(""" + _GEO + """define-contact-set "cathode")
"""

MOSFET = """# Planar n-MOSFET Id-Vg (synthetic fixture)
File { Grid = "n@node@_msh.tdr"  Current = "n@node@_des.plt" }
Electrode {
  { Name="source" Voltage=0.0 }
  { Name="drain"  Voltage=0.0 }
  { Name="gate"   Voltage=0.0 }
  { Name="bulk"   Voltage=0.0 }
}
Physics {
  Mobility ( DopingDependence HighFieldSaturation )
  Recombination ( SRH Auger )
  EffectiveIntrinsicDensity ( NoBandGapNarrowing )
}
Physics (Material="Oxide") { }
Solve {
  Coupled { Poisson Electron Hole }
  Quasistationary ( Goal { Name="drain" Voltage=0.05 } ) { Coupled { Poisson Electron Hole } }
  Quasistationary ( Goal { Name="gate" Voltage=@Vg@ } ) { Coupled { Poisson Electron Hole } }
}
"""

MOSFET_STRUCT = """; planar MOSFET (synthetic fixture)
(define Lg @Lg@)
(define tox 0.015)
(""" + _GEO + """create-rectangle (position 0 0 0) (position 2.0 0.8 0) "Silicon" "R.Sub")
(""" + _GEO + """create-rectangle (position 0.5 0.8 0) (position 1.5 0.815 0) "Oxide" "R.Ox")
(""" + _GEO + """define-contact-set "source")
(""" + _GEO + """define-contact-set "drain")
(""" + _GEO + """define-contact-set "gate")
(""" + _GEO + """define-contact-set "bulk")
"""

MOSFET_LOMBARDI = MOSFET.replace("Mobility ( DopingDependence HighFieldSaturation )",
                                 "Mobility ( DopingDependence Enormal HighFieldSaturation )\n  Fermi")

HEMT = """# AlGaN/GaN HEMT Id-Vg (synthetic fixture)
File { Grid = "n@node@_msh.tdr"  Current = "n@node@_des.plt" }
Electrode {
  { Name="source" Voltage=0.0 }
  { Name="drain"  Voltage=0.0 }
  { Name="gate"   Voltage=0.0 Schottky Workfunction=5.15 }
}
Physics {
  Fermi
  Mobility ( DopingDependence HighFieldSaturation )
  Recombination ( SRH )
}
Physics (MaterialInterface="AlGaN/GaN") {
  Thermionic
  Piezoelectric_Polarization ( activation = 1.0 )
}
Physics (Material="GaN") {
  Traps ( (Acceptor Level EnergyMid=0.5 FromMidBandGap Conc=@Nt@) )
}
Solve {
  Coupled { Poisson Electron Hole }
  Quasistationary ( Goal { Name="drain" Voltage=0.1 } ) { Coupled { Poisson Electron Hole } }
  Quasistationary ( Goal { Name="gate" Voltage=@Vg@ } ) { Coupled { Poisson Electron Hole } }
}
"""

HEMT_STRUCT = """; AlGaN/GaN HEMT stack (synthetic fixture)
(""" + _GEO + """create-rectangle (position 0 0 0) (position 4.0 0.8 0) "GaN" "R.Buffer")
(""" + _GEO + """create-rectangle (position 0 0.8 0) (position 4.0 0.822 0) "AlGaN" "R.Barrier")
(""" + _GEO + """define-contact-set "source")
(""" + _GEO + """define-contact-set "drain")
(""" + _GEO + """define-contact-set "gate")
"""

TRANSIENT = MOSFET.replace(
    '  Quasistationary ( Goal { Name="gate" Voltage=@Vg@ } ) { Coupled { Poisson Electron Hole } }',
    '  Transient ( InitialTime=0 FinalTime=@tp@ InitialStep=1e-12 MaxStep=1e-9 ) { Coupled { Poisson Electron Hole } }',
)

BV = MOSFET.replace("Recombination ( SRH Auger )", "Recombination ( SRH Auger Avalanche(GradQuasiFermi) )").replace(
    'Goal { Name="drain" Voltage=0.05 }', 'Goal { Name="drain" Voltage=@Vd@ }')

MOS3D_STRUCT = """; 3D MOSFET (synthetic fixture)
(""" + _GEO + """create-cuboid (position 0 0 0) (position 2.0 0.8 1.0) "Silicon" "R.Sub")
(""" + _GEO + """define-contact-set "source")
(""" + _GEO + """define-contact-set "drain")
(""" + _GEO + """define-contact-set "gate")
"""

PROCESS_DECK = """# NMOS process flow (synthetic fixture)
line x location= 0.0 spacing= 0.1 tag= top
line x location= 1.0 spacing= 0.1 tag= bottom
region Silicon xlo= top xhi= bottom
init concentration= 1e16 field= Boron
deposit oxide thickness= 0.01
implant Boron dose= 1e13 energy= 30
diffuse temperature= 1000 time= 10
struct tdr= n@node@
"""

OK_LOG = """Reading command file
wallclock time: {wall:.1f} s
External device simulation finished
********************************* Good Bye ! *********************************
"""


def plt(path: Path, names: list[str], rows: list[list[float]]) -> None:
    body = "\n".join(" ".join(f"{v:.8e}" for v in row) for row in rows)
    ds = " ".join(f'"{n}"' for n in names)
    path.write_text(f"DF-ISE text\n\nInfo {{\n  datasets = [ {ds} ]\n}}\n\nData {{\n{body}\n}}\n")


def gtree(flow: list[str], tree: list[str]) -> str:
    return ("# synthetic gtree\n# --- simulation flow\n" + "\n".join(flow) +
            "\n\n# --- variables\n\n# --- scenarios and parameter specs\nscenario default x \"\"\n\n"
            "# --- simulation tree\n" + "\n".join(tree) + "\n")


def project(name: str, files: dict[str, str]) -> Path:
    d = HERE / name
    d.mkdir(parents=True, exist_ok=True)
    for fn, content in files.items():
        (d / fn).write_text(content)
    return d


def main() -> None:
    # diode: structure + device steps, two anode voltages
    project("si_diode", {
        "gtree.dat": gtree(
            [_STR + '  ' + _STR + '  ""  {}', _STR + '  Na  "1e16"  {1e16}', _STR + '  Nd  "1e16"  {1e16}',
             'Diode  ' + _DEV + '  ""  {}', 'Diode  Va  "0.7"  {0.7 0.5}'],
            ["0 1 0 {} {default} 0", "1 2 1 {1e16} {default} 0", "2 3 2 {1e16} {default} 0",
             "3 4 3 {} {default} 0", "4 5 4 {0.7} {default} 0", "4 6 4 {0.5} {default} 0"]),
        "structure_dvs.cmd": DIODE_STRUCT,
        "Diode_des.cmd": DIODE,
    })
    # mosfet sweep of Lg, plus one with existing result
    d = project("si_mosfet", {
        "gtree.dat": gtree(
            [_STR + '  ' + _STR + '  ""  {}', _STR + '  Lg  "1.0"  {1.0 0.5}', _STR + '  Na  "1e17"  {1e17}',
             'IdVg  ' + _DEV + '  ""  {}', 'IdVg  Vg  "2.0"  {2.0}'],
            ["0 1 0 {} {default} 0", "1 2 1 {1.0} {default} 0", "1 6 1 {0.5} {default} 0",
             "2 3 2 {1e17} {default} 0", "2 7 6 {1e17} {default} 0",
             "3 4 3 {} {default} 0", "3 8 7 {} {default} 0",
             "4 5 4 {2.0} {default} 0", "4 9 8 {2.0} {default} 0"]),
        "structure_dvs.cmd": MOSFET_STRUCT,
        "IdVg_des.cmd": MOSFET,
        "Lombardi_des.cmd": MOSFET_LOMBARDI,
    })
    (d / "n5_des.log").write_text(OK_LOG.format(wall=42.0))
    # mosfet with lombardi: separate project sharing nothing
    project("si_mosfet_lombardi", {
        "IdVg_des.cmd": MOSFET_LOMBARDI.replace("@Vg@", "2.0"),
        "structure_dvs.cmd": MOSFET_STRUCT.replace("@Lg@", "1.0"),
    })
    project("gan_hemt", {
        "gtree.dat": gtree(
            [_STR + '  ' + _STR + '  ""  {}', 'H_IdVg  ' + _DEV + '  ""  {}', 'H_IdVg  Vg  "-6.0"  {-6.0}',
             'H_IdVg  Nt  "1e17"  {1e17 5e17}'],
            ["0 1 0 {} {default} 0", "1 2 1 {} {default} 0", "2 3 2 {-6.0} {default} 0",
             "3 4 3 {1e17} {default} 0", "3 5 3 {5e17} {default} 0"]),
        "structure_dvs.cmd": HEMT_STRUCT,
        "H_IdVg_des.cmd": HEMT,
    })
    project("mos_transient", {"Tr_des.cmd": TRANSIENT.replace("@tp@", "1e-6").replace("@Vg@", "2.0"),
                              "structure_dvs.cmd": MOSFET_STRUCT.replace("@Lg@", "1.0")})
    d = project("mos_bv", {"BV_des.cmd": BV.replace("@Vd@", "60").replace("@Vg@", "0.0"),
                           "structure_dvs.cmd": MOSFET_STRUCT.replace("@Lg@", "1.0")})
    # BV with an existing successful result -> HAVE_RESULT
    d2 = project("mos_bv_done", {"BV_des.cmd": BV.replace("@Vd@", "80").replace("@Vg@", "0.0"),
                                 "structure_dvs.cmd": MOSFET_STRUCT.replace("@Lg@", "1.0")})
    (d2 / "n3_des.log").write_text(OK_LOG.format(wall=900.0))
    plt(d2 / "n3_des.plt", ["drain OuterVoltage", "drain TotalCurrent"], [[0.0, 1e-12], [80.0, 1e-3]])
    project("mos_3d", {"IdVg_des.cmd": MOSFET.replace("@Vg@", "2.0"), "structure_dvs.cmd": MOS3D_STRUCT})
    project("nmos_process", {"nmos_fps.cmd": PROCESS_DECK.replace("@node@", "1")})


if __name__ == "__main__":
    main()
