"""Open-source semiconductor TCAD framework."""

__version__ = "0.1.0"
__author__ = "Jongpil Jeong"
__orcid__ = "0009-0003-5434-1601"

from simtcad.design import Structure2D, Region, DesignError, GeometryError
from simtcad import design
from simtcad.mixedmode import Circuit, circuit
from simtcad.api import (
    Device,
    SolveResult,
    SolverConfig,
    Structure,
    SweepResult,
    gan_hemt,
    load,
    mosfet,
    pmos,
    pn_diode,
    Measurement,
    Comparison,
    CalibrationResult,
    load_measurement,
    discover_measurements,
    convert_current,
    compare,
    calibrate,
)

__all__ = [
    "Structure2D",
    "Region",
    "DesignError",
    "GeometryError",
    "design",
    "Circuit",
    "circuit",
    "__version__",
    "__author__",
    "__orcid__",
    "Device",
    "Structure",
    "SolveResult",
    "SweepResult",
    "SolverConfig",
    "load",
    "pn_diode",
    "mosfet",
    "pmos",
    "gan_hemt",
    "Measurement",
    "Comparison",
    "CalibrationResult",
    "load_measurement",
    "discover_measurements",
    "convert_current",
    "compare",
    "calibrate",
]
