"""SimTCAD DTCO module: 2D device TCAD -> BSIM4 compact model -> ngspice circuits."""

from simtcad.dtco.bsim4 import (
    BSIM4EvalResult,
    BSIM4FitResult,
    BSIM4ModelCard,
    FITTED_PARAM_NAMES,
    PARAM_DOCS,
    eval_bsim4_cv,
    eval_bsim4_iv,
    fit_bsim4,
)
from simtcad.dtco.circuits import (
    AnalyticVMResult,
    InverterTransientResult,
    InverterVTCResult,
    RingOscillatorResult,
    analytic_inverter_vm,
    build_inverter_transient_netlist,
    build_inverter_vtc_netlist,
    build_ring_oscillator_netlist,
    simulate_inverter_transient,
    simulate_inverter_vtc,
    simulate_ring_oscillator,
)
from simtcad.dtco.ngspice import (
    NgspiceRunResult,
    find_ngspice,
    ngspice_version,
    parse_wrdata,
    run_ngspice_batch,
)
from simtcad.dtco.plots import plot_bsim4_fit, plot_cmos_circuits
from simtcad.dtco.tcad_extract import MOSFETDataset, simulate_mosfet_dataset

__all__ = [
    "BSIM4EvalResult",
    "BSIM4FitResult",
    "BSIM4ModelCard",
    "FITTED_PARAM_NAMES",
    "PARAM_DOCS",
    "eval_bsim4_cv",
    "eval_bsim4_iv",
    "fit_bsim4",
    "AnalyticVMResult",
    "InverterTransientResult",
    "InverterVTCResult",
    "RingOscillatorResult",
    "analytic_inverter_vm",
    "build_inverter_transient_netlist",
    "build_inverter_vtc_netlist",
    "build_ring_oscillator_netlist",
    "simulate_inverter_transient",
    "simulate_inverter_vtc",
    "simulate_ring_oscillator",
    "NgspiceRunResult",
    "find_ngspice",
    "ngspice_version",
    "parse_wrdata",
    "run_ngspice_batch",
    "plot_bsim4_fit",
    "plot_cmos_circuits",
    "MOSFETDataset",
    "simulate_mosfet_dataset",
]
