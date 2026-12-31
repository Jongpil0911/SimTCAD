"""Process simulation module (simtcad.fab): 1D/2D implantation, diffusion, oxidation, topography."""

from simtcad.fab.deck import (
    ProcessDeck,
    ProcessRunOutput,
    parse_process_deck,
    run_process_deck,
    run_process_subset_deck,
)
from simtcad.fab.diffusion import (
    DEFAULT_OED_FACTOR,
    FAIR_PARAMS,
    SEGREGATION_COEFF,
    DiffusionResult1D,
    arrhenius_diffusivity,
    diffuse_1d,
    diffuse_2d,
    fair_diffusivity,
    intrinsic_carrier_conc,
)
from simtcad.fab.electrical import (
    extract_junction_depths,
    extract_sheet_resistance,
    masetti_mobility_cm2_vs,
    solid_solubility_cm3,
)
from simtcad.fab.implant import (
    IMPLANT_TABLES,
    OXIDE_STOPPING_RATIO,
    ImplantMoments,
    compute_implant_1d,
    compute_implant_2d,
    gaussian_profile_1d,
    lateral_mask_factor,
    lookup_implant_moments,
    pearson4_profile_1d,
)
from simtcad.fab.oxidation import (
    SI_CONSUMPTION_RATIO,
    OxidationResult,
    deal_grove_coefficients,
    grow_oxide_1d,
    massoud_thin_oxide_rate_um_hr,
    oxide_growth_rate_um_hr,
)
from simtcad.fab.process import (
    AnnealStep,
    DepositStep,
    DepositStep2D,
    DiffuseStep,
    DiffuseStep2D,
    EtchStep,
    EtchStep2D,
    ImplantStep,
    ImplantStep2D,
    Layer2D,
    MaskStep2D,
    OxidationStep,
    OxidationStep2D,
    ProcessRecipe,
    ProcessRecipe2D,
    ProcessState1D,
    ProcessState2D,
    ViennaPSBridge,
    export_to_device_mesh,
)

__all__ = [
    "ProcessState1D", "ProcessState2D", "Layer2D",
    "OxidationStep", "OxidationStep2D",
    "ImplantStep", "ImplantStep2D",
    "AnnealStep", "DiffuseStep", "DiffuseStep2D",
    "DepositStep", "DepositStep2D",
    "EtchStep", "EtchStep2D",
    "MaskStep2D", "ProcessRecipe", "ProcessRecipe2D",
    "export_to_device_mesh", "ViennaPSBridge",
    "IMPLANT_TABLES", "OXIDE_STOPPING_RATIO", "ImplantMoments",
    "lookup_implant_moments", "gaussian_profile_1d", "pearson4_profile_1d",
    "lateral_mask_factor", "compute_implant_1d", "compute_implant_2d",
    "SI_CONSUMPTION_RATIO", "OxidationResult", "deal_grove_coefficients",
    "massoud_thin_oxide_rate_um_hr", "oxide_growth_rate_um_hr", "grow_oxide_1d",
    "FAIR_PARAMS", "SEGREGATION_COEFF", "DEFAULT_OED_FACTOR", "DiffusionResult1D",
    "intrinsic_carrier_conc", "fair_diffusivity", "arrhenius_diffusivity",
    "diffuse_1d", "diffuse_2d",
    "solid_solubility_cm3", "masetti_mobility_cm2_vs",
    "extract_junction_depths", "extract_sheet_resistance",
    "ProcessDeck", "ProcessRunOutput", "parse_process_deck",
    "run_process_deck", "run_process_subset_deck",
]
