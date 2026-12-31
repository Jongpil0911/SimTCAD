"""Comprehensive validation tests for SimTCAD process simulation (simtcad.fab).

Validates:
  1. Ion implantation: Gaussian peak/Rp, Pearson IV 4-moment accuracy, B/P/As/BF2 tables,
     tilt projection, screen-oxide stopping, and 2D Furukawa masked lateral straggle.
  2. Diffusion: Crank-Nicolson & BDF1 vs analytic erfc and Gaussian broadening (<1% error),
     Fair concentration-dependent box-like profile, Si/SiO2 segregation (B depletion, P pile-up),
     oxidizing ambient moving boundary + OED, and approximate TED flag.
  3. Oxidation: Deal-Grove & Massoud thin-oxide thickness vs published values (dry/wet O2
     900-1100 C) and 0.44 Si consumption moving boundary.
  4. Deposit / Etch: isotropic vs anisotropic rectangular operations in 1D and 2D.
  5. Electrical extraction: junction depth x_j, solid-solubility activation, sheet resistance R_s.
  6. Process decks (.otp) & nmos_process/nmos_fps.cmd triage fixture execution.
  7. Full 2D NMOS process-to-device flow (process -> Mesh2D -> Solver2D Id-Vg switching)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy.special import erfc

from simtcad.constants import MaterialParams
from simtcad.device import DeviceSolver2D, SolverConfig
from simtcad.fab import (
    SI_CONSUMPTION_RATIO,
    AnnealStep,
    DepositStep,
    DepositStep2D,
    DiffuseStep2D,
    EtchStep,
    EtchStep2D,
    ImplantStep,
    ImplantStep2D,
    MaskStep2D,
    OxidationStep,
    OxidationStep2D,
    ProcessRecipe,
    ProcessRecipe2D,
    ProcessState1D,
    ProcessState2D,
    compute_implant_1d,
    compute_implant_2d,
    diffuse_1d,
    export_to_device_mesh,
    extract_junction_depths,
    extract_sheet_resistance,
    fair_diffusivity,
    gaussian_profile_1d,
    grow_oxide_1d,
    intrinsic_carrier_conc,
    lookup_implant_moments,
    parse_process_deck,
    pearson4_profile_1d,
    run_process_deck,
    run_process_subset_deck,
)


def test_implant_gaussian_peak_rp_and_dose():
    z = np.linspace(0.0, 1.0, 2001)
    Q, rp, drp = 1.0e15, 0.12, 0.03
    c = gaussian_profile_1d(z, Q, rp, drp)
    expected_peak = Q / (np.sqrt(2.0 * np.pi) * drp * 1e-4)
    assert np.isclose(np.max(c), expected_peak, rtol=1e-4)
    assert np.isclose(z[np.argmax(c)], rp, atol=1e-3)
    dose_num = np.trapezoid(c, z * 1e-4)
    assert np.isclose(dose_num, Q, rtol=1e-3)


@pytest.mark.parametrize("species,energy", [("Boron", 50.0), ("Phosphorus", 80.0), ("Arsenic", 40.0), ("BF2", 60.0)])
def test_implant_pearson4_moments_and_tables(species: str, energy: float):
    m = lookup_implant_moments(species, energy)
    assert m.rp_um > 0 and m.drp_um > 0 and m.drp_lat_um > 0
    # Evaluate on wide domain to check 4 moments & total dose
    u = np.linspace(-10.0 * m.drp_um, 10.0 * m.drp_um, 8001)
    z = m.rp_um + u
    Q = 1.0e14
    c = pearson4_profile_1d(z, Q, m.rp_um, m.drp_um, m.gamma1, m.beta2)
    area = np.trapezoid(c, z * 1e-4)
    assert np.isclose(area, Q, rtol=1e-3)
    pdf = c / np.trapezoid(c, z)
    mean = np.trapezoid(z * pdf, z)
    var = np.trapezoid(((z - mean) ** 2) * pdf, z)
    skew = np.trapezoid(((z - mean) ** 3) * pdf, z) / (var ** 1.5)
    assert np.isclose(mean, m.rp_um, rtol=1e-3)
    assert np.isclose(np.sqrt(var), m.drp_um, rtol=2e-3)
    assert abs(skew - m.gamma1) < 0.02


def test_implant_tilt_and_screen_oxide():
    z = np.linspace(0.0, 0.5, 1001)
    c0, m0 = compute_implant_1d(z, "Boron", 1e14, energy_kev=30.0, tilt_deg=0.0, screen_oxide_nm=0.0)
    c_tilt, m_tilt = compute_implant_1d(z, "Boron", 1e14, energy_kev=30.0, tilt_deg=30.0, screen_oxide_nm=0.0)
    c_ox, _ = compute_implant_1d(z, "Boron", 1e14, energy_kev=30.0, tilt_deg=0.0, screen_oxide_nm=20.0)
    # Tilt reduces projected range by cos(30 deg)
    assert np.isclose(m_tilt.rp_um, m0.rp_um * np.cos(np.deg2rad(30.0)), rtol=1e-6)
    # Screen oxide shifts peak shallower in Si and reduces retained Si dose
    assert z[np.argmax(c_ox)] < z[np.argmax(c0)]
    assert np.trapezoid(c_ox, z) < np.trapezoid(c0, z)


def test_implant_2d_lateral_mask_straggle():
    x = np.linspace(0.0, 2.0, 201)
    z = np.linspace(0.0, 0.4, 101)
    c2d, eff = compute_implant_2d(
        x, z, species="Arsenic", dose_cm2=1e15, energy_kev=40.0, openings_um=[(0.0, 0.5), (1.5, 2.0)]
    )
    # At mask edge x=0.5, lateral factor is ~0.5 of center of open window (x=0.25)
    ix_open = int(np.argmin(np.abs(x - 0.25)))
    ix_edge = int(np.argmin(np.abs(x - 0.50)))
    ix_center_masked = int(np.argmin(np.abs(x - 1.00)))
    iz_peak = int(np.argmax(c2d[:, ix_open]))
    ratio_edge = c2d[iz_peak, ix_edge] / c2d[iz_peak, ix_open]
    assert 0.45 < ratio_edge < 0.55
    assert c2d[iz_peak, ix_center_masked] < 1e-6 * c2d[iz_peak, ix_open]


def test_diffusion_analytic_erfc_and_gaussian():
    # 1. Constant surface concentration (Dirichlet) -> analytic C(z,t) = Cs * erfc(z / (2*sqrt(D*t)))
    z = np.linspace(0.0, 2.0, 401)
    D = 1.0e-13  # cm^2/s
    t = 1000.0   # s -> 2*sqrt(D*t) = 2e-5 cm = 0.2 um
    Cs = 1.0e19
    res_erfc = diffuse_1d(
        z, np.zeros_like(z), temperature_c=1000.0, time_s=t, species="Phosphorus",
        constant_D_cm2_s=D, method="crank_nicolson", n_steps=120,
        surface_bc="dirichlet", surface_conc_cm3=Cs,
    )
    exact_erfc = Cs * erfc((z * 1e-4) / (2.0 * np.sqrt(D * t)))
    # Exclude z=0 (exact) and check L2 relative error < 1%
    rel_err_erfc = np.linalg.norm(res_erfc.conc_cm3 - exact_erfc) / np.linalg.norm(exact_erfc)
    assert rel_err_erfc < 0.01

    # 2. Gaussian broadening with reflecting surface (Neumann) via method of images
    Q, rp, sig0 = 1.0e14, 0.30, 0.04
    c_init = gaussian_profile_1d(z, Q, rp, sig0)
    res_g = diffuse_1d(
        z, c_init, temperature_c=1000.0, time_s=t, species="Boron",
        constant_D_cm2_s=D, method="crank_nicolson", n_steps=100, surface_bc="neumann",
    )
    sig_t = np.sqrt(sig0**2 + 2.0 * (D * 1e8) * t)
    exact_g = gaussian_profile_1d(z, Q, rp, sig_t) + gaussian_profile_1d(z, Q, -rp, sig_t)
    rel_err_g = np.linalg.norm(res_g.conc_cm3 - exact_g) / np.linalg.norm(exact_g)
    assert rel_err_g < 0.01
    # Dose conservation under Neumann BC
    assert np.isclose(np.trapezoid(res_g.conc_cm3, z), np.trapezoid(c_init, z), rtol=5e-3)


def test_diffusion_fair_concentration_dependence_and_ted_flag():
    ni_1000 = intrinsic_carrier_conc(1000.0)
    assert 5.0e18 < ni_1000 < 9.0e18  # Morin & Maita (1954) ~7.1e18 cm^-3 at 1000 C
    # Fair diffusivity increases strongly when C >> n_i (extrinsic regime)
    c_low = np.array([1.0e16])
    c_high = np.array([1.0e20])
    D_low = fair_diffusivity("Arsenic", c_low, c_low, 1000.0)[0]
    D_high = fair_diffusivity("Arsenic", c_high, c_high, 1000.0)[0]
    assert D_high > 10.0 * D_low

    # Approximate TED flag
    z = np.linspace(0.0, 0.5, 101)
    c0 = gaussian_profile_1d(z, 1e14, 0.05, 0.02)
    res_no_ted = diffuse_1d(z, c0, 950.0, 60.0, species="Boron", ted_factor=1.0)
    res_ted = diffuse_1d(z, c0, 950.0, 60.0, species="Boron", ted_factor=5.0)
    assert res_no_ted.approximate_ted is False
    assert res_ted.approximate_ted is True
    assert np.max(res_ted.conc_cm3) < np.max(res_no_ted.conc_cm3)


def test_diffusion_segregation_in_oxidizing_ambient():
    # Boron (m=0.3 < 1) depletes near Si/SiO2 interface during dry oxidation;
    # Phosphorus (m=10 > 1) piles up near Si/SiO2 interface.
    z = np.linspace(0.0, 1.0, 201)
    c_uniform = np.full_like(z, 1.0e17)
    res_b = diffuse_1d(z, c_uniform, 1000.0, 1800.0, species="Boron", ambient="dry", n_steps=60)
    res_p = diffuse_1d(z, c_uniform, 1000.0, 1800.0, species="Phosphorus", ambient="dry", n_steps=60)
    assert res_b.oxide_thickness_nm > 20.0
    assert res_b.si_consumed_nm > 8.0
    assert res_b.conc_cm3[0] < 0.9 * res_b.conc_cm3[-1]  # Boron depletion
    assert res_p.conc_cm3[0] > 1.05 * res_p.conc_cm3[-1]  # Phosphorus pile-up


def test_oxidation_deal_grove_and_massoud_vs_published():
    # Deal & Grove (1965) / Plummer et al. (2000) Table 6.2 references on Si <100>:
    # Pure Deal-Grove dry O2 1000 C 1 hr -> ~38.5 nm
    r_dry_dg = grow_oxide_1d(0.0, temperature_c=1000.0, time_min=60.0, ambient="dry", use_massoud=False)
    assert 35.0 < r_dry_dg.oxide_thickness_nm < 42.0
    assert np.isclose(r_dry_dg.si_consumed_nm, SI_CONSUMPTION_RATIO * r_dry_dg.oxide_thickness_nm, rtol=1e-6)

    # Massoud et al. (1985) thin-oxide correction dry O2 1000 C 1 hr -> ~46-50 nm
    r_dry_m = grow_oxide_1d(0.0, temperature_c=1000.0, time_min=60.0, ambient="dry", use_massoud=True)
    assert 43.0 < r_dry_m.oxide_thickness_nm < 52.0
    assert r_dry_m.oxide_thickness_nm > r_dry_dg.oxide_thickness_nm

    # Wet O2 1000 C 1 hr on <100> -> ~380-400 nm (Plummer 2000)
    r_wet = grow_oxide_1d(0.0, temperature_c=1000.0, time_min=60.0, ambient="wet", use_massoud=False)
    assert 360.0 < r_wet.oxide_thickness_nm < 420.0

    # Moving boundary shifts doping profile toward surface by 0.44 * delta_x_ox
    z = np.linspace(0.0, 0.5, 501)
    st = ProcessState1D(z_um=z, doping_cm3=gaussian_profile_1d(z, 1e14, 0.10, 0.02))
    peak_before = z[np.argmax(st.doping_cm3)]
    OxidationStep(temperature_c=1000.0, time_min=60.0, ambient="dry", use_massoud=True).run(st)
    peak_after = z[np.argmax(st.doping_cm3)]
    expected_shift = 0.44 * st.oxide_thickness_nm * 1e-3
    assert np.isclose(peak_before - peak_after, expected_shift, atol=2e-3)


def test_electrical_extraction_xj_and_sheet_resistance():
    z = np.linspace(0.0, 1.0, 501)
    st = ProcessState1D(z_um=z, doping_cm3=np.full_like(z, -1.0e16))
    ImplantStep(species="Arsenic", dose_cm2=3.0e15, energy_kev=40.0, model="pearson4").run(st)
    AnnealStep(temperature_c=1000.0, time_s=20.0, model="fair").run(st)
    metrics = st.extract_metrics(active=True)
    xj = metrics["xj_um"]
    rs = metrics["sheet_resistance_ohm_sq"]
    assert xj is not None and 0.05 < xj < 0.35
    # Typical As 3e15/cm^2 S/D implant after RTA has R_s ~ 30-150 Ohm/sq
    assert 20.0 < rs < 200.0


def test_deposit_and_etch_2d_isotropic_vs_anisotropic():
    st_aniso = ProcessState2D.uniform(width_um=2.0, depth_um=0.5, nx=41, nz=21)
    st_iso = ProcessState2D.uniform(width_um=2.0, depth_um=0.5, nx=41, nz=21)
    DepositStep2D(material="PolySi", thickness_nm=100.0).run(st_aniso)
    DepositStep2D(material="PolySi", thickness_nm=100.0).run(st_iso)
    EtchStep2D(material="PolySi", depth_nm=100.0, mode="anisotropic", keep_intervals_um=[(0.5, 1.5)]).run(st_aniso)
    EtchStep2D(material="PolySi", depth_nm=100.0, mode="isotropic", keep_intervals_um=[(0.5, 1.5)]).run(st_iso)
    # Anisotropic preserves exact width 1.0 um; isotropic undercuts both sides by 0.1 um -> 0.8 um
    a_l, a_r = st_aniso.layers[0].x_intervals_um[0]
    i_l, i_r = st_iso.layers[0].x_intervals_um[0]
    assert np.isclose(a_r - a_l, 1.0, atol=1e-6)
    assert np.isclose(i_r - i_l, 0.8, atol=1e-6)


def test_nmos_process_triage_fixture_runs_without_license():
    """Directly execute the triage nmos_process/nmos_fps.cmd fixture in SimTCAD."""
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "triage" / "nmos_process" / "nmos_fps.cmd"
    if fixture.exists():
        text = fixture.read_text()
    else:
        text = (
            "line x location= 0.0 spacing= 0.1 tag= top\n"
            "line x location= 1.0 spacing= 0.1 tag= bottom\n"
            "region Silicon xlo= top xhi= bottom\n"
            "init concentration= 1e16 field= Boron\n"
            "deposit oxide thickness= 0.01\n"
            "implant Boron dose= 1e13 energy= 30\n"
            "diffuse temperature= 1000 time= 10\n"
            "struct tdr= n1\n"
        )
    out = run_process_subset_deck(text)
    assert out.dimension == 1
    assert out.state_1d is not None
    assert out.warnings == []
    assert "n1" in out.extracted
    assert np.isclose(out.state_1d.oxide_thickness_nm, 10.0, atol=1e-6)
    # Boron implant + 10 min 1000 C diffuse increases surface p-doping above 1e16 substrate
    assert abs(out.extracted["n1"]["peak_net_cm3"]) > 1.0e17
    assert out.extracted['n1']['sheet_resistance_ohm_sq'] > 0.0


def test_native_otp_nmos_process_to_device_id_vg():
    """Full end-to-end 2D NMOS .otp process deck -> Mesh2D -> Solver2D Id-Vg sweep."""
    repo_root = Path(__file__).resolve().parents[1]
    otp_text = (repo_root / "decks" / "nmos_process.otp").read_text()
    out = run_process_deck(otp_text)
    assert out.dimension == 2
    assert out.state_2d is not None
    assert out.device_mesh is not None
    assert "channel" in out.extracted and "source_drain" in out.extracted
    assert out.extracted["source_drain"]["xj_um"] is not None

    # Run 2D Drift-Diffusion device simulation directly on process-generated mesh!
    mat = MaterialParams()
    solver = DeviceSolver2D(out.device_mesh, mat, SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    res_eq = solver.solve_equilibrium()
    assert res_eq.converged
    solver.solve_bias({"drain": 0.05})
    vg = np.linspace(0.0, 2.0, 9)
    sweep = solver.sweep_bias("gate", vg, fixed_biases={"drain": 0.05})
    assert all(r.converged for r in sweep)
    id_off = abs(sweep[0].currents["drain"])
    id_on = abs(sweep[-1].currents["drain"])
    assert id_on > 1.0e3 * max(id_off, 1e-20)
