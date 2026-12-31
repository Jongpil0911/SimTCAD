"""Unit and physics validation tests for 2D transient drift-diffusion, SRH trap dynamics, and AC analysis."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy.special import erfinv

from simtcad.constants import MaterialParams
from simtcad.deck.parser import parse_device_deck
from simtcad.device.ac import (
    ACSolver2D,
    analytic_mosc_cv,
    build_mos_capacitor_2d,
)
from simtcad.device.solver2d import DeviceSolver2D, SolverConfig
from simtcad.device.transient import (
    ConstantWaveform,
    PiecewiseLinearWaveform,
    PulseWaveform,
    RampWaveform,
    TransientConfig,
    TransientSolver2D,
    TrapSpec,
)
from simtcad.flow.runner import run_deck_file
from simtcad.geom.mesh2d import build_mosfet_2d, build_pn_diode_2d


def test_waveforms_and_breakpoints() -> None:
    c = ConstantWaveform(0.5)
    assert c(0.0) == 0.5 and c(1e-6) == 0.5 and c.breakpoints() == []

    r = RampWaveform(v_start=0.0, v_end=2.0, t_start=1e-9, t_end=3e-9)
    assert r(0.0) == pytest.approx(0.0)
    assert r(2e-9) == pytest.approx(1.0)
    assert r(5e-9) == pytest.approx(2.0)
    assert r.breakpoints() == [1e-9, 3e-9]

    p = PulseWaveform(v_low=0.0, v_high=1.0, t_delay=1e-9, t_rise=1e-9, t_width=2e-9, t_fall=1e-9)
    assert p(0.5e-9) == pytest.approx(0.0)
    assert p(1.5e-9) == pytest.approx(0.5)
    assert p(3.0e-9) == pytest.approx(1.0)
    assert p(4.5e-9) == pytest.approx(0.5)
    assert p(6.0e-9) == pytest.approx(0.0)

    pwl = PiecewiseLinearWaveform(((0.0, 0.0), (1e-9, 1.0), (2e-9, -0.5)))
    assert pwl(0.5e-9) == pytest.approx(0.5)
    assert pwl(1.5e-9) == pytest.approx(0.25)
    assert pwl.breakpoints() == [0.0, 1e-9, 2e-9]


@pytest.mark.parametrize("method", ["bdf1", "tr_bdf2"])
def test_mosfet_gate_step_conservation_kcl_and_dc_limit(method: str) -> None:
    """Verify KCL, displacement charge conservation (int I_disp dt = dQ), and steady-state == DC."""
    mesh = build_mosfet_2d(
        L_gate_um=1.0, nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=5, ny_ox=3,
        workfunction_shift=-0.56,
    )
    mat = MaterialParams()
    cfg_dc = SolverConfig(mobility_model="caughey_thomas", enable_srh=True)

    s_dc = DeviceSolver2D(mesh, mat, cfg_dc)
    s_dc.solve_equilibrium()
    for vg in np.linspace(0.0, 1.0, 5):
        dc_end = s_dc.solve_bias({"drain": 0.05, "gate": float(vg), "source": 0.0, "bulk": 0.0})

    s_tr = DeviceSolver2D(mesh, mat, cfg_dc)
    wf_vg = RampWaveform(v_start=0.0, v_end=1.0, t_start=0.0, t_end=1.0e-9)
    t_cfg = TransientConfig(
        method=method, t_start=0.0, t_end=3.0e-8,
        dt_init=2.0e-11, dt_max=2.0e-9, rtol=1.0e-3,
    )
    res = s_tr.solve_transient(
        {"drain": 0.05, "gate": wf_vg, "source": 0.0, "bulk": 0.0},
        config=t_cfg,
        initialize_dc=True,
    )

    assert res.converged
    assert res.t[-1] == pytest.approx(3.0e-8, rel=1e-6)

    i_sum = sum(res.currents[c] for c in mesh.contacts)
    assert float(np.max(np.abs(i_sum))) < 1.0e-10

    int_ig = float(np.trapezoid(res.displacement_currents["gate"], res.t))
    dq_g = float(res.contact_charges["gate"][-1] - res.contact_charges["gate"][0])
    assert abs(dq_g) > 1.0e-13
    assert abs(int_ig - dq_g) / abs(dq_g) < 0.02

    assert res.currents["drain"][-1] == pytest.approx(dc_end.currents["drain"], rel=1e-3)


def test_diode_reverse_recovery_kingston_trend() -> None:
    """Verify p+-n diode turn-off exhibits reverse recovery and Kingston storage-time scaling."""
    mesh = build_pn_diode_2d(
        length_um=40.0, height_um=0.5, junction_um=4.0,
        Na=1.0e18, Nd=2.0e15, nx_half=35, ny=3,
    )
    mat = MaterialParams(tau_n=5.0e-8, tau_p=5.0e-8, mu_n0=1000.0, mu_p0=400.0)
    s0 = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    s0.solve_equilibrium()
    for v in np.linspace(0.1, 0.72, 7):
        res_f = s0.solve_bias({"anode": float(v), "cathode": 0.0})
    I_F = res_f.currents["anode"]
    assert I_F > 0.0

    t50_list = []
    ts_k_list = []
    t_sw = 2.0e-10
    for vr in (0.55, 0.40):
        s = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
        s.psi, s.n, s.p, s._initialized = s0.psi.copy(), s0.n.copy(), s0.p.copy(), True
        cfg = TransientConfig(
            method="tr_bdf2", t_start=0.0, t_end=8.0e-8,
            dt_init=2.0e-11, dt_max=2.0e-9, rtol=1.0e-3,
        )
        res = TransientSolver2D(s, config=cfg).run(
            {"anode": RampWaveform(0.72, vr, 0.0, t_sw), "cathode": 0.0},
            initialize_dc=False,
        )
        assert res.converged
        I_a, t = res.currents["anode"], res.t
        post = t >= t_sw + 2.0e-10
        i_min = int(np.argmin(I_a[post])) + int(np.argmax(post))
        I_R_peak = -I_a[i_min]
        assert I_R_peak > 0.5 * I_F
        idx_50 = np.where((t > t[i_min]) & (-I_a < 0.5 * I_R_peak))[0]
        assert len(idx_50) > 0
        t_50 = float(t[idx_50[0]] - t_sw)
        plat = (t >= t_sw) & (t <= t_sw + t_50)
        I_R_avg = -float(np.trapezoid(I_a[plat], t[plat]) / max(t[plat][-1] - t[plat][0], 1e-30))
        t_s_k = float(mat.tau_p * (erfinv(I_F / (I_F + I_R_avg)) ** 2))
        t50_list.append(t_50)
        ts_k_list.append(t_s_k)

    assert t50_list[1] < t50_list[0]
    assert 0.5 * ts_k_list[0] < t50_list[0] < 2.5 * ts_k_list[0]


def test_srh_trap_emission_vs_analytic_tau() -> None:
    """Validate SRH trap thermal emission time constant tau = 1/e_n for TR-BDF2 and BDF1."""
    mesh = build_pn_diode_2d(
        length_um=2.0, height_um=0.2, junction_um=1.0,
        Na=1.0e16, Nd=1.0e16, nx_half=16, ny=3,
    )
    mat = MaterialParams(tau_n=1.0e-7, tau_p=1.0e-7)
    trap = TrapSpec(
        name="E_trap", kind="acceptor", conc=1.0e13,
        energy_eV=0.35, ref="Ec", sigma_n=1.0e-15, sigma_p=1.0e-18,
    )
    cn, cp, en, ep = trap.rate_parameters(mat)
    assert (en / cn) * (ep / cp) == pytest.approx(mat.ni ** 2, rel=1e-10)
    tau_ref = 1.0 / en

    errs = {}
    for method in ("tr_bdf2", "bdf1"):
        s = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
        s.solve_equilibrium()
        for v in (-0.5, -1.0):
            s.solve_bias({"anode": v, "cathode": 0.0})
        x_si = mesh.x[s.si_nodes % mesh.nx]
        dep_idx = int(np.argmin(np.abs(x_si - 1.0e-4)))

        cfg = TransientConfig(
            method=method, t_start=0.0, t_end=4.0 * tau_ref,
            dt_init=0.03 * tau_ref, dt_max=0.15 * tau_ref,
            rtol=1.0e-4, save_snapshots=True,
        )
        res = TransientSolver2D(s, traps=[trap], config=cfg).run(
            {"anode": -1.0, "cathode": 0.0},
            initialize_dc=False,
            initial_ft=[np.ones(s.n_si, dtype=np.float64)],
        )
        assert res.converged
        ft_j = np.array([snap.ft[0][dep_idx] for snap in res.snapshots])
        ft_ex = np.exp(-res.t / tau_ref)
        mask = (res.t > 0.2 * tau_ref) & (res.t < 3.0 * tau_ref)
        slope, _ = np.polyfit(res.t[mask], np.log(ft_j[mask]), 1)
        tau_num = -1.0 / slope
        errs[method] = (abs(tau_num - tau_ref) / tau_ref, float(np.max(np.abs(ft_j - ft_ex))))

    assert errs["tr_bdf2"][0] < 0.005
    assert errs["tr_bdf2"][1] < 0.002
    assert errs["tr_bdf2"][1] < errs["bdf1"][1]


def test_ac_mosc_lf_and_hf_cv_vs_analytic() -> None:
    """Validate 2D MOS-C LF and HF C-V curves against analytic Poisson-Boltzmann/depletion theory."""
    mesh = build_mos_capacitor_2d(
        width_x_um=0.5, H_si_um=1.0, t_ox_nm=15.0, Na_sub=1.0e17,
        workfunction_shift=-0.56, nx=4, ny_ox=4, ny_si_surf=28, ny_si_bulk=14,
    )
    mat = MaterialParams(tau_n=1.0e-7, tau_p=1.0e-7)
    s = DeviceSolver2D(mesh, mat, SolverConfig(mobility_model="constant", enable_srh=True))
    ac = ACSolver2D(s)

    vg = np.linspace(-2.0, 2.0, 17)
    cv_lf = ac.sweep_cv("gate", vg, freq_hz=1.0e-4, reset_equilibrium=True)
    cv_hf = ac.sweep_cv("gate", vg, freq_hz=1.0e6, reset_equilibrium=True)
    assert cv_lf.converged and cv_hf.converged

    ref = analytic_mosc_cv(
        vg, Na=1.0e17, t_ox_cm=15.0e-7, area_cm2=0.5e-4,
        workfunction_shift=-0.56, mat=mat,
    )
    Cox = float(ref["Cox"][0])
    lf_err = float(np.max(np.abs(cv_lf.C - ref["C_lf"]) / Cox))
    hf_err = float(np.max(np.abs(cv_hf.C - ref["C_hf"]) / Cox))
    assert lf_err < 0.025
    assert hf_err < 0.015
    assert cv_lf.C[-1] > 0.92 * Cox
    assert cv_hf.C[-1] < 0.35 * Cox


def test_ac_mosfet_admittance_kcl_and_ft() -> None:
    """Verify indefinite admittance matrix KCL, reference invariance, and MOSFET f_T extraction."""
    mesh = build_mosfet_2d(
        L_gate_um=1.0, nx_sd=5, nx_ch=10, ny_si_surf=8, ny_si_bulk=5, ny_ox=3,
        workfunction_shift=-0.56,
    )
    s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="caughey_thomas", enable_srh=True))
    s.solve_equilibrium()
    for vd in np.linspace(0.2, 1.0, 5):
        s.solve_bias({"drain": float(vd), "gate": 1.5, "source": 0.0, "bulk": 0.0})

    pt = s.solve_ac(1.0e9, biases={"drain": 1.0, "gate": 1.5, "source": 0.0, "bulk": 0.0}, solve_dc=False)
    assert float(np.max(np.abs(np.sum(pt.Y, axis=0)))) < 1.0e-10
    assert float(np.max(np.abs(np.sum(pt.Y, axis=1)))) < 1.0e-10

    ac = ACSolver2D(s)
    ft = ac.extract_ft(
        {"drain": 1.0, "gate": 1.5, "source": 0.0, "bulk": 0.0},
        freqs_hz=np.logspace(6, 11, 16),
    )
    assert ft.gm_dc > 0.0
    assert ft.Cgg_lf > 0.0
    assert 1.0e9 < ft.fT_hz < 50.0e9
    assert abs(ft.fT_hz - ft.fT_quasistatic_hz) / ft.fT_quasistatic_hz < 0.15


def test_ac_trap_frequency_dispersion() -> None:
    """Verify traps respond at low AC frequency (omega << e_n) and freeze out at high frequency."""
    mesh = build_mos_capacitor_2d(
        width_x_um=0.5, H_si_um=1.0, t_ox_nm=15.0, Na_sub=1.0e17,
        workfunction_shift=-0.56, nx=3, ny_ox=3, ny_si_surf=16, ny_si_bulk=8,
    )
    trap = TrapSpec(
        name="midgap", kind="acceptor", conc=2.0e16,
        energy_eV=0.50, ref="Ec", sigma_n=1.0e-15, sigma_p=1.0e-15,
    )
    s = DeviceSolver2D(mesh, MaterialParams(), SolverConfig(mobility_model="constant", enable_srh=True))
    ac = ACSolver2D(s, traps=[trap])
    pt_lf = ac.solve_frequency(1.0, biases={"gate": 0.0, "bulk": 0.0}, ports=["gate"])
    pt_hf = ac.solve_frequency(1.0e8, biases={"gate": 0.0, "bulk": 0.0}, ports=["gate"], solve_dc=False)
    assert np.isfinite(pt_lf.c("gate", "gate")) and np.isfinite(pt_hf.c("gate", "gate"))
    assert pt_lf.c("gate", "gate") >= pt_hf.c("gate", "gate")


def test_deck_parser_and_runner_transient_and_ac(tmp_path: Path) -> None:
    """Verify .otd parsing of Transient, AC, and Traps blocks and end-to-end FlowRunner execution."""
    deck_text = """
    Workspace { name = "t_parse" device_type = "mosfet" }
    Terminal {
        gate { bias = 0.0, waveform = "ramp", v_start = 0.0, v_end = 1.0, t_start = 0.0, t_end = 1e-9 }
        drain { bias = 0.05 }
        source { bias = 0.0 }
        bulk { bias = 0.0 }
    }
    Traps {
        buf_c { kind = "acceptor", conc = 1e15, energy_eV = 0.45, ref = "Ec", sigma_n = 1e-15, sigma_p = 1e-15 }
    }
    Sequence {
        Equilibrium { Poisson }
        Transient(method="tr_bdf2", t_start=0.0, t_end=1e-7, dt_init=1e-12, dt_max=1e-8) {
            Coupled { Poisson Electron Hole }
        }
    }
    """
    ddeck = parse_device_deck(deck_text)
    assert "buf_c" in ddeck.traps
    assert ddeck.traps["buf_c"]["kind"] == "acceptor"
    assert ddeck.sequence[-1]["op"] == "Transient"

    repo_root = Path(__file__).resolve().parents[1]
    for deck_rel in ("decks/mos_transient.otd", "decks/mos_ac_cv.otd"):
        res = run_deck_file(repo_root / deck_rel, output_root=tmp_path)
        assert res.nodes[0].converged
        assert Path(res.nodes[0].csv_path).is_file()


def test_transient_inherits_mesh_bulk_traps_gan():
    """Transient/AC pick up the mesh BulkTrap definitions (GaN buffer traps) when traps=None."""
    from simtcad.device.transient import TransientSolver2D, TrapSpec, mesh_bulk_traps
    from simtcad.device.ac import ACSolver2D
    from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d

    mesh = build_gan_hemt_dmode_2d(N_trap_buf=1.0e17)
    assert mesh.bulk_traps
    solver = DeviceSolver2D(mesh)
    ts = TransientSolver2D(solver)
    assert len(ts.traps) == len(mesh.bulk_traps)
    assert isinstance(ts.traps[0], TrapSpec)
    assert ts.traps[0].region_ids == tuple(mesh.bulk_traps[0].region_ids)
    # traps restricted to the buffer region: some but not all semiconductor nodes carry traps
    nt = ts._compiled_traps[0].Nt_si
    assert np.any(nt > 0.0) and np.any(nt == 0.0)
    assert TransientSolver2D(solver, traps=[]).traps == []
    assert len(ACSolver2D(solver).traps) == len(mesh.bulk_traps)
    assert len(mesh_bulk_traps(mesh)) == len(mesh.bulk_traps)


def test_transient_gan_trap_rates_match_dc_model():
    """Steady-state occupancy from transient trap rates equals the DC GaN bulk-trap model."""
    from simtcad.device.physics import srh_trap_charge
    from simtcad.device.transient import TransientSolver2D
    from simtcad.geom.mesh2d import build_gan_hemt_dmode_2d

    mesh = build_gan_hemt_dmode_2d(N_trap_buf=1.0e17)
    solver = DeviceSolver2D(mesh)
    solver.solve_equilibrium()
    ts = TransientSolver2D(solver)
    ct = ts._compiled_traps[0]
    si = solver.si_nodes
    n = np.maximum(solver.n[si], 1e-30)
    p = np.maximum(solver.p[si], 1e-30)
    ft = (ct.cn * n + ct.ep) / (ct.cn * n + ct.en + ct.cp * p + ct.ep)
    bt = mesh.bulk_traps[0]
    et_ec = bt.energy_eV if bt.ref == "Ec" else solver.node_Eg[si] - bt.energy_eV
    rho, _, _ = srh_trap_charge(n, p, solver.node_Nc[si], solver.node_Nv[si], solver.node_Eg[si],
                                et_ec, 1.0, bt.sigma_n, bt.sigma_p, solver.V_T, kind=bt.kind)
    ft_dc = -rho if bt.kind == "acceptor" else 1.0 + rho
    active = ct.Nt_si > 0.0
    assert np.max(np.abs(ft[active] - ft_dc[active])) < 1e-9
