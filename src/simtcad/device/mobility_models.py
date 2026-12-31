"""Advanced mobility, bandgap-narrowing and lifetime models for silicon.

All formulas come from the original publications (or from open-source
implementations that cite them); no commercial manual or code was used.

References
----------
* G. Masetti, M. Severi, S. Solmi, "Modeling of carrier mobility against carrier
  concentration in arsenic-, phosphorus-, and boron-doped silicon",
  IEEE Trans. Electron Devices 30(7), 764-769 (1983).
* D. B. M. Klaassen, "A unified mobility model for device simulation - I.
  Model equations and concentration dependence", Solid-State Electron. 35(7),
  953-959 (1992); Part II, Solid-State Electron. 35(7), 961-967 (1992).
* C. Lombardi, S. Manzini, A. Saporito, M. Vanzi, "A physically based mobility
  model for numerical simulation of nonplanar devices",
  IEEE Trans. CAD 7(11), 1164-1171 (1988).
* J. W. Slotboom, H. C. de Graaff, "Measurements of bandgap narrowing in Si
  bipolar transistors", Solid-State Electron. 19(10), 857-862 (1976).
* J. W. Slotboom, "The pn-product in silicon", Solid-State Electron. 20(4),
  279-283 (1977).
* J. A. del Alamo, S. Swirhun, R. M. Swanson, "Simultaneous measurement of hole
  lifetime, hole mobility and bandgap narrowing in heavily doped n-type
  silicon", IEDM Tech. Dig., 290-293 (1985).
* D. B. M. Klaassen, J. W. Slotboom, H. C. de Graaff, "Unified apparent bandgap
  narrowing in n- and p-type silicon", Solid-State Electron. 35(2), 125-129 (1992).
* J. G. Fossum, "Computer-aided numerical analysis of silicon solar cells",
  Solid-State Electron. 19(4), 269-277 (1976); J. G. Fossum, D. S. Lee,
  Solid-State Electron. 25(8), 741-747 (1982) (doping dependent SRH lifetime).
* S. Takagi, A. Toriumi, M. Iwase, H. Tango, "On the universality of inversion
  layer mobility in Si MOSFET's: Part I", IEEE Trans. Electron Devices 41(12),
  2357-2362 (1994).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Masetti (1983) doping-dependent bulk mobility
# ---------------------------------------------------------------------------

MASETTI_PARAMS: dict[str, dict[str, float]] = {
    # arsenic-doped n-Si (Table I)
    "electron_As": dict(mu_min1=52.2, mu_max=1417.0, mu_min2=43.4, Cr=9.68e16, Cs=3.43e20,
                        alpha=0.680, beta=2.00, Pc=0.0),
    # phosphorus-doped n-Si (Table I)
    "electron_P": dict(mu_min1=68.5, mu_max=1414.0, mu_min2=56.1, Cr=9.20e16, Cs=3.41e20,
                       alpha=0.711, beta=1.98, Pc=0.0),
    # boron-doped p-Si (Table I)
    "hole_B": dict(mu_min1=44.9, mu_max=470.5, mu_min2=29.0, Cr=2.23e17, Cs=6.10e20,
                   alpha=0.719, beta=2.00, Pc=9.23e16),
}


def masetti_mobility(
    Nd: np.ndarray,
    Na: np.ndarray,
    n_dopant: str = "As",
    T: float = 300.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Masetti et al. (1983) bulk mobility [cm^2/(V s)], N = N_D + N_A.

    Electrons (As or P):
        mu = mu_min1 + (mu_max - mu_min1)/(1 + (N/Cr)^alpha) - mu_min2/(1 + (Cs/N)^beta)
    Holes (B):
        mu = mu_min1*exp(-Pc/N) + mu_max/(1 + (N/Cr)^alpha) - mu_min2/(1 + (Cs/N)^beta)
    Lattice-limited terms scale as (T/300)^-2.5 (Klaassen 1992 Part II).
    """
    N = np.maximum(np.asarray(Nd, dtype=np.float64) + np.asarray(Na, dtype=np.float64), 1.0)
    pe = MASETTI_PARAMS["electron_P" if n_dopant.lower().startswith("p") else "electron_As"]
    ph = MASETTI_PARAMS["hole_B"]
    ts = (T / 300.0) ** -2.5
    mu_n = (
        pe["mu_min1"]
        + (pe["mu_max"] * ts - pe["mu_min1"]) / (1.0 + (N / pe["Cr"]) ** pe["alpha"])
        - pe["mu_min2"] / (1.0 + (pe["Cs"] / N) ** pe["beta"])
    )
    mu_p = (
        ph["mu_min1"] * np.exp(-ph["Pc"] / N)
        + (ph["mu_max"] * ts) / (1.0 + (N / ph["Cr"]) ** ph["alpha"])
        - ph["mu_min2"] / (1.0 + (ph["Cs"] / N) ** ph["beta"])
    )
    return np.maximum(mu_n, 1.0), np.maximum(mu_p, 1.0)


# ---------------------------------------------------------------------------
# Philips unified mobility (Klaassen 1992)
# ---------------------------------------------------------------------------

KLAASSEN_PARAMS: dict[str, float] = dict(
    mu_max_n=1417.0, mu_min_n=52.2, Nref1_n=9.68e16, alpha1_n=0.680, theta_n=2.285, m_n=1.0,
    mu_max_p=470.5, mu_min_p=44.9, Nref1_p=2.23e17, alpha1_p=0.719, theta_p=2.247, m_p=1.258,
    f_BH=3.828, f_CW=2.459, c_D=0.21, c_A=0.50, Nref_D=4.0e20, Nref_A=7.2e20,
    r1=0.7643, r2=2.2999, r3=6.5502, r4=2.3670, r5=-0.01552, r6=0.6478,
    s1=0.89233, s2=0.41372, s3=0.19778, s4=0.28227, s5=0.005978, s6=1.80618, s7=0.72169,
    PBH_ref=1.36e20, PCW_ref=3.97e13,
)


def philips_mobility(
    Nd: np.ndarray,
    Na: np.ndarray,
    n: np.ndarray,
    p: np.ndarray,
    T: float = 300.0,
    carrier_carrier: bool = True,
    params: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Klaassen (1992) Philips unified mobility [cm^2/(V s)].

    mu_L   = mu_max (300/T)^theta
    mu_DAh = mu_N (Nsc/Nsc_eff) (Nref1/Nsc)^alpha1 + mu_c ((n+p)/Nsc_eff)
    mu     = mu_DAh mu_L / (mu_DAh + mu_L)
    with the majority/minority impurity weighting G(P) and the electron-hole
    scattering factor F(P).  ``carrier_carrier=False`` drops the free-carrier
    contributions n and p.
    """
    k = dict(KLAASSEN_PARAMS)
    if params:
        k.update(params)
    Nd = np.maximum(np.asarray(Nd, dtype=np.float64), 0.0)
    Na = np.maximum(np.asarray(Na, dtype=np.float64), 0.0)
    n = np.maximum(np.asarray(n, dtype=np.float64), 0.0)
    p = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    if not carrier_carrier:
        n = np.zeros_like(n)
        p = np.zeros_like(p)
    Tn = T / 300.0

    def one(carrier: str) -> np.ndarray:
        if carrier == "n":
            mu_max, mu_min = k["mu_max_n"], k["mu_min_n"]
            Nref1, alpha1, theta = k["Nref1_n"], k["alpha1_n"], k["theta_n"]
            m_i, m_j = k["m_n"], k["m_p"]
        else:
            mu_max, mu_min = k["mu_max_p"], k["mu_min_p"]
            Nref1, alpha1, theta = k["Nref1_p"], k["alpha1_p"], k["theta_p"]
            m_i, m_j = k["m_p"], k["m_n"]
        mu_L = mu_max * Tn ** (-theta)
        mu_N = mu_max * mu_max / (mu_max - mu_min) * Tn ** (3.0 * alpha1 - 1.5)
        mu_c = mu_min * mu_max / (mu_max - mu_min) * Tn ** (-0.5)

        Z_D = 1.0 + 1.0 / (k["c_D"] + (k["Nref_D"] / np.maximum(Nd, 1.0)) ** 2)
        Z_A = 1.0 + 1.0 / (k["c_A"] + (k["Nref_A"] / np.maximum(Na, 1.0)) ** 2)
        N_D = Z_D * Nd
        N_A = Z_A * Na
        if carrier == "n":
            N_sc = np.maximum(N_D + N_A + p, 1.0)
            Z = Z_D
        else:
            N_sc = np.maximum(N_A + N_D + n, 1.0)
            Z = Z_A
        carriers = n + p
        P_BH = k["PBH_ref"] / np.maximum(carriers, 1.0) * m_i * Tn ** 2
        P_CW = k["PCW_ref"] * (Tn ** 3 / (Z ** 3 * N_sc)) ** (2.0 / 3.0)
        P = np.maximum(1.0 / (k["f_CW"] / P_CW + k["f_BH"] / np.maximum(P_BH, 1e-300)), 1e-300)
        G = (
            1.0
            - k["s1"] / (k["s2"] + (Tn / m_i) ** k["s4"] * P) ** k["s3"]
            + k["s5"] / ((m_i / Tn) ** k["s7"] * P) ** k["s6"]
        )
        F = (k["r1"] * P ** k["r6"] + k["r2"] + k["r3"] * m_i / m_j) / (
            P ** k["r6"] + k["r4"] + k["r5"] * m_i / m_j
        )
        F = np.maximum(F, 1e-6)
        if carrier == "n":
            N_eff = N_D + G * N_A + p / F
        else:
            N_eff = N_A + G * N_D + n / F
        N_eff = np.maximum(N_eff, 1.0)
        mu_DAh = mu_N * (N_sc / N_eff) * (Nref1 / N_sc) ** alpha1 + mu_c * (carriers / N_eff)
        return np.maximum(mu_DAh * mu_L / (mu_DAh + mu_L), 1.0)

    return one("n"), one("p")


# ---------------------------------------------------------------------------
# Lombardi (1988) surface mobility
# ---------------------------------------------------------------------------

LOMBARDI_PARAMS: dict[str, dict[str, float]] = {
    "electron": dict(B=4.75e7, C=1.74e5, tau=0.125, delta=5.82e14, gamma=2.0),
    "hole": dict(B=9.93e6, C=8.84e5, tau=0.0317, delta=2.05e14, gamma=2.0),
}


def lombardi_surface_mobility(
    mu_bulk_n: np.ndarray,
    mu_bulk_p: np.ndarray,
    E_perp: np.ndarray,
    N_total: np.ndarray,
    T: float = 300.0,
    params: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lombardi et al. (1988) surface mobility combined by Matthiessen's rule.

        mu_ac = B / E_perp + C * N_total^tau / (T * E_perp^(1/3))
        mu_sr = delta / E_perp^gamma
        1/mu  = 1/mu_bulk + 1/mu_ac + 1/mu_sr

    E_perp [V/cm] is the magnitude of the field component normal to the
    Si/SiO2 interface.  As E_perp -> 0 the surface terms diverge and mu -> mu_bulk.
    """
    prm = params or LOMBARDI_PARAMS
    E = np.maximum(np.abs(np.asarray(E_perp, dtype=np.float64)), 1.0)
    N = np.maximum(np.asarray(N_total, dtype=np.float64), 1.0)

    def one(mu_b: np.ndarray, q: dict[str, float]) -> np.ndarray:
        mu_ac = q["B"] / E + q["C"] * N ** q["tau"] / (T * E ** (1.0 / 3.0))
        mu_sr = q["delta"] / E ** q["gamma"]
        return 1.0 / (1.0 / np.maximum(mu_b, 1e-30) + 1.0 / mu_ac + 1.0 / mu_sr)

    return one(np.asarray(mu_bulk_n, dtype=np.float64), prm["electron"]), one(
        np.asarray(mu_bulk_p, dtype=np.float64), prm["hole"]
    )


# ---------------------------------------------------------------------------
# Bandgap narrowing
# ---------------------------------------------------------------------------

BGN_PARAMS: dict[str, dict[str, float]] = {
    # Slotboom & de Graaff (1976), Eq. (18)
    "slotboom": dict(Ebgn=9.0e-3, Nref=1.0e17, dEg0=0.0),
    # "OldSlotboom" parameter set: 1976 form with offset dEg0 = -15.95 meV
    "oldslotboom": dict(Ebgn=9.0e-3, Nref=1.0e17, dEg0=-15.95e-3),
    # Klaassen, Slotboom & de Graaff (1992) unified apparent BGN
    "klaassen": dict(Ebgn=6.92e-3, Nref=1.3e17, dEg0=-4.795e-3),
    # del Alamo, Swirhun & Swanson (1985)
    "delalamo": dict(Ebgn=18.7e-3, Nref=7.0e17, dEg0=0.0),
}


def bandgap_narrowing(N_total: np.ndarray, model: str = "slotboom") -> np.ndarray:
    """Apparent bandgap narrowing Delta Eg [eV] (>= 0) vs total doping [cm^-3]."""
    m = model.lower().replace("-", "").replace("_", "")
    N = np.maximum(np.asarray(N_total, dtype=np.float64), 1.0)
    if m in ("none", "off", ""):
        return np.zeros_like(N)
    if m not in BGN_PARAMS:
        raise ValueError(f"Unknown bandgap narrowing model: {model!r}")
    q = BGN_PARAMS[m]
    x = np.log(N / q["Nref"])
    if m == "delalamo":
        dEg = np.where(N > q["Nref"], q["dEg0"] + q["Ebgn"] * x, 0.0)
    else:
        dEg = q["dEg0"] + q["Ebgn"] * (x + np.sqrt(x * x + 0.5))
    return np.maximum(dEg, 0.0)


# ---------------------------------------------------------------------------
# Doping- and temperature-dependent SRH lifetime (Scharfetter relation)
# ---------------------------------------------------------------------------

SRH_DOPING_PARAMS: dict[str, float] = dict(
    tau_max_n=1.0e-5, tau_min_n=0.0, N_srh_n=1.0e16, gamma_n=1.0, alpha_n=1.5,
    tau_max_p=3.0e-6, tau_min_p=0.0, N_srh_p=1.0e16, gamma_p=1.0, alpha_p=1.5,
)


def srh_lifetime_doping(
    N_total: np.ndarray,
    T: float = 300.0,
    params: dict[str, float] | None = None,
    doping_dep: bool = True,
    temp_dep: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Scharfetter relation for SRH lifetimes [s] (Fossum 1976; Fossum & Lee 1982).

        tau(N, T) = tau_min + (tau_max(T) - tau_min) / (1 + (N / N_SRH)^gamma)
        tau_max(T) = tau_max(300 K) * (T / 300)^alpha
    """
    q = dict(SRH_DOPING_PARAMS)
    if params:
        q.update(params)
    N = np.maximum(np.asarray(N_total, dtype=np.float64), 0.0)
    out = []
    for c in ("n", "p"):
        tmax = q[f"tau_max_{c}"]
        if temp_dep:
            tmax = tmax * (T / 300.0) ** q[f"alpha_{c}"]
        tmin = q[f"tau_min_{c}"]
        if doping_dep:
            tau = tmin + (tmax - tmin) / (1.0 + (N / q[f"N_srh_{c}"]) ** q[f"gamma_{c}"])
        else:
            tau = np.full_like(N, tmax)
        out.append(tau)
    return out[0], out[1]


@dataclass(frozen=True)
class MobilityModelSpec:
    """Parsed mobility model selection."""

    bulk: str = "caughey_thomas"   # constant | caughey_thomas | masetti | philips
    surface: str = "none"          # none | lombardi
    high_field: bool = False       # Canali saturation on top
    carrier_carrier: bool = True   # Philips carrier-carrier scattering
    legacy: str = ""               # original name for legacy models (gan_*)


_LEGACY = {"gan_2deg", "gan_farahmand", "gan_canali"}


def parse_mobility_model(name: str) -> MobilityModelSpec:
    """Parse names such as 'lombardi', 'lombardi_canali', 'philips', 'masetti_canali'."""
    s = str(name).strip().lower()
    if s in _LEGACY:
        return MobilityModelSpec(legacy=s)
    if s == "canali":
        return MobilityModelSpec(bulk="caughey_thomas", high_field=True)
    if s in ("constant", "caughey_thomas"):
        return MobilityModelSpec(bulk=s)
    high = False
    for suf in ("_canali", "+canali", "_hfs"):
        if s.endswith(suf):
            high = True
            s = s[: -len(suf)]
    cc = True
    if s.endswith("_nocc"):
        cc = False
        s = s[: -len("_nocc")]
    surface = "none"
    if s.startswith("lombardi"):
        surface = "lombardi"
        s = s[len("lombardi"):].lstrip("_+") or "caughey_thomas"
    if s in ("constant", "caughey_thomas", "masetti", "philips", "klaassen"):
        bulk = "philips" if s == "klaassen" else s
        return MobilityModelSpec(bulk=bulk, surface=surface, high_field=high, carrier_carrier=cc)
    raise ValueError(f"Unknown mobility model: {name!r}")
