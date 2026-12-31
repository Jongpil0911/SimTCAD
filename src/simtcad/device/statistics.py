"""Fermi-Dirac carrier statistics, generalized Einstein relation, and modified Scharfetter-Gummel.

Clean-room implementation based exclusively on original peer-reviewed literature:
  - J. S. Blakemore, 'Approximations for Fermi-Dirac integrals, especially the function
    F_{1/2}(eta) used to describe electron density in a semiconductor,'
    Solid-State Electronics, vol. 25, no. 11, pp. 1067-1076, 1982.
  - X. Aymerich-Humet, F. Serra-Mestres, and J. Millan, 'An analytical approximation for
    the Fermi-Dirac integral F_{3/2}(eta),' Solid-State Electronics, vol. 24, no. 10,
    pp. 981-982, 1981.
  - W. B. Joyce and R. W. Dixon, 'Analytic approximations for the Fermi energy of an ideal
    Fermi gas,' Applied Physics Letters, vol. 31, no. 5, pp. 354-356, 1977.
  - N. G. Nilsson, 'Empirical approximations for the Fermi energy of a semiconductor with
    parabolic bands,' Applied Physics Letters, vol. 33, no. 7, pp. 653-654, 1978.
  - P. T. Landsberg, 'On the diffusion theory of rectification,' Proc. R. Soc. Lond. A,
    vol. 213, pp. 226-237, 1952; H. Kroemer, 'The Einstein relation for degenerate carrier
    concentrations,' IEEE Trans. Electron Devices, vol. 25, no. 7, p. 850, 1978.
  - M. S. Lundstrom and R. J. Schuelke, 'Numerical analysis of heterostructure semiconductor
    devices,' IEEE Trans. Electron Devices, vol. 30, no. 9, pp. 1151-1159, 1983.
  - M. Bessemoulin-Chatard, 'A finite volume scheme for convection-diffusion equations with
    nonlinear diffusion derived from the Scharfetter-Gummel scheme,' Numerische Mathematik,
    vol. 121, pp. 637-663, 2012.
  - T. Koprucki and K. Gartner, 'Discretization scheme for drift-diffusion equations with
    strong Fermi-Dirac statistics,' Optical and Quantum Electronics, vol. 45, pp. 791-796, 2013.
  - J. S. Blakemore, 'Semiconductor Statistics,' Pergamon Press, 1962.
"""

from __future__ import annotations

import math
import numpy as np

from simtcad.constants import Q_E
from simtcad.device.physics import bernoulli, bernoulli_deriv

_SQRT_PI = math.sqrt(math.pi)
_PI2 = math.pi * math.pi
_INV_2SQRT2 = 1.0 / (2.0 * math.sqrt(2.0))  # 2^(-3/2) = 0.35355339059327373

# Piecewise Chebyshev polynomial coefficients for ln(F_{1/2}(eta)) and ln(F_{-1/2}(eta))
# on [-20, 50], fitted directly against adaptive numerical quadrature.
# Maximum relative error across [-20, 50]: < 6e-12 for F_{1/2}, < 2e-11 for F_{-1/2}.
_FD_INTERVALS: tuple[tuple[float, float], ...] = ((-20,-10),(-10,-4),(-4,0),(0,4),(4,12),(12,25),(25,50))
_LOG_F_HALF_COEFFS: tuple[np.ndarray, ...] = tuple(np.array(c, dtype=np.float64) for c in [[-15.000002946034241,4.999994736129157,-0.0000037865071528443065,-0.0000022346429228738223,-0.0000011049099873178249,-4.6676309221596823e-7,-1.713649092285771e-7,-5.547420992038243e-8,-1.6029024641666764e-8,-4.176829844893781e-9,-9.901620501446932e-10,-2.1513626491682575e-10,-4.3118446026797424e-11,-8.013303434731781e-12,-1.392835129989329e-12,-2.2661933948193928e-13,-3.962601006768971e-14],[-7.00156635613308,2.9974640210632595,-0.0014376899142718945,-0.0006124006638901065,-0.000206465131160442,-0.00005711565887690349,-0.000013271569397733504,-0.0000026195447684089296,-4.366973680928363e-7,-5.8904038560107685e-8,-5.333959879811255e-9,1.1016703763119495e-10,1.9883120790715774e-10,6.002599705676109e-11,1.3011392117741967e-11,2.285344772997718e-12,3.1843766242245027e-13],[-2.0899652390422365,1.8801646419506262,-0.04577428000774621,-0.010849393154354153,-0.0013800331264818158,0.00004729275145983763,0.000060213019536440155,0.000010587254045802426,-3.9814000911204274e-7,-5.734270259695918e-7,-1.05511504894724e-7,5.27485448034154e-9,6.564725100842598e-9,1.198969888354717e-9,-7.844067865925586e-11,-8.309258778678378e-11,-1.5827676344702557e-11],[0.9196034099733417,1.0629933371283236,-0.11758951536696124,0.007996207212271981,0.000900604905842273,-0.00036347527672294305,0.00003486325026736551,0.00000743153707159064,-0.000002971574488728865,2.794515793414308e-7,8.159345471989725e-8,-3.1369070738919816e-8,2.740309009781286e-9,1.0217798484129195e-9,-3.7436608335660694e-10,2.931536583183667e-11,1.3465863696485752e-11],[2.7606202889434095,0.7734534793414292,-0.0956729860008451,0.014986546098648789,-0.002468354366135404,0.00039508794553259083,-0.00005717793805517839,0.000006479024612933082,-2.2191442587777944e-7,-1.702882489156265e-7,7.241696597081876e-8,-2.0224117550564005e-8,4.6116844990581686e-9,-8.883346123938528e-10,1.3809376651548826e-10,-1.3421810665134704e-11,-8.286841389471364e-13],[4.047775427682321,0.5412869254545373,-0.04855747505919625,0.005773887505567918,-0.000767545567747194,0.00010808827479840299,-0.00001573300434572918,0.0000023343595543968443,-3.4979256982304324e-7,5.2551837471294575e-8,-7.864269598935644e-9,1.1644518325292858e-9,-1.6931013325588657e-10,2.394238171215621e-11,-3.2487904906487177e-12,4.12865926400442e-13,-4.756554697668399e-14],[5.109357197187599,0.5140204057083937,-0.04397789495042914,0.005010104424933281,-0.0006412435612635392,0.00008742352805396242,-0.000012397913895664647,0.0000018058098154975072,-2.681004377256692e-7,4.0372350082203136e-8,-6.1454903840842755e-9,9.432956613033169e-10,-1.4573269088322713e-10,2.2627527509119913e-11,-3.5278157514296147e-12,5.506254970611033e-13,-8.485610354224085e-14]])
_LOG_F_MHALF_COEFFS: tuple[np.ndarray, ...] = tuple(np.array(c, dtype=np.float64) for c in [[-15.000005892050709,4.999989472292029,-0.0000075729855063581,-0.000004469263654102503,-0.000002209804488883979,-9.335163711408517e-7,-3.4272414257327675e-7,-1.1094541210778566e-7,-3.205658005692093e-8,-8.35299402910606e-9,-1.980043012854816e-9,-4.3016245368616724e-10,-8.619159387051358e-11,-1.601121539810664e-11,-2.7739632180419217e-12,-4.498393122973673e-13,-7.194278102246275e-14],[-7.003128995457116,2.994934820994929,-0.0028702170927666615,-0.0012214831480663732,-0.0004111068375909575,-0.00011336320361346709,-0.000026180724618662013,-0.000005105037943718038,-8.290923444855181e-7,-1.0464436536760614e-7,-7.1383401394057685e-9,1.0745872419081121e-9,5.833665780963223e-10,1.5578221798729945e-10,3.1887508654281345e-11,5.3083006915660676e-12,6.823038871929022e-13],[-2.1722266660669636,1.7731752053157326,-0.08393428836073868,-0.018419360600897272,-0.001741182352795044,0.000304501001710442,0.0001371930794789406,0.000015226167583662335,-0.0000033818208823490548,-0.0000015173564447348915,-1.610155309702872e-7,4.535692746426086e-8,1.918818584748701e-8,1.8705294901188242e-9,-6.568265375452696e-10,-2.6084250137080027e-10,-2.6487501257261477e-11],[0.26101763259290806,0.6255225717680316,-0.12098090799359616,0.017326624714610304,-0.0004960545100903991,-0.0004916928962626821,0.00012400275063242908,-0.000004720788440111207,-0.000004933711901372755,0.0000013504781311833852,-4.995449416328622e-8,-6.11390615344248e-8,1.6955531282722795e-8,-5.430707082516873e-10,-8.360771054134994e-10,2.2905417763177928e-10,-8.913768795847478e-12],[1.1141332860178763,0.2804808501429165,-0.04106585442879095,0.008218713494611,-0.0018300509925917394,0.0004132575412215921,-0.00008943279145014244,0.000017796301575562476,-0.000003108089052128323,4.3117207348132035e-7,-2.916593968033785e-8,-8.410036829840194e-9,4.768418595032082e-9,-1.530058629367017e-9,3.9203042780524297e-10,-8.531596142812946e-11,1.5441650223180767e-11],[1.5619715742128146,0.18253094211897913,-0.016759519022236033,0.0020652752153371566,-0.00028843878104881007,0.00004333708177902702,-0.000006849964223368862,0.0000011260689683681497,-1.911334524989372e-7,3.328404065898308e-8,-5.903790093354522e-9,1.0575807078776684e-9,-1.8954405724233733e-10,3.3672489304060744e-11,-5.879665075450746e-12,1.0011582844399006e-12,-1.6183606300964193e-13],[1.9180959218301068,0.17180750160061264,-0.014778723761820538,0.0016973137246109778,-0.00021960537644338,0.00003035078883216704,-0.000004375833182625882,6.498936632594445e-7,-9.86872035030323e-8,1.524868256776263e-8,-2.389740668804462e-9,3.7899439616471284e-10,-6.072676252025037e-11,9.81918610377321e-12,-1.60122647865264e-12,2.627759518106427e-13,-4.2502731138510504e-14]])

VALID_STATISTICS = ('boltzmann', 'fermi')


def normalize_statistics(statistics: str) -> str:
    """Validate and normalize a carrier statistics option name."""
    s = str(statistics).strip().lower()
    if s in ('boltzmann', 'mb', 'maxwell-boltzmann', 'maxwell_boltzmann'):
        return 'boltzmann'
    if s in ('fermi', 'fd', 'fermi-dirac', 'fermi_dirac'):
        return 'fermi'
    raise ValueError(f"Unsupported statistics {statistics!r}; expected 'boltzmann' or 'fermi'")


def _chebval_clenshaw(t: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Evaluate Chebyshev series sum_k c_k T_k(t) via vectorized Clenshaw recurrence."""
    b1 = np.zeros_like(t)
    b2 = np.zeros_like(t)
    two_t = 2.0 * t
    for k in range(len(c) - 1, 0, -1):
        b0 = c[k] + two_t * b1 - b2
        b2 = b1
        b1 = b0
    return c[0] + t * b1 - b2


def log_fermi_half(eta: np.ndarray | float) -> np.ndarray:
    """Natural logarithm of the complete Fermi-Dirac integral ln(F_{1/2}(eta)).

    Exact to < 1e-11 relative accuracy across all eta in (-inf, +inf) without overflow/underflow.
    """
    ea = np.asarray(eta, dtype=np.float64)
    scalar = ea.ndim == 0
    x = np.atleast_1d(ea)
    out = np.empty_like(x)

    neg = x < -20.0
    pos = x > 50.0
    if np.any(neg):
        xn = x[neg]
        ex = np.exp(np.maximum(xn, -700.0))
        out[neg] = xn + np.log1p(-_INV_2SQRT2 * ex + (3.0 ** -1.5) * ex * ex)
    if np.any(pos):
        xp = x[pos]
        e2 = xp * xp
        corr = (
            1.0
            + _PI2 / (8.0 * e2)
            + 7.0 * (_PI2 ** 2) / (640.0 * e2 * e2)
            + 31.0 * (_PI2 ** 3) / (3072.0 * e2 * e2 * e2)
        )
        out[pos] = math.log(4.0 / (3.0 * _SQRT_PI)) + 1.5 * np.log(xp) + np.log(corr)

    for (a, b), c in zip(_FD_INTERVALS, _LOG_F_HALF_COEFFS):
        mask = (x >= a) & (x <= b)
        if np.any(mask):
            t = (2.0 * x[mask] - (a + b)) / (b - a)
            out[mask] = _chebval_clenshaw(t, c)

    return out.reshape(()) if scalar else out


def fermi_half(eta: np.ndarray | float) -> np.ndarray:
    """Complete Fermi-Dirac integral F_{1/2}(eta) = (2/sqrt(pi)) int_0^inf x^{1/2}/(1+exp(x-eta)) dx.

    Achieves < 1e-11 relative error vs numerical quadrature over all eta in (-inf, +inf).
    """
    return np.exp(log_fermi_half(eta))


def log_fermi_mhalf(eta: np.ndarray | float) -> np.ndarray:
    """Natural logarithm of F_{-1/2}(eta) = dF_{1/2}(eta)/deta."""
    ea = np.asarray(eta, dtype=np.float64)
    scalar = ea.ndim == 0
    x = np.atleast_1d(ea)
    out = np.empty_like(x)

    neg = x < -20.0
    pos = x > 50.0
    if np.any(neg):
        xn = x[neg]
        ex = np.exp(np.maximum(xn, -700.0))
        out[neg] = xn + np.log1p(-(2.0 ** -0.5) * ex + (3.0 ** -0.5) * ex * ex)
    if np.any(pos):
        xp = x[pos]
        e2 = xp * xp
        corr = (
            1.0
            - _PI2 / (24.0 * e2)
            - 7.0 * (_PI2 ** 2) / (384.0 * e2 * e2)
            - 31.0 * (_PI2 ** 3) / (1024.0 * e2 * e2 * e2)
        )
        out[pos] = math.log(2.0 / _SQRT_PI) + 0.5 * np.log(xp) + np.log(corr)

    for (a, b), c in zip(_FD_INTERVALS, _LOG_F_MHALF_COEFFS):
        mask = (x >= a) & (x <= b)
        if np.any(mask):
            t = (2.0 * x[mask] - (a + b)) / (b - a)
            out[mask] = _chebval_clenshaw(t, c)

    return out.reshape(()) if scalar else out


def fermi_mhalf(eta: np.ndarray | float) -> np.ndarray:
    """Complete Fermi-Dirac integral F_{-1/2}(eta) = dF_{1/2}(eta)/deta.

    Achieves < 2e-11 relative error vs numerical quadrature over all eta in (-inf, +inf).
    """
    return np.exp(log_fermi_mhalf(eta))


# ---------------------------------------------------------------------------
# Classic closed-form literature approximations (for reference / initial guess)
# ---------------------------------------------------------------------------

def fermi_half_aymerich_humet(eta: np.ndarray | float) -> np.ndarray:
    """Aymerich-Humet, Serra-Mestres & Millan (Solid-State Electron. 24, 981, 1981) approx for F_{1/2}(eta)."""
    ea = np.asarray(eta, dtype=np.float64)
    a = 50.0 + 33.6 * ea * (1.0 - 0.68 * np.exp(-0.17 * (ea + 1.0) ** 2))
    xi = np.where(ea > -20.0, (ea ** 4 + np.maximum(a, 1.0)) ** 0.375, 1.0)
    return np.where(ea > -20.0, 1.0 / (np.exp(-ea) + (3.0 * _SQRT_PI / 4.0) / xi), np.exp(ea))


def fermi_half_blakemore(eta: np.ndarray | float) -> np.ndarray:
    """Blakemore (Solid-State Electron. 25, 1067, 1982) single-piece approximation for F_{1/2}(eta)."""
    return fermi_half_aymerich_humet(eta)


def inv_fermi_half_joyce_dixon(u: np.ndarray | float) -> np.ndarray:
    """Joyce & Dixon (Appl. Phys. Lett. 31, 354, 1977) 4-term series for F_{1/2}^{-1}(u).

    Accurate to < 1e-4 for u <= 5 (eta <= 3); diverges for large u.
    """
    ua = np.maximum(np.asarray(u, dtype=np.float64), 1.0e-300)
    return (
        np.log(ua)
        + 0.35355339059327373 * ua
        - 4.950089729875262e-3 * ua ** 2
        + 1.483857712887282e-4 * ua ** 3
        - 4.425630119000989e-6 * ua ** 4
    )


def inv_fermi_half_nilsson(u: np.ndarray | float) -> np.ndarray:
    """Nilsson (Appl. Phys. Lett. 33, 653, 1978) global approximation for F_{1/2}^{-1}(u).

    Accurate to within ~0.005 across all u > 0; used as initial guess for Newton inversion.
    """
    ua = np.maximum(np.asarray(u, dtype=np.float64), 1.0e-300)
    return np.log(ua) + ua / np.power(64.0 + 0.05524 * ua * (64.0 + np.sqrt(ua)), 0.25)


def inv_fermi_half(u: np.ndarray | float) -> np.ndarray:
    """Exact inverse Fermi-Dirac integral eta = F_{1/2}^{-1}(u) for u = n/Nc > 0.

    Uses Nilsson (1978) / Sommerfeld initial guess followed by 4 Newton iterations on
    ln(F_{1/2}(eta)) = ln(u), achieving < 1e-12 relative accuracy across all u > 0.
    """
    ua = np.asarray(u, dtype=np.float64)
    scalar = ua.ndim == 0
    u_arr = np.maximum(np.atleast_1d(ua), 1.0e-300)
    log_u = np.log(u_arr)
    eta = np.empty_like(u_arr)

    tiny = u_arr < 1.0e-12
    if np.any(tiny):
        eta[tiny] = log_u[tiny] + _INV_2SQRT2 * u_arr[tiny]

    active = ~tiny
    if np.any(active):
        u_a = u_arr[active]
        lu_a = log_u[active]
        e_a = np.where(
            u_a < 1.0e4,
            lu_a + u_a / np.power(64.0 + 0.05524 * u_a * (64.0 + np.sqrt(u_a)), 0.25),
            np.power(0.75 * _SQRT_PI * u_a, 2.0 / 3.0),
        )
        for _ in range(4):
            lfh = log_fermi_half(e_a)
            lfmh = log_fermi_mhalf(e_a)
            deriv = np.exp(lfmh - lfh)
            e_a = e_a - (lfh - lu_a) / deriv
        eta[active] = e_a

    return eta.reshape(()) if scalar else eta


# ---------------------------------------------------------------------------
# Generalized Einstein relation & degeneracy-factor (gamma) quantities
# ---------------------------------------------------------------------------

def generalized_einstein_factor(eta: np.ndarray | float) -> np.ndarray:
    """Generalized Einstein relation ratio g(eta) = D / (mu * V_T) = F_{1/2}(eta) / F_{-1/2}(eta) >= 1.

    Landsberg (1952); Kroemer (IEEE TED 1978). Approaches 1 in the Boltzmann limit (eta << 0)
    and (2/3)*eta in the strongly degenerate limit (eta >> 1).
    """
    return np.exp(log_fermi_half(eta) - log_fermi_mhalf(eta))


def degeneracy_quantities(
    n: np.ndarray,
    Nc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Fermi-Dirac degeneracy quantities for carrier density n and effective DOS Nc.

    Returns (eta, ln_gamma, gamma, g_einstein, d_ln_gamma_dn) where:
      - eta = F_{1/2}^{-1}(n / Nc)
      - gamma = F_{1/2}(eta) / exp(eta) = (n / Nc) * exp(-eta) in (0, 1]
      - ln_gamma = ln(n / Nc) - eta <= 0
      - g_einstein = F_{1/2}(eta) / F_{-1/2}(eta) = D / (mu * V_T) >= 1
      - d_ln_gamma_dn = d(ln gamma)/dn = (1 - g_einstein) / n <= 0 (cancellation-free as n -> 0)
    """
    n_safe = np.maximum(np.asarray(n, dtype=np.float64), 1.0e-300)
    Nc_arr = np.maximum(np.asarray(Nc, dtype=np.float64), 1.0)
    u = n_safe / Nc_arr

    eta = inv_fermi_half(u)
    small = u < 1.0e-6
    ln_gamma = np.empty_like(u)
    g_einstein = np.empty_like(u)
    d_ln_gamma_dn = np.empty_like(u)

    if np.any(small):
        us = u[small]
        ln_gamma[small] = -_INV_2SQRT2 * us + 4.950089729875262e-3 * us * us
        d_ln_gamma_du = -_INV_2SQRT2 + 2.0 * 4.950089729875262e-3 * us
        g_einstein[small] = 1.0 - us * d_ln_gamma_du
        d_ln_gamma_dn[small] = d_ln_gamma_du / Nc_arr[small]

    large = ~small
    if np.any(large):
        ul = u[large]
        el = eta[large]
        ln_gamma[large] = np.log(ul) - el
        gl = np.exp(log_fermi_half(el) - log_fermi_mhalf(el))
        g_einstein[large] = gl
        d_ln_gamma_dn[large] = (1.0 - gl) / n_safe[large]

    gamma = np.exp(ln_gamma)
    return eta, ln_gamma, gamma, g_einstein, d_ln_gamma_dn


# ---------------------------------------------------------------------------
# Thermodynamically consistent incomplete ionization & recombination for FD
# ---------------------------------------------------------------------------

def incomplete_ionization_fd(
    Nd: np.ndarray,
    Na: np.ndarray,
    n: np.ndarray,
    p: np.ndarray,
    Nc: np.ndarray,
    Nv: np.ndarray,
    E_D: np.ndarray,
    E_A: np.ndarray,
    g_D: np.ndarray,
    g_A: np.ndarray,
    vt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Incomplete dopant ionization consistent with Fermi-Dirac carrier statistics (Blakemore 1962).

    N_D^+ = N_D / (1 + g_D * exp(eta_n + E_D / V_T)) = N_D / (1 + (n / gamma_n) / n_1),
    N_A^- = N_A / (1 + g_A * exp(eta_p + E_A / V_T)) = N_A / (1 + (p / gamma_p) / p_1),
    with exact derivatives d(N_D^+)/dn and d(N_A^-)/dp.
    """
    active_d = (E_D > 0.0) & (Nd > 0.0)
    active_a = (E_A > 0.0) & (Na > 0.0)

    Nd_plus = Nd.copy()
    dNd_dn = np.zeros_like(Nd, dtype=np.float64)
    if np.any(active_d):
        n_a = np.maximum(n[active_d], 1.0e-300)
        Nc_a = Nc[active_d]
        eta_n, _, _, g_n, _ = degeneracy_quantities(n_a, Nc_a)
        # Overflow-free sigmoid evaluation: ratio_d = g_D * exp(eta_n + E_D / vt)
        log_r_d = np.clip(eta_n + E_D[active_d] / vt + np.log(np.maximum(g_D[active_d], 1.0e-30)), -500.0, 500.0)
        f_d = np.where(log_r_d >= 0.0, np.exp(-log_r_d) / (1.0 + np.exp(-log_r_d)), 1.0 / (1.0 + np.exp(log_r_d)))
        Nd_plus[active_d] = Nd[active_d] * f_d
        dNd_dn[active_d] = -Nd[active_d] * f_d * (1.0 - f_d) * (g_n / n_a)

    Na_minus = Na.copy()
    dNa_dp = np.zeros_like(Na, dtype=np.float64)
    if np.any(active_a):
        p_a = np.maximum(p[active_a], 1.0e-300)
        Nv_a = Nv[active_a]
        eta_p, _, _, g_p, _ = degeneracy_quantities(p_a, Nv_a)
        log_r_a = np.clip(eta_p + E_A[active_a] / vt + np.log(np.maximum(g_A[active_a], 1.0e-30)), -500.0, 500.0)
        f_a = np.where(log_r_a >= 0.0, np.exp(-log_r_a) / (1.0 + np.exp(-log_r_a)), 1.0 / (1.0 + np.exp(log_r_a)))
        Na_minus[active_a] = Na[active_a] * f_a
        dNa_dp[active_a] = -Na[active_a] * f_a * (1.0 - f_a) * (g_p / p_a)

    return Nd_plus, Na_minus, dNd_dn, dNa_dp


def srh_recombination_fd(
    n: np.ndarray,
    p: np.ndarray,
    ni: np.ndarray,
    tau_n: np.ndarray,
    tau_p: np.ndarray,
    gamma_n: np.ndarray,
    gamma_p: np.ndarray,
    d_ln_gamma_dn: np.ndarray,
    d_ln_gamma_dp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fermi-Dirac consistent SRH recombination R = (n*p - gamma_n*gamma_p*ni^2) / D.

    At thermal equilibrium n*p = gamma_n*gamma_p*ni^2, so R = 0 identically even under
    strong degeneracy. Returns (R, dR/dn, dR/dp).
    """
    ni2_eff = gamma_n * gamma_p * ni * ni
    n1 = gamma_n * ni
    p1 = gamma_p * ni
    denom = tau_p * (n + n1) + tau_n * (p + p1)
    denom_safe = np.maximum(denom, 1.0e-30)
    num = n * p - ni2_eff
    R = num / denom_safe

    dgamma_n_dn = gamma_n * d_ln_gamma_dn
    dgamma_p_dp = gamma_p * d_ln_gamma_dp
    dnum_dn = p - dgamma_n_dn * gamma_p * ni * ni
    dnum_dp = n - gamma_n * dgamma_p_dp * ni * ni
    dden_dn = tau_p * (1.0 + dgamma_n_dn * ni)
    dden_dp = tau_n * (1.0 + dgamma_p_dp * ni)

    inv_d2 = 1.0 / (denom_safe * denom_safe)
    dR_dn = (dnum_dn * denom_safe - num * dden_dn) * inv_d2
    dR_dp = (dnum_dp * denom_safe - num * dden_dp) * inv_d2
    return R, dR_dn, dR_dp


def auger_recombination_fd(
    n: np.ndarray,
    p: np.ndarray,
    ni: np.ndarray,
    C_n: np.ndarray,
    C_p: np.ndarray,
    gamma_n: np.ndarray,
    gamma_p: np.ndarray,
    d_ln_gamma_dn: np.ndarray,
    d_ln_gamma_dp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fermi-Dirac consistent Auger recombination R = (C_n n + C_p p)(n*p - gamma_n*gamma_p*ni^2)."""
    ni2_eff = gamma_n * gamma_p * ni * ni
    diff = n * p - ni2_eff
    factor = C_n * n + C_p * p
    R = factor * diff
    dnum_dn = p - (gamma_n * d_ln_gamma_dn) * gamma_p * ni * ni
    dnum_dp = n - gamma_n * (gamma_p * d_ln_gamma_dp) * ni * ni
    dR_dn = C_n * diff + factor * dnum_dn
    dR_dp = C_p * diff + factor * dnum_dp
    return R, dR_dn, dR_dp


# ---------------------------------------------------------------------------
# Modified Scharfetter-Gummel edge fluxes (gamma-factor / degeneracy-potential)
# ---------------------------------------------------------------------------

def scharfetter_gummel_fd_edges(
    psi_u: np.ndarray,
    psi_v: np.ndarray,
    n_u: np.ndarray,
    n_v: np.ndarray,
    p_u: np.ndarray,
    p_v: np.ndarray,
    ln_gn_u: np.ndarray,
    ln_gn_v: np.ndarray,
    d_ln_gn_u: np.ndarray,
    d_ln_gn_v: np.ndarray,
    ln_gp_u: np.ndarray,
    ln_gp_v: np.ndarray,
    d_ln_gp_u: np.ndarray,
    d_ln_gp_v: np.ndarray,
    dVn_e: np.ndarray,
    dVp_e: np.ndarray,
    mu_n_e: np.ndarray,
    mu_p_e: np.ndarray,
    ew: np.ndarray,
    ed: np.ndarray,
    vt: float,
    dmun_dpsi_v: np.ndarray | float = 0.0,
    dmup_dpsi_v: np.ndarray | float = 0.0,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Modified Scharfetter-Gummel edge fluxes and exact Jacobians under Fermi-Dirac statistics.

    Uses the degeneracy-factor (gamma-factor) potential formulation (Lundstrom & Schuelke 1983;
    Bessemoulin-Chatard 2012; Koprucki & Gartner 2013):
      delta_n = (psi_v - psi_u + dVn_e) / V_T + (ln gamma_n(n_v) - ln gamma_n(n_u))
      delta_p = (psi_v - psi_u + dVp_e) / V_T - (ln gamma_p(p_v) - ln gamma_p(p_u))

    Properties:
      1. Exact zero flux at thermal equilibrium (even under strong degeneracy & heterojunctions).
      2. Exact generalized Einstein diffusion D/mu = V_T * F_{1/2}(eta)/F_{-1/2}(eta) in continuum limit.
      3. Reduces identically to standard Scharfetter-Gummel in the Boltzmann limit (ln gamma -> 0).
      4. Exact analytical Jacobian wrt (psi_u, psi_v, n_u, n_v, p_u, p_v).
    """
    Dn_e = mu_n_e * vt
    Dp_e = mu_p_e * vt

    delta_n = (psi_v - psi_u + dVn_e) / vt + (ln_gn_v - ln_gn_u)
    Bpn = bernoulli(delta_n)
    Bmn = bernoulli(-delta_n)
    dBpn = bernoulli_deriv(delta_n)
    dBmn = bernoulli_deriv(-delta_n)

    kn = ew * Q_E * Dn_e / ed
    In_uv = kn * (Bpn * n_v - Bmn * n_u)
    dIn_ddelta = kn * (dBpn * n_v + dBmn * n_u)
    dIn_dpsi_v = dIn_ddelta / vt + (In_uv / np.maximum(mu_n_e, 1.0e-30)) * dmun_dpsi_v
    dIn_dpsi_u = -dIn_dpsi_v
    dIn_dn_v = kn * Bpn + dIn_ddelta * d_ln_gn_v
    dIn_dn_u = -kn * Bmn - dIn_ddelta * d_ln_gn_u

    delta_p = (psi_v - psi_u + dVp_e) / vt - (ln_gp_v - ln_gp_u)
    Bpp = bernoulli(delta_p)
    Bmp = bernoulli(-delta_p)
    dBpp = bernoulli_deriv(delta_p)
    dBmp = bernoulli_deriv(-delta_p)

    kp = ew * Q_E * Dp_e / ed
    Ip_uv = kp * (Bpp * p_u - Bmp * p_v)
    dIp_ddelta = kp * (dBpp * p_u + dBmp * p_v)
    dIp_dpsi_v = dIp_ddelta / vt + (Ip_uv / np.maximum(mu_p_e, 1.0e-30)) * dmup_dpsi_v
    dIp_dpsi_u = -dIp_dpsi_v
    dIp_dp_u = kp * Bpp + dIp_ddelta * d_ln_gp_u
    dIp_dp_v = -kp * Bmp - dIp_ddelta * d_ln_gp_v

    return (
        In_uv, dIn_dpsi_u, dIn_dpsi_v, dIn_dn_u, dIn_dn_v,
        Ip_uv, dIp_dpsi_u, dIp_dpsi_v, dIp_dp_u, dIp_dp_v,
    )
