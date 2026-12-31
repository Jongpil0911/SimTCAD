"""Publication-grade TCAD visualization (simtcad.viz) using SciencePlots ['science', 'ieee'] at 300 DPI."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

from simtcad.constants import MaterialParams
from simtcad.device.solver2d import SolverResult


_latex_available: bool | None = None

LATEX_OPT_IN_ENV = "SIMTCAD_USE_LATEX"


def latex_rendering_enabled() -> bool:
    """True only when LaTeX text rendering is explicitly requested and actually works.

    By default figures use SciencePlots with the ``no-latex`` style so they never
    depend on the system LaTeX installation.  Set ``SIMTCAD_USE_LATEX=1`` to opt in;
    a quick test render then checks that LaTeX and its packages (e.g. cm-super)
    work, and the style falls back to ``no-latex`` if the render fails.
    """
    global _latex_available
    if os.environ.get(LATEX_OPT_IN_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    if _latex_available is None:
        _latex_available = False
        if shutil.which("latex"):
            fig = None
            try:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                with matplotlib.rc_context():
                    plt.style.use(["science", "ieee"])
                    fig = Figure(figsize=(1.5, 1.0))
                    FigureCanvasAgg(fig)
                    ax = fig.add_subplot(111)
                    ax.plot([-1.0, 1.0], [-1.0, 1.0])
                    ax.set_xlabel(r"Test $V_a$")
                    fig.savefig(BytesIO(), format="png")
                _latex_available = True
            except Exception:
                # The executable alone does not guarantee usable TeX packages (e.g. cm-super).
                _latex_available = False
            finally:
                if fig is not None:
                    fig.clear()
    return bool(_latex_available)


def apply_ieee_style() -> list[str]:
    """Apply the SciencePlots IEEE style; LaTeX text only with SIMTCAD_USE_LATEX=1 and a working LaTeX."""
    use_latex = latex_rendering_enabled()
    style = ["science", "ieee"] if use_latex else ["science", "ieee", "no-latex"]
    plt.style.use(style)
    plt.rcParams["text.usetex"] = bool(use_latex)
    return style


def plot_diode_validation(
    va: np.ndarray,
    i_simtcad: np.ndarray,
    i_devsim: np.ndarray | None,
    i_shockley: np.ndarray | None,
    save_path: str | Path,
) -> Path:
    """Plot 2D PN Diode semi-log and linear I-V comparing SimTCAD, DEVSIM, and Shockley theory."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)

    # Panel A: Semi-log |I| vs V
    ax1.semilogy(va, np.maximum(np.abs(i_simtcad), 1e-20), "-", lw=1.4, label="SimTCAD 2D")
    if i_devsim is not None:
        ax1.semilogy(va, np.maximum(np.abs(i_devsim), 1e-20), "o", ms=3.0, mfc="none", label="DEVSIM 2D")
    if i_shockley is not None:
        pos = va >= 0.05
        ax1.semilogy(va[pos], np.maximum(np.abs(i_shockley[pos]), 1e-20), "--", lw=1.1, label="Shockley")
    ax1.set_xlabel("Anode Voltage $V_a$ (V)")
    ax1.set_ylabel(r"$|I_a|$ (A/cm)")
    ax1.set_title("(a) Semi-Log I-V")
    ax1.legend(frameon=True, fontsize=6.5, loc="lower right")
    ax1.grid(True, alpha=0.25)

    # Panel B: Linear forward I-V
    fwd = va >= 0.35
    ax2.plot(va[fwd], i_simtcad[fwd] * 1e3, "-", lw=1.4, label="SimTCAD 2D")
    if i_devsim is not None:
        ax2.plot(va[fwd], i_devsim[fwd] * 1e3, "o", ms=3.0, mfc="none", label="DEVSIM 2D")
    ax2.set_xlabel("Anode Voltage $V_a$ (V)")
    ax2.set_ylabel(r"$I_a$ (mA/cm)")
    ax2.set_title("(b) Forward Linear I-V")
    ax2.legend(frameon=True, fontsize=6.5, loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mosfet_transfer_validation(
    vg: np.ndarray,
    id_simtcad: np.ndarray,
    id_devsim: np.ndarray | None,
    id_analytic: np.ndarray | None,
    vd: float,
    save_path: str | Path,
) -> Path:
    """Plot 2D MOSFET Id-Vg transfer characteristics (linear and semi-log)."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)

    ax1.semilogy(vg, np.maximum(np.abs(id_simtcad), 1e-18), "-", lw=1.4, label="SimTCAD 2D")
    if id_devsim is not None:
        ax1.semilogy(vg, np.maximum(np.abs(id_devsim), 1e-18), "o", ms=3.0, mfc="none", label="DEVSIM 2D")
    ax1.set_xlabel("Gate Voltage $V_{gs}$ (V)")
    ax1.set_ylabel(r"$I_d$ (A/cm)")
    ax1.set_title(f"(a) Log Transfer ($V_{{ds}}={vd:.2f}$ V)")
    ax1.legend(frameon=True, fontsize=6.5, loc="lower right")
    ax1.grid(True, alpha=0.25)

    ax2.plot(vg, np.abs(id_simtcad) * 1e3, "-", lw=1.4, label="SimTCAD 2D")
    if id_devsim is not None:
        ax2.plot(vg, np.abs(id_devsim) * 1e3, "o", ms=3.0, mfc="none", label="DEVSIM 2D")
    if id_analytic is not None:
        ax2.plot(vg, np.abs(id_analytic) * 1e3, "--", lw=1.1, label="Square-Law")
    ax2.set_xlabel("Gate Voltage $V_{gs}$ (V)")
    ax2.set_ylabel(r"$I_d$ (mA/cm)")
    ax2.set_title(f"(b) Linear Transfer ($V_{{ds}}={vd:.2f}$ V)")
    ax2.legend(frameon=True, fontsize=6.5, loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mosfet_output_validation(
    vd: np.ndarray,
    curves_simtcad: dict[float, np.ndarray],
    curves_devsim: dict[float, np.ndarray] | None,
    curves_analytic: dict[float, np.ndarray] | None,
    save_path: str | Path,
) -> Path:
    """Plot 2D MOSFET Id-Vd output family comparing SimTCAD, DEVSIM, and Square-Law."""
    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.7), dpi=300)

    for idx, (vg_val, id_ot) in enumerate(sorted(curves_simtcad.items())):
        lbl_ot = f"$V_{{gs}}={vg_val:.1f}$ V (SimTCAD)"
        line, = ax.plot(vd, np.abs(id_ot), "-", lw=1.3, label=lbl_ot)
        col = line.get_color()
        if curves_devsim and vg_val in curves_devsim:
            ax.plot(
                vd,
                np.abs(curves_devsim[vg_val]),
                "o",
                ms=2.8,
                mfc="none",
                color=col,
                label="DEVSIM 2D" if idx == 0 else None,
            )
        if curves_analytic and vg_val in curves_analytic:
            ax.plot(
                vd,
                np.abs(curves_analytic[vg_val]),
                "--",
                lw=0.9,
                color=col,
                alpha=0.8,
                label="Square-Law" if idx == 0 else None,
            )

    ax.set_xlabel("Drain Voltage $V_{ds}$ (V)")
    ax.set_ylabel(r"$I_d$ (A/cm)")
    ax.set_title("2D n-MOSFET Output Characteristics")
    ax.legend(frameon=True, fontsize=6.0, loc="upper left", ncol=1)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_field_map_2d(
    result: SolverResult,
    save_path: str | Path,
    title: str = "2D Electrostatic Potential & Electron Density",
) -> Path:
    """Plot 2D contour maps of electrostatic potential and log10(n)."""
    apply_ieee_style()
    x_um = result.mesh.x * 1e4
    y_um = result.mesh.y * 1e4
    X, Y = np.meshgrid(x_um, y_um)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6), dpi=300)
    c1 = ax1.contourf(X, Y, result.psi, levels=24, cmap="viridis")
    fig.colorbar(c1, ax=ax1, label=r"$\psi$ (V)")
    ax1.set_xlabel(r"$x$ ($\mu$m)")
    ax1.set_ylabel(r"$y$ ($\mu$m)")
    ax1.set_title("(a) Potential $\\psi(x, y)$")

    log_n = np.log10(np.maximum(result.n, 1.0))
    c2 = ax2.contourf(X, Y, log_n, levels=24, cmap="inferno")
    fig.colorbar(c2, ax=ax2, label=r"$\log_{10}(n/\mathrm{cm}^{-3})$")
    ax2.set_xlabel(r"$x$ ($\mu$m)")
    ax2.set_ylabel(r"$y$ ($\mu$m)")
    ax2.set_title("(b) Electron Density $\\log_{10}(n)$")

    fig.suptitle(title, fontsize=8.5, y=1.02)
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_band_diagram_1d(
    result: SolverResult,
    save_path: str | Path,
    iy: int | None = None,
    mat: MaterialParams | None = None,
    title: str = "1D Energy Band Diagram",
) -> Path:
    """Plot 1D cut of Ec, Ev, Ei, EFn, EFp along x at row iy (middle of Si by default)."""
    apply_ieee_style()
    mat = mat or MaterialParams()
    if iy is None:
        iy = result.mesh.ny // 2
    x_um = result.mesh.x * 1e4
    psi = result.psi[iy, :]
    n = np.maximum(result.n[iy, :], 1e-10)
    p = np.maximum(result.p[iy, :], 1e-10)

    Ei = -psi
    Ec = Ei + 0.5 * mat.Eg
    Ev = Ei - 0.5 * mat.Eg
    Efn = Ei + mat.V_T * np.log(n / mat.ni)
    Efp = Ei - mat.V_T * np.log(p / mat.ni)

    fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=300)
    ax.plot(x_um, Ec, "-", lw=1.3, label="$E_c$")
    ax.plot(x_um, Ev, "-", lw=1.3, label="$E_v$")
    ax.plot(x_um, Ei, ":", lw=1.0, label="$E_i$")
    ax.plot(x_um, Efn, "--", lw=1.0, label="$E_{Fn}$")
    ax.plot(x_um, Efp, "-.", lw=1.0, label="$E_{Fp}$")
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel("Energy (eV)")
    ax.set_title(title)
    ax.legend(frameon=True, fontsize=6.5, ncol=2)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
