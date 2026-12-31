"""3D TCAD visualization (simtcad.viz.plotter3d) using SciencePlots [science, ieee] at 300 DPI
plus optional interactive Plotly 3D isosurface export."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simtcad.device.solver3d import SolverResult3D
from simtcad.viz.plotter import apply_ieee_style


def plot_3d_vs_2d_diode(
    va: np.ndarray,
    i3d_per_w: np.ndarray,
    i2d_per_w: np.ndarray,
    i_shockley: np.ndarray,
    save_path: str | Path,
) -> Path:
    """Plot 3D extruded PN diode vs 2D solver and 1D Shockley analytic I-V."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)

    ax1.semilogy(va, np.maximum(np.abs(i3d_per_w), 1e-20), "-", lw=1.4, label="SimTCAD 3D (I/W)")
    ax1.semilogy(va, np.maximum(np.abs(i2d_per_w), 1e-20), "o", ms=3.2, mfc="none", label="SimTCAD 2D")
    pos = va >= 0.05
    ax1.semilogy(va[pos], np.maximum(np.abs(i_shockley[pos]), 1e-20), "--", lw=1.1, label="1D Shockley")
    ax1.set_xlabel("Anode Voltage $V_a$ (V)")
    ax1.set_ylabel(r"$|I_a|/W$ (A/cm)")
    ax1.set_title("(a) 3D vs 2D & 1D Analytic")
    ax1.legend(frameon=True, fontsize=6.2, loc="lower right")
    ax1.grid(True, alpha=0.25)

    fwd = va >= 0.35
    ax2.plot(va[fwd], i3d_per_w[fwd] * 1e3, "-", lw=1.4, label="SimTCAD 3D (I/W)")
    ax2.plot(va[fwd], i2d_per_w[fwd] * 1e3, "o", ms=3.2, mfc="none", label="SimTCAD 2D")
    ax2.set_xlabel("Anode Voltage $V_a$ (V)")
    ax2.set_ylabel(r"$I_a/W$ (mA/cm)")
    ax2.set_title("(b) Forward Linear I-V")
    ax2.legend(frameon=True, fontsize=6.2, loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_3d_vs_2d_mosfet(
    vg: np.ndarray,
    id3d_per_w: np.ndarray,
    id2d_per_w: np.ndarray,
    save_path: str | Path,
    vd: float = 0.05,
) -> Path:
    """Plot 3D extruded MOSFET vs 2D solver transfer I_d-V_g (semi-log and linear)."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)

    ax1.semilogy(vg, np.maximum(np.abs(id3d_per_w), 1e-18), "-", lw=1.4, label="SimTCAD 3D (I/W)")
    ax1.semilogy(vg, np.maximum(np.abs(id2d_per_w), 1e-18), "o", ms=3.2, mfc="none", label="SimTCAD 2D")
    ax1.set_xlabel("Gate Voltage $V_g$ (V)")
    ax1.set_ylabel(r"$|I_d|/W$ (A/cm)")
    ax1.set_title(f"(a) Semi-Log Transfer ($V_d={vd:.2f}$ V)")
    ax1.legend(frameon=True, fontsize=6.2, loc="lower right")
    ax1.grid(True, alpha=0.25)

    ax2.plot(vg, np.abs(id3d_per_w) * 1e3, "-", lw=1.4, label="SimTCAD 3D (I/W)")
    ax2.plot(vg, np.abs(id2d_per_w) * 1e3, "o", ms=3.2, mfc="none", label="SimTCAD 2D")
    ax2.set_xlabel("Gate Voltage $V_g$ (V)")
    ax2.set_ylabel(r"$I_d/W$ (mA/cm)")
    ax2.set_title("(b) Linear Transfer")
    ax2.legend(frameon=True, fontsize=6.2, loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_narrow_width_vth(
    widths_um: np.ndarray,
    vth_planar: np.ndarray,
    vth_sti: np.ndarray,
    vg: np.ndarray,
    planar_curves: dict[float, np.ndarray],
    save_path: str | Path,
) -> Path:
    """Plot narrow-width MOSFET normalized I_d/W vs V_g and Delta V_th vs 1/W (NWE & STI INWE)."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), dpi=300)

    for w_um, id_w in planar_curves.items():
        ax1.semilogy(vg, np.maximum(np.abs(id_w), 1e-16), "-", lw=1.2, label=rf"$W={w_um:.2f}\,\mu$m")
    ax1.set_xlabel("Gate Voltage $V_g$ (V)")
    ax1.set_ylabel(r"$|I_d|/W$ (A/cm)")
    ax1.set_title("(a) Planar Narrow-Width Transfer")
    ax1.legend(frameon=True, fontsize=6.0, loc="lower right")
    ax1.grid(True, alpha=0.25)

    inv_w = 1.0 / widths_um
    dv_planar = (vth_planar - vth_planar[0]) * 1e3  # mV
    dv_sti = (vth_sti - vth_sti[0]) * 1e3           # mV
    ax2.plot(inv_w, dv_planar, "-o", lw=1.3, ms=3.5, label="Planar NWE ($+1/W$)")
    ax2.plot(inv_w, dv_sti, "--s", lw=1.3, ms=3.5, label="Recessed STI INWE")
    ax2.axhline(0.0, color="gray", lw=0.7, ls=":")
    ax2.set_xlabel(r"Inverse Width $1/W$ ($\mu\mathrm{m}^{-1}$)")
    ax2.set_ylabel(r"$\Delta V_{\mathrm{th}}$ (mV)")
    ax2.set_title(r"(b) $\Delta V_{\mathrm{th}}$ vs $1/W$ (Ref: $W=2\,\mu$m)")
    ax2.legend(frameon=True, fontsize=6.0, loc="best")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_3d_slices(
    result: SolverResult3D,
    save_path: str | Path,
    field: str = "psi",
    iz: int | None = None,
    ix: int | None = None,
    iy: int | None = None,
) -> Path:
    """Plot three orthogonal 2D cross-section slices (x-y, z-y, x-z) of a 3D field."""
    apply_ieee_style()
    m = result.mesh
    x_um = m.x * 1e4
    y_um = m.y * 1e4
    z_um = m.z * 1e4

    if field == "psi":
        data = result.psi
        cbar_label = r"$\psi$ (V)"
        cmap = "coolwarm"
    elif field == "log_n":
        data = np.log10(np.maximum(result.n, 1.0))
        cbar_label = r"$\log_{10}(n/\mathrm{cm}^{-3})$"
        cmap = "viridis"
    elif field == "log_p":
        data = np.log10(np.maximum(result.p, 1.0))
        cbar_label = r"$\log_{10}(p/\mathrm{cm}^{-3})$"
        cmap = "plasma"
    else:
        raise ValueError(f"Unsupported slice field {field!r}; use psi, log_n, or log_p")

    iz_s = m.nz // 2 if iz is None else int(np.clip(iz, 0, m.nz - 1))
    ix_s = m.nx // 2 if ix is None else int(np.clip(ix, 0, m.nx - 1))
    if iy is None:
        # Default y-slice: Si/SiO2 interface or mid-height
        si_mask = m.node_is_silicon().reshape(m.nz, m.ny, m.nx)
        si_y = np.where(np.any(si_mask, axis=(0, 2)))[0]
        iy_s = int(si_y[-1]) if si_y.size > 0 else m.ny // 2
    else:
        iy_s = int(np.clip(iy, 0, m.ny - 1))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), dpi=300)

    # 1) x-y plane at z = z[iz_s]
    im0 = axes[0].pcolormesh(x_um, y_um, data[iz_s, :, :], shading="auto", cmap=cmap)
    axes[0].set_xlabel(r"$x$ ($\mu$m)")
    axes[0].set_ylabel(r"$y$ ($\mu$m)")
    axes[0].set_title(rf"(a) $x$-$y$ ($z={z_um[iz_s]:.2f}\,\mu$m)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # 2) z-y plane at x = x[ix_s] (channel width cross-section)
    im1 = axes[1].pcolormesh(z_um, y_um, data[:, :, ix_s].T, shading="auto", cmap=cmap)
    axes[1].set_xlabel(r"$z$ ($\mu$m)")
    axes[1].set_ylabel(r"$y$ ($\mu$m)")
    axes[1].set_title(rf"(b) $z$-$y$ ($x={x_um[ix_s]:.2f}\,\mu$m)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # 3) x-z plane at y = y[iy_s] (channel surface plane)
    im2 = axes[2].pcolormesh(x_um, z_um, data[:, iy_s, :], shading="auto", cmap=cmap)
    axes[2].set_xlabel(r"$x$ ($\mu$m)")
    axes[2].set_ylabel(r"$z$ ($\mu$m)")
    axes[2].set_title(rf"(c) $x$-$z$ ($y={y_um[iy_s]:.2f}\,\mu$m)")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cb2.set_label(cbar_label, fontsize=6.5)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def export_3d_isosurface_html(
    result: SolverResult3D,
    save_path: str | Path,
    field: str = "psi",
    surface_count: int = 6,
    include_plotlyjs: str = "cdn",
) -> Path | None:
    """Export an interactive Plotly 3D isosurface HTML if plotly is installed; else return None."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    m = result.mesh
    Z, Y, X = np.meshgrid(m.z * 1e4, m.y * 1e4, m.x * 1e4, indexing="ij")
    if field == "psi":
        vals = result.psi
        title = "3D Electrostatic Potential psi (V)"
        colorscale = "RdBu"
    elif field == "log_n":
        vals = np.log10(np.maximum(result.n, 1.0))
        title = "3D Electron Density log10(n [cm^-3])"
        colorscale = "Viridis"
    else:
        vals = np.log10(np.maximum(result.p, 1.0))
        title = "3D Hole Density log10(p [cm^-3])"
        colorscale = "Plasma"

    vmin = float(np.percentile(vals, 10))
    vmax = float(np.percentile(vals, 95))
    fig = go.Figure(
        data=go.Isosurface(
            x=X.ravel(),
            y=Y.ravel(),
            z=Z.ravel(),
            value=vals.ravel(),
            isomin=vmin,
            isomax=vmax,
            surface_count=surface_count,
            opacity=0.45,
            colorscale=colorscale,
            caps=dict(x_show=False, y_show=False, z_show=False),
        )
    )
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="x (um)", yaxis_title="y (um)", zaxis_title="z (um)"),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs=include_plotlyjs)
    return out
