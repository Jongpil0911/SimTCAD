"""Publication PNGs and interactive Plotly figures for SimTCAD reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from simtcad.constants import MaterialParams


def _arr(values) -> np.ndarray:
    return np.asarray([np.nan if v is None else float(v) for v in values], dtype=float)


def _list(values) -> list:
    a = np.asarray(values, dtype=float)
    if a.ndim == 1:
        return [float(v) if np.isfinite(v) else None for v in a]
    return [_list(row) for row in a]


def _primary_curves(sim: dict) -> list[dict]:
    preferred = "anode" if sim["device_type"] == "pn_diode" else "drain"
    selected = [c for c in sim["curves"] if c.get("terminal") == preferred]
    return selected or sim["curves"][:1]


def describe(data: dict) -> list[dict[str, Any]]:
    figs: list[dict[str, Any]] = []

    def add(spec):
        spec["name"] = f"fig{len(figs) + 1:03d}_{spec['kind']}"
        figs.append(spec)

    groups: dict[tuple, list] = {}
    for sim in data["simulations"]:
        for c in _primary_curves(sim):
            if not c["voltage"]:
                continue
            key = (sim["project"], sim["device_type"], c["sweep"],
                   c["label"] if c["sweep"] == "drain" else "")
            groups.setdefault(key, []).append({**c, "label": sim["id"] + (f" {c['label']}" if c["sweep"] == "drain" else "")})
    for (project, device, sweep, _), curves in groups.items():
        add({"kind": "iv", "title": f"{project}: {device}, V({sweep})", "curves": curves})

    for sim in data["simulations"]:
        f = sim.get("fields")
        if not f:
            continue
        x = np.asarray(f["x"], dtype=float) * 1e4
        y = np.asarray(f["y"], dtype=float) * 1e4
        psi = np.asarray(f["psi"], dtype=float)
        si = np.asarray(f.get("silicon", np.ones_like(psi, dtype=bool)), dtype=bool)
        # Choose a horizontal cut below the surface for MOSFETs, and middle for diodes.
        rows = [iy for iy in range(len(y)) if np.any(si[iy])]
        if not rows:
            rows = list(range(len(y)))
        if sim["device_type"] == "mosfet":
            # Silicon is at the bottom; select a point just below the highest silicon row.
            iy = rows[-1]
        else:
            iy = rows[len(rows) // 2]
        phys = sim.get("settings", {}).get("physics", {})
        mat = MaterialParams(T=float(phys.get("T", 300.0)))
        ei = -psi[iy]
        ei = np.where(si[iy], ei, np.nan)
        n = np.maximum(np.asarray(f["n"])[iy], 1e-10)
        p = np.maximum(np.asarray(f["p"])[iy], 1e-10)
        if sim["device_type"].startswith("gan_hemt") and ("Ec_eq" in f or "Ec" in f):
            ix_mid = len(x) // 2
            Ec_arr = np.asarray(f.get("Ec_eq", f["Ec"]), dtype=float)
            Ev_arr = np.asarray(f.get("Ev_eq", f["Ev"]), dtype=float)
            n_arr = np.asarray(f.get("n_eq", f["n"]), dtype=float)
            depth_nm = (float(y[-1]) - y) * 1e3  # um -> nm from top surface
            # Show top 120 nm (barrier + 2DEG quantum well)
            top_mask = depth_nm <= 120.0
            if np.count_nonzero(top_mask) < 4:
                top_mask = np.ones_like(depth_nm, dtype=bool)
            d_cut = depth_nm[top_mask]
            order_d = np.argsort(d_cut)
            bands = [
                {"label": "Ec", "y": Ec_arr[top_mask, ix_mid][order_d]},
                {"label": "Ev", "y": Ev_arr[top_mask, ix_mid][order_d]},
                {"label": "EF (0 eV)", "y": np.zeros_like(d_cut)},
            ]
            add({"kind": "band", "title": f"{sim['id']}: vertical band diagram under gate (x={x[ix_mid]:.2f} um)",
                 "x": d_cut[order_d], "xlabel": "Depth from top (nm)", "bands": bands})
            add({"kind": "ns_cut", "title": f"{sim['id']}: 2DEG electron density cut under gate",
                 "x": d_cut[order_d], "y": np.maximum(n_arr[top_mask, ix_mid][order_d], 1.0)})
            if "ns_vs_bias" in f and "sweep_bias" in f:
                add({"kind": "ns_vg", "title": f"{sim['id']}: 2DEG sheet density ns vs Vg",
                     "x": np.asarray(f["sweep_bias"], dtype=float),
                     "y": np.asarray(f["ns_vs_bias"], dtype=float)})
        else:
            bands = [
                {"label": "Ec", "y": ei + 0.5 * mat.Eg},
                {"label": "Ev", "y": ei - 0.5 * mat.Eg},
                {"label": "Ei", "y": ei},
                {"label": "EFn", "y": ei + mat.V_T * np.log(n / mat.ni)},
                {"label": "EFp", "y": ei - mat.V_T * np.log(p / mat.ni)},
            ]
            add({"kind": "band", "title": f"{sim['id']}: band diagram, y={y[iy]:.4g} um", "x": x, "bands": bands})
        add({"kind": "field", "title": f"{sim['id']}: electrostatic potential", "x": x, "y": y,
             "z": psi, "label": "Potential (V)", "cmap": "viridis", "colorscale": "Viridis"})
        add({"kind": "field", "title": f"{sim['id']}: electron density", "x": x, "y": y,
             "z": np.where(si, np.log10(np.maximum(np.asarray(f["n"], dtype=float), 1.0)), np.nan),
             "label": "log10(n / cm^-3)", "cmap": "inferno", "colorscale": "Inferno"})

    for bench in data["benchmarks"]:
        rows = bench["rows"]
        for device in dict.fromkeys(r.get("device") for r in rows):
            dr = [r for r in rows if r.get("device") == device]
            for kind, field in (("time", "wall_time_s"), ("memory", "peak_rss_mb")):
                series: dict[str, list] = {}
                for r in dr:
                    if r.get("status") != "ok":
                        continue
                    x, y = r.get("nodes"), r.get(field)
                    if x and y and x > 0 and y > 0:
                        label = f"{r.get('code', '')}/{r.get('backend', '')}"
                        series.setdefault(label, []).append((x, y))
                if series:
                    add({"kind": kind, "title": f"{Path(bench['source']).stem}: {device} {kind}",
                         "series": {k: sorted(v) for k, v in series.items()}})

            # Overlay I-V curves at the largest mesh for which a successful result exists.
            available = [r for r in dr if r.get("_curves") and r.get("status") == "ok"]
            if available:
                size = max(r.get("nodes") or 0 for r in available)
                curves = []
                for r in available:
                    if (r.get("nodes") or 0) == size:
                        c = r["_curves"][0]
                        curves.append({**c, "label": f"{r.get('code')}/{r.get('backend')} {c['label']}"})
                if curves:
                    add({"kind": "iv", "title": f"{Path(bench['source']).stem}: {device}, {size} nodes",
                         "curves": curves})
    return figs


def save_png(spec: dict, directory: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from simtcad.viz.plotter import apply_ieee_style

    with plt.rc_context():
        apply_ieee_style()
        # Use mathtext consistently so special characters in labels remain safe.
        plt.rcParams["text.usetex"] = False
        kind = spec["kind"]
        if kind == "iv":
            fig, (log, lin) = plt.subplots(1, 2, figsize=(7.1, 2.9), dpi=300)
            for c in spec["curves"]:
                v, i = _arr(c["voltage"]), _arr(c["current"])
                positive = np.where(np.abs(i) > 0, np.abs(i), np.nan)
                log.semilogy(v, positive, marker="o", ms=2, lw=1, label=c["label"])
                lin.plot(v, i, marker="o", ms=2, lw=1, label=c["label"])
            for ax, label in ((log, "|Current| (A/cm)"), (lin, "Current (A/cm)")):
                ax.set_xlabel("Voltage (V)")
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.3)
            log.legend(fontsize=5.5, frameon=False)
        elif kind == "band":
            fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=300)
            for b in spec["bands"]:
                ax.plot(spec["x"], b["y"], lw=1, label=b["label"])
            ax.set_xlabel(spec.get("xlabel", "x (um)"))
            ax.set_ylabel("Energy (eV)")
            ax.legend(fontsize=6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
            ax.grid(True, alpha=0.3)
        elif kind == "ns_vg":
            fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=300)
            ax.plot(spec["x"], np.asarray(spec["y"]) / 1e12, marker="o", ms=2.5, lw=1.2)
            ax.set_xlabel("Gate Voltage Vg (V)")
            ax.set_ylabel("2DEG Sheet Density ns (1e12 cm^-2)")
            ax.grid(True, alpha=0.3)
        elif kind == "ns_cut":
            fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=300)
            ax.semilogy(spec["x"], np.maximum(np.asarray(spec["y"]), 1.0), lw=1.2)
            ax.set_xlabel("Depth from top (nm)")
            ax.set_ylabel("Electron Density n (cm^-3)")
            ax.grid(True, alpha=0.3)
        elif kind == "field":
            fig, ax = plt.subplots(figsize=(4.8, 3.1), dpi=300)
            z = spec["z"]
            im = ax.pcolormesh(spec["x"], spec["y"], z, shading="nearest", cmap=spec["cmap"])
            ax.set_xlim(float(spec["x"][0]), float(spec["x"][-1]))
            ax.set_ylim(float(spec["y"][0]), float(spec["y"][-1]))
            finite = z[np.isfinite(z)]
            if finite.size and float(np.min(finite)) < float(np.max(finite)):
                ax.contour(spec["x"], spec["y"], z, levels=8, colors="white", linewidths=0.35, alpha=0.5)
            fig.colorbar(im, ax=ax, label=spec["label"])
            ax.set_xlabel("x (um)")
            ax.set_ylabel("y (um)")
        else:
            fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=300)
            for label, pts in spec["series"].items():
                ax.loglog([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, lw=1, label=label)
            ax.set_xlabel("Mesh nodes")
            ax.set_ylabel("Wall time (s)" if kind == "time" else "Peak RSS (MB)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=5.5, frameon=False)
        fig.suptitle(spec["title"].replace("$", ""), fontsize=8)
        fig.tight_layout()
        path = directory / (spec["name"] + ".png")
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata={"Software": "SimTCAD"})
        plt.close(fig)
    return path


def make_plotly(spec: dict, lang: str = "ko"):
    import plotly.graph_objects as go

    ko = lang == "ko"
    kind = spec["kind"]
    fig = go.Figure()
    layout: dict[str, Any] = dict(
        title=spec["title"], template="plotly_white", autosize=True,
        height=480, hovermode="closest", margin=dict(l=70, r=30, t=90, b=60),
    )
    if kind == "iv":
        curves = spec["curves"]
        n = len(curves)
        for c in curves:
            i = _arr(c["current"])
            absolute = np.where(np.abs(i) > 0, np.abs(i), np.nan)
            fig.add_trace(go.Scatter(
                x=_list(_arr(c["voltage"])), y=_list(absolute), name=c["label"],
                mode="lines+markers", legendgroup=c["label"],
                hovertemplate="V = %{x:.5g} V<br>|I| = %{y:.5g} A/cm<extra>%{fullData.name}</extra>",
            ))
        for c in curves:
            fig.add_trace(go.Scatter(
                x=_list(_arr(c["voltage"])), y=_list(_arr(c["current"])), name=c["label"],
                mode="lines+markers", legendgroup=c["label"], visible=False,
                hovertemplate="V = %{x:.5g} V<br>I = %{y:.5g} A/cm<extra>%{fullData.name}</extra>",
            ))
        layout["xaxis"] = dict(title="Voltage (V)")
        layout["yaxis"] = dict(title="|Current| (A/cm)", type="log")
        layout["updatemenus"] = [dict(
            type="buttons", direction="right", x=0, y=1.15, showactive=True,
            buttons=[
                dict(label="로그" if ko else "Log", method="update",
                     args=[{"visible": [True] * n + [False] * n},
                           {"yaxis": {"title": {"text": "|Current| (A/cm)"}, "type": "log", "autorange": True}}]),
                dict(label="선형" if ko else "Linear", method="update",
                     args=[{"visible": [False] * n + [True] * n},
                           {"yaxis": {"title": {"text": "Current (A/cm)"}, "type": "linear", "autorange": True}}]),
            ],
        )]
    elif kind == "band":
        xl = spec.get("xlabel", "x (µm)")
        for b in spec["bands"]:
            fig.add_trace(go.Scatter(x=_list(spec["x"]), y=_list(b["y"]), name=b["label"], mode="lines",
                                     hovertemplate=xl + " = %{x:.5g}<br>E = %{y:.5g} eV<extra>%{fullData.name}</extra>"))
        layout["xaxis"] = dict(title=xl)
        layout["yaxis"] = dict(title="Energy (eV)")
    elif kind == "ns_vg":
        fig.add_trace(go.Scatter(
            x=_list(spec["x"]), y=_list(np.asarray(spec["y"]) / 1e12), name="n_s", mode="lines+markers",
            hovertemplate="Vg = %{x:.4g} V<br>n_s = %{y:.4g} ×10¹² cm⁻²<extra></extra>",
        ))
        layout["xaxis"] = dict(title="Gate Voltage Vg (V)")
        layout["yaxis"] = dict(title="2DEG Sheet Density n_s (10¹² cm⁻²)")
    elif kind == "ns_cut":
        fig.add_trace(go.Scatter(
            x=_list(spec["x"]), y=_list(np.maximum(np.asarray(spec["y"]), 1.0)), name="n(depth)", mode="lines",
            hovertemplate="Depth = %{x:.4g} nm<br>n = %{y:.4e} cm⁻³<extra></extra>",
        ))
        layout["xaxis"] = dict(title="Depth from top (nm)")
        layout["yaxis"] = dict(title="Electron Density n (cm⁻³)", type="log")
    elif kind == "field":
        x, y, z = _list(spec["x"]), _list(spec["y"]), _list(spec["z"])
        hover = "x = %{x:.5g} µm<br>y = %{y:.5g} µm<br>" + spec["label"] + " = %{z:.5g}<extra></extra>"
        fig.add_trace(go.Heatmap(x=x, y=y, z=z, colorscale=spec["colorscale"],
                                 colorbar=dict(title=spec["label"]), hovertemplate=hover))
        fig.add_trace(go.Contour(x=x, y=y, z=z, colorscale=spec["colorscale"],
                                 contours=dict(coloring="none", showlines=True),
                                 line=dict(color="rgba(255,255,255,0.55)", width=1),
                                 showscale=False, hoverinfo="skip"))
        layout["xaxis"] = dict(title="x (µm)")
        layout["yaxis"] = dict(title="y (µm)")
        layout["updatemenus"] = [dict(
            type="buttons", direction="right", x=0, y=1.15, showactive=True,
            buttons=[
                dict(label="히트맵 + 등고선" if ko else "Heatmap + contours", method="restyle",
                     args=[{"visible": [True, True]}]),
                dict(label="히트맵" if ko else "Heatmap", method="restyle",
                     args=[{"visible": [True, False]}]),
                dict(label="등고선" if ko else "Contours", method="update",
                     args=[{"visible": [False, True]}, {}]),
            ],
        )]
        fig.add_trace(go.Contour(
            x=x, y=y, z=z, colorscale=spec["colorscale"],
            contours=dict(coloring="heatmap"), colorbar=dict(title=spec["label"]),
            hovertemplate=hover, visible=False))
        layout["updatemenus"][0]["buttons"] = [
            dict(label="히트맵 + 등고선" if ko else "Heatmap + contours", method="restyle",
                 args=[{"visible": [True, True, False]}]),
            dict(label="히트맵" if ko else "Heatmap", method="restyle",
                 args=[{"visible": [True, False, False]}]),
            dict(label="등고선" if ko else "Contours", method="restyle",
                 args=[{"visible": [False, False, True]}]),
        ]
    else:
        ylabel = "Wall time (s)" if kind == "time" else "Peak RSS (MB)"
        for label, pts in spec["series"].items():
            fig.add_trace(go.Scatter(
                x=[p[0] for p in pts], y=[p[1] for p in pts], name=label, mode="lines+markers",
                hovertemplate="Nodes = %{x}<br>" + ylabel + " = %{y:.5g}<extra>%{fullData.name}</extra>",
            ))
        layout["xaxis"] = dict(title="Mesh nodes", type="log")
        layout["yaxis"] = dict(title=ylabel, type="log")
    fig.update_layout(**layout)
    return fig
