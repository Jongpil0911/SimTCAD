"""Standalone 3D steady lattice-heat solver for a finite-width GaN device on a substrate.

Cell-centred finite volumes, quarter symmetry in x (lateral) and z (gate-width direction).
Units: lengths in um on input, power density in W/mm of gate width.
Bottom: 300 K; all other outer surfaces: adiabatic.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from simtcad.device.thermal import THERMAL_MATERIALS, _graded_spacings


def _axis(inner: float, outer: float, n_inner: int, hmax: float) -> np.ndarray:
    a = np.linspace(0.0, inner, n_inner + 1)
    if outer <= inner:
        return a
    rest = _graded_spacings(outer - inner, inner / n_inner, 1.35, hmax)
    return np.concatenate([a, inner + np.cumsum(rest)])


def solve_3d(substrate, t_sub_um, power, gate_width_um, t_gan_um, source_um,
             lateral_size_um, depth_size_um, tbr=0.0, nonlinear=True):
    """Return centre and peak thermal resistance [K mm/W]."""
    x = _axis(source_um / 2.0, lateral_size_um / 2.0, 6, max(lateral_size_um / 24.0, 1.0))
    z = _axis(gate_width_um / 2.0, depth_size_um / 2.0, 6, max(depth_size_um / 24.0, 1.0))
    n_sub, n_gan = 24, 8
    # substrate cells become finer toward the GaN interface
    ds = np.geomspace(t_sub_um, t_sub_um / 40.0, n_sub)
    ds *= t_sub_um / ds.sum()
    dg = np.full(n_gan, t_gan_um / n_gan)
    dy_um = np.concatenate([ds, dg])
    dx, dy, dz = np.diff(x) * 1e-6, dy_um * 1e-6, np.diff(z) * 1e-6
    nx, ny, nz = len(dx), len(dy), len(dz)
    shape = (ny, nx, nz)
    N = nx * ny * nz
    idx = np.arange(N).reshape(shape)

    ms, mg = THERMAL_MATERIALS[substrate], THERMAL_MATERIALS["gan"]
    k0 = np.empty(shape)
    alpha = np.empty(shape)
    k0[:n_sub] = ms.kappa_300
    alpha[:n_sub] = ms.alpha
    k0[n_sub:] = mg.kappa_300
    alpha[n_sub:] = mg.alpha


    pairs = []
    # y: vertical
    a, b = idx[:-1], idx[1:]
    area = np.broadcast_to(dx[None, :, None] * dz[None, None, :], a.shape)
    ra = np.zeros(a.shape)
    ra[n_sub - 1] = tbr
    pairs.append((a.ravel(), b.ravel(), area.ravel(),
                  np.broadcast_to(dy[:-1, None, None] / 2, a.shape).ravel(),
                  np.broadcast_to(dy[1:, None, None] / 2, a.shape).ravel(), ra.ravel()))
    for axis, d in ((1, dx), (2, dz)):
        sl1 = [slice(None)] * 3
        sl2 = [slice(None)] * 3
        sl1[axis] = slice(0, -1)
        sl2[axis] = slice(1, None)
        s1, s2 = tuple(sl1), tuple(sl2)
        a, b = idx[s1], idx[s2]
        if axis == 1:
            area = np.broadcast_to(dy[:, None, None] * dz[None, None, :], shape)[s1]
            hb = np.broadcast_to(dx[None, :, None], shape)
        else:
            area = np.broadcast_to(dy[:, None, None] * dx[None, :, None], shape)[s1]
            hb = np.broadcast_to(dz[None, None, :], shape)
        pairs.append((a.ravel(), b.ravel(), area.ravel(), hb[s1].ravel() / 2, hb[s2].ravel() / 2,
                      np.zeros(a.size)))

    A_i = np.concatenate([p[0] for p in pairs])
    B_i = np.concatenate([p[1] for p in pairs])
    AR = np.concatenate([p[2] for p in pairs])
    HA = np.concatenate([p[3] for p in pairs])
    HB = np.concatenate([p[4] for p in pairs])
    RB = np.concatenate([p[5] for p in pairs])

    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    F = np.zeros(shape)
    mask = (xc[:, None] < source_um / 2) & (zc[None, :] < gate_width_um / 2)
    F[-1] = np.where(mask, dx[:, None] * dz[None, :], 0.0)
    total_quarter = 0.25 * power * 1000.0 * (gate_width_um * 1e-6)
    # Quarter domain: half of the source length and half of the gate width. W/mm * 1000 = W/m.
    F *= total_quarter / F.sum()
    F = F.ravel()

    bottom = idx[0].ravel()
    bottom_area = (dx[:, None] * dz[None, :]).ravel()
    T = np.full(N, 300.0)
    converged = False
    for it in range(1, 101):
        k = (k0 * (T.reshape(shape) / 300.0) ** (-alpha)) if nonlinear else k0
        k = np.asarray(k).ravel()
        G = AR / (HA / k[A_i] + HB / k[B_i] + RB)
        gb = bottom_area / (dy[0] / 2 / k[bottom])
        diag = np.bincount(A_i, G, minlength=N) + np.bincount(B_i, G, minlength=N)
        diag[bottom] += gb
        M = sparse.coo_matrix(
            (np.concatenate([diag, -G, -G]),
             (np.concatenate([idx.ravel(), A_i, B_i]), np.concatenate([idx.ravel(), B_i, A_i]))),
            shape=(N, N)).tocsc()
        rhs = F.copy()
        rhs[bottom] += gb * 300.0
        Tn = spsolve(M, rhs)
        err = float(np.max(np.abs(Tn - T)))
        T = Tn
        if not nonlinear or err < 1e-5:
            converged = True
            break
    if not converged or not np.all(np.isfinite(T)):
        raise RuntimeError("3D thermal solve did not converge")
    Tg = T.reshape(shape)
    peak = float(Tg.max())
    centre = float(Tg[-1, 0, 0])
    return {"P_W_per_mm": float(power), "T_peak_K": peak, "T_centre_K": centre,
            "Rth_peak_Kmm_W": (peak - 300.0) / power,
            "Rth_centre_Kmm_W": (centre - 300.0) / power,
            "iterations": it, "cells": N}
