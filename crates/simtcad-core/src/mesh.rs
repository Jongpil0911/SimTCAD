//! 2D structured non-uniform tensor-product FVM mesh, regions, contacts, and doping.

use std::collections::BTreeMap;

/// Region material identifier for a 2D mesh cell.
///
/// Extended region IDs (>= 3) are reserved for heterojunction materials
/// (e.g. GaN, AlGaN, AlN, p-GaN, SiN) when porting the GaN branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RegionType {
    Silicon = 1,
    Oxide = 2,
}

impl RegionType {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            1 => Some(Self::Silicon),
            2 => Some(Self::Oxide),
            _ => None,
        }
    }
}

/// Boundary contact kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactKind {
    Ohmic,
    Gate,
    // TODO(GaN): Schottky { barrier_height_ev: f64, v_th_n: f64, v_th_p: f64 }
}

impl ContactKind {
    pub fn from_str_kind(s: &str) -> Option<Self> {
        match s {
            "ohmic" => Some(Self::Ohmic),
            "gate" => Some(Self::Gate),
            _ => None,
        }
    }
}

/// Boundary contact definition on a 2D mesh.
#[derive(Debug, Clone)]
pub struct Contact {
    pub name: String,
    pub kind: ContactKind,
    /// Flattened node indices (iy * nx + ix).
    pub node_indices: Vec<usize>,
    /// Phi_ms [V] for gate contacts (V_eff = V_g - Phi_ms).
    pub workfunction_shift: f64,
}

/// 2D tensor-product finite-volume (Voronoi box) mesh.
///
/// Coordinates are in centimeters [cm].
/// Node index convention: k = iy * nx + ix, with x increasing left->right, y increasing bottom->top.
#[derive(Debug, Clone)]
pub struct Mesh2D {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Flattened (ny-1) * (nx-1) array in row-major order: iy * (nx - 1) + ix.
    pub cell_region: Vec<i32>,
    /// Flattened ny * nx array [cm^-3], N_D - N_A.
    pub net_doping: Vec<f64>,
    /// Flattened ny * nx array [cm^-3], N_D + N_A.
    pub total_doping: Vec<f64>,
    pub contacts: BTreeMap<String, Contact>,
    /// Out-of-plane device width W [cm].
    pub width: f64,
}

impl Mesh2D {
    #[inline]
    pub fn nx(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y.len()
    }

    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.x.len() * self.y.len()
    }

    #[inline]
    pub fn idx(&self, ix: usize, iy: usize) -> usize {
        iy * self.nx() + ix
    }

    #[inline]
    pub fn cell_region_at(&self, ix: usize, iy: usize) -> i32 {
        self.cell_region[iy * (self.nx() - 1) + ix]
    }

    /// True if node touches at least one SILICON cell.
    pub fn node_is_silicon(&self) -> Vec<bool> {
        let nx = self.nx();
        let ny = self.ny();
        let mut mask = vec![false; nx * ny];
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                if self.cell_region_at(ix, iy) == RegionType::Silicon as i32 {
                    mask[iy * nx + ix] = true;
                    mask[iy * nx + (ix + 1)] = true;
                    mask[(iy + 1) * nx + ix] = true;
                    mask[(iy + 1) * nx + (ix + 1)] = true;
                }
            }
        }
        mask
    }

    /// Area [cm^2] of each node's Voronoi control volume inside SILICON cells.
    pub fn silicon_control_volume(&self) -> Vec<f64> {
        let nx = self.nx();
        let ny = self.ny();
        let mut vol = vec![0.0_f64; nx * ny];
        for iy in 0..(ny - 1) {
            let dy = self.y[iy + 1] - self.y[iy];
            for ix in 0..(nx - 1) {
                if self.cell_region_at(ix, iy) == RegionType::Silicon as i32 {
                    let q = 0.25 * dy * (self.x[ix + 1] - self.x[ix]);
                    vol[iy * nx + ix] += q;
                    vol[iy * nx + (ix + 1)] += q;
                    vol[(iy + 1) * nx + ix] += q;
                    vol[(iy + 1) * nx + (ix + 1)] += q;
                }
            }
        }
        vol
    }

    /// Total Voronoi box area [cm^2] (Si + Oxide) for each node.
    pub fn total_control_volume(&self) -> Vec<f64> {
        let nx = self.nx();
        let ny = self.ny();
        let mut vol = vec![0.0_f64; nx * ny];
        for iy in 0..(ny - 1) {
            let dy = self.y[iy + 1] - self.y[iy];
            for ix in 0..(nx - 1) {
                let q = 0.25 * dy * (self.x[ix + 1] - self.x[ix]);
                vol[iy * nx + ix] += q;
                vol[iy * nx + (ix + 1)] += q;
                vol[(iy + 1) * nx + ix] += q;
                vol[(iy + 1) * nx + (ix + 1)] += q;
            }
        }
        vol
    }
}

/// Create `n` points from `start` to `end`; `bias > 1` clusters near `start`.
pub fn graded_1d(start: f64, end: f64, n: usize, bias: f64) -> Vec<f64> {
    assert!(n >= 2);
    let mut out = Vec::with_capacity(n);
    let inv = 1.0 / ((n - 1) as f64);
    let linear = (bias - 1.0).abs() < 1e-12;
    let denom = if linear { 1.0 } else { bias.exp() - 1.0 };
    for i in 0..n {
        let t = (i as f64) * inv;
        let s = if linear {
            t
        } else {
            ((bias * t).exp() - 1.0) / denom
        };
        out.push(start + (end - start) * s);
    }
    out
}

/// Concatenate sorted 1D grid segments, removing duplicate boundary points.
pub fn merge_grid_segments(segments: &[Vec<f64>]) -> Vec<f64> {
    let mut pts: Vec<f64> = segments.iter().flat_map(|s| s.iter().copied()).collect();
    pts.sort_by(|a, b| a.total_cmp(b));
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        if out.last().map_or(true, |&prev| p - prev > 1e-13) {
            out.push(p);
        }
    }
    out
}

/// Build a 2D planar Silicon PN junction diode mesh matching Python `build_pn_diode_2d`.
#[allow(clippy::too_many_arguments)]
pub fn build_pn_diode_2d(
    length_um: f64,
    height_um: f64,
    junction_um: f64,
    na: f64,
    nd: f64,
    nx_half: usize,
    ny: usize,
    grade_junction: f64,
    width_cm: f64,
) -> Mesh2D {
    let l = length_um * 1e-4;
    let h = height_um * 1e-4;
    let xj = junction_um * 1e-4;

    let mut x_left: Vec<f64> = graded_1d(0.0, xj, nx_half, grade_junction)
        .into_iter()
        .rev()
        .map(|v| xj - v)
        .collect();
    let x_right = graded_1d(xj, l, nx_half, grade_junction);
    let x = merge_grid_segments(&[std::mem::take(&mut x_left), x_right]);

    let y: Vec<f64> = (0..ny)
        .map(|i| h * (i as f64) / ((ny - 1).max(1) as f64))
        .collect();

    let nx = x.len();
    let ny_n = y.len();
    let cell_region = vec![RegionType::Silicon as i32; (ny_n - 1) * (nx - 1)];

    let mut net = vec![0.0_f64; ny_n * nx];
    let mut tot = vec![0.0_f64; ny_n * nx];
    for iy in 0..ny_n {
        for ix in 0..nx {
            let xv = x[ix];
            let k = iy * nx + ix;
            if xv < xj - 1e-12 {
                net[k] = -na;
                tot[k] = na;
            } else if xv > xj + 1e-12 {
                net[k] = nd;
                tot[k] = nd;
            } else {
                net[k] = 0.5 * (nd - na);
                tot[k] = 0.5 * (nd + na);
            }
        }
    }

    let anode_nodes: Vec<usize> = (0..ny_n).map(|iy| iy * nx).collect();
    let cathode_nodes: Vec<usize> = (0..ny_n).map(|iy| iy * nx + (nx - 1)).collect();

    let mut contacts = BTreeMap::new();
    contacts.insert(
        "anode".to_string(),
        Contact {
            name: "anode".to_string(),
            kind: ContactKind::Ohmic,
            node_indices: anode_nodes,
            workfunction_shift: 0.0,
        },
    );
    contacts.insert(
        "cathode".to_string(),
        Contact {
            name: "cathode".to_string(),
            kind: ContactKind::Ohmic,
            node_indices: cathode_nodes,
            workfunction_shift: 0.0,
        },
    );

    Mesh2D {
        x,
        y,
        cell_region,
        net_doping: net,
        total_doping: tot,
        contacts,
        width: width_cm,
    }
}

/// Build a 2D planar long-channel n-MOSFET mesh matching Python `build_mosfet_2d`.
#[allow(clippy::too_many_arguments)]
pub fn build_mosfet_2d(
    l_gate_um: f64,
    l_sd_um: f64,
    h_si_um: f64,
    t_ox_nm: f64,
    xj_um: f64,
    na_sub: f64,
    nd_sd: f64,
    workfunction_shift: f64,
    width_cm: f64,
    nx_sd: usize,
    nx_ch: usize,
    ny_si_surf: usize,
    ny_si_bulk: usize,
    ny_ox: usize,
    gaussian_doping: bool,
) -> Mesh2D {
    let l_sd = l_sd_um * 1e-4;
    let l_g = l_gate_um * 1e-4;
    let l_tot = 2.0 * l_sd + l_g;
    let h_si = h_si_um * 1e-4;
    let t_ox = t_ox_nm * 1e-7;
    let xj = xj_um * 1e-4;

    let x_src: Vec<f64> = graded_1d(0.0, l_sd, nx_sd, 1.5)
        .into_iter()
        .rev()
        .map(|v| l_sd - v)
        .collect();
    let x_ch_l = graded_1d(l_sd, l_sd + 0.5 * l_g, nx_ch / 2 + 1, 1.6);
    let x_ch_r: Vec<f64> = graded_1d(0.0, 0.5 * l_g, nx_ch / 2 + 1, 1.6)
        .into_iter()
        .rev()
        .map(|v| (l_sd + l_g) - v)
        .collect();
    let x_drn = graded_1d(l_sd + l_g, l_tot, nx_sd, 1.5);
    let x = merge_grid_segments(&[x_src, x_ch_l, x_ch_r, x_drn]);

    let y_bulk: Vec<f64> = graded_1d(0.0, h_si - xj, ny_si_bulk, 1.6)
        .into_iter()
        .rev()
        .map(|v| (h_si - xj) - v)
        .collect();
    let y_surf: Vec<f64> = graded_1d(0.0, xj, ny_si_surf, 2.5)
        .into_iter()
        .rev()
        .map(|v| h_si - v)
        .collect();
    let y_ox: Vec<f64> = (0..ny_ox)
        .map(|i| h_si + t_ox * (i as f64) / ((ny_ox - 1).max(1) as f64))
        .collect();
    let y = merge_grid_segments(&[y_bulk, y_surf, y_ox]);

    let nx = x.len();
    let ny_n = y.len();
    let mut iy_iface = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &yv) in y.iter().enumerate() {
        let d = (yv - h_si).abs();
        if d < best_d {
            best_d = d;
            iy_iface = i;
        }
    }

    let mut cell_region = vec![RegionType::Silicon as i32; (ny_n - 1) * (nx - 1)];
    for iy in iy_iface..(ny_n - 1) {
        for ix in 0..(nx - 1) {
            cell_region[iy * (nx - 1) + ix] = RegionType::Oxide as i32;
        }
    }

    let mut net = vec![0.0_f64; ny_n * nx];
    let mut tot = vec![0.0_f64; ny_n * nx];
    let sigma_y = xj / ((nd_sd / na_sub).max(10.0).ln()).sqrt();
    let sigma_x = 0.7 * sigma_y;

    for iy in 0..ny_n {
        let yv = y[iy];
        let depth = h_si - yv;
        for ix in 0..nx {
            let xv = x[ix];
            let (nd, na) = if gaussian_doping {
                if yv <= h_si + 1e-12 {
                    let dx_s = (xv - l_sd).max(0.0);
                    let dx_d = ((l_sd + l_g) - xv).max(0.0);
                    let dy_pos = depth.max(0.0);
                    let nd_s = nd_sd
                        * (-0.5 * (dx_s / sigma_x).powi(2) - 0.5 * (dy_pos / sigma_y).powi(2))
                            .exp();
                    let nd_d = nd_sd
                        * (-0.5 * (dx_d / sigma_x).powi(2) - 0.5 * (dy_pos / sigma_y).powi(2))
                            .exp();
                    (nd_s + nd_d, na_sub)
                } else {
                    (0.0, 0.0)
                }
            } else {
                let in_src =
                    xv <= l_sd + 1e-12 && depth >= -1e-12 && depth <= xj + 1e-12;
                let in_drn =
                    xv >= l_sd + l_g - 1e-12 && depth >= -1e-12 && depth <= xj + 1e-12;
                let nd = if (in_src || in_drn) && yv <= h_si + 1e-12 {
                    nd_sd
                } else {
                    0.0
                };
                let na = if yv <= h_si + 1e-12 { na_sub } else { 0.0 };
                (nd, na)
            };
            let k = iy * nx + ix;
            net[k] = nd - na;
            tot[k] = nd + na;
        }
    }

    let mut src_nodes = Vec::new();
    let mut drn_nodes = Vec::new();
    let mut gate_nodes = Vec::new();
    let mut bulk_nodes = Vec::new();
    let y_top = *y.last().unwrap();
    let y_bot = y[0];
    for iy in 0..ny_n {
        let yv = y[iy];
        for ix in 0..nx {
            let xv = x[ix];
            let k = iy * nx + ix;
            if yv == h_si && xv <= 0.6 * l_sd + 1e-12 {
                src_nodes.push(k);
            }
            if yv == h_si && xv >= l_tot - 0.6 * l_sd - 1e-12 {
                drn_nodes.push(k);
            }
            if yv == y_top && xv >= l_sd - 1e-12 && xv <= l_sd + l_g + 1e-12 {
                gate_nodes.push(k);
            }
            if yv == y_bot {
                bulk_nodes.push(k);
            }
        }
    }

    let mut contacts = BTreeMap::new();
    contacts.insert(
        "source".to_string(),
        Contact {
            name: "source".to_string(),
            kind: ContactKind::Ohmic,
            node_indices: src_nodes,
            workfunction_shift: 0.0,
        },
    );
    contacts.insert(
        "drain".to_string(),
        Contact {
            name: "drain".to_string(),
            kind: ContactKind::Ohmic,
            node_indices: drn_nodes,
            workfunction_shift: 0.0,
        },
    );
    contacts.insert(
        "gate".to_string(),
        Contact {
            name: "gate".to_string(),
            kind: ContactKind::Gate,
            node_indices: gate_nodes,
            workfunction_shift,
        },
    );
    contacts.insert(
        "bulk".to_string(),
        Contact {
            name: "bulk".to_string(),
            kind: ContactKind::Ohmic,
            node_indices: bulk_nodes,
            workfunction_shift: 0.0,
        },
    );

    Mesh2D {
        x,
        y,
        cell_region,
        net_doping: net,
        total_doping: tot,
        contacts,
        width: width_cm,
    }
}
