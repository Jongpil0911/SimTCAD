# 3D visualization of SimTCAD results (VTK / ParaView)

SimTCAD can write solved device fields to VTK XML files that open directly in
[ParaView](https://www.paraview.org/) (open source) or any other VTK reader.

## Export

Python API:

```python
import simtcad as ot

dev = ot.mosfet()
res = dev.solve(bias={"gate": 1.5, "drain": 0.05})
res.to_vtk("mosfet.vtu")          # UnstructuredGrid
res.to_vtk("mosfet.vts")          # StructuredGrid (tensor-product meshes)
res.to_vtk("mosfet_3d.vts", extrude_um=1.0, extrude_layers=4)   # extrude a 2D result along z

# Low-level solver results (2D, 3D, unstructured 2D) have the same method:
#   solver_result_3d.to_vtk("device3d.vtu")
from simtcad.io import export_vtk
export_vtk(res, "mosfet_nm.vtu", length_unit="nm")
```

Command line:

```bash
simtcad export-vtk fields.npz -o fields.vtu          # from an NPZ archive (x, y, [z], psi, n, p, net_doping)
simtcad export-vtk --case all -o results/viz3d       # built-in validation cases
simtcad export-vtk --case mosfet2d --format vts
```

Built-in cases: `diode3d` (3D PN diode at Va = 0.6 V), `mosfet3d` (extruded 3D
MOSFET, Vg = 2 V, Vd = 0.05 V), `mosfet3d_narrow` (narrow-width 3D MOSFET with
recessed STI, W = 0.4 um, Vg = 1.6 V), `mosfet2d` (2D MOSFET field case,
Vg = 2 V, Vd = 1.5 V, also written extruded to 1 um as `mosfet2d_extruded`).

## File contents

Coordinates are written in micrometres by default (`length_unit`: `um`, `nm`, `cm`).

| Array | Location | Meaning |
|---|---|---|
| `psi` | point | electrostatic potential [V] |
| `n`, `p` | point | electron / hole density [cm^-3] |
| `log10_n`, `log10_p` | point | log10 of carrier densities |
| `E` | point | electric field vector -grad(psi) [V/cm], 3 components |
| `E_mag` | point | \|E\| [V/cm] |
| `net_doping` | point | N_D - N_A [cm^-3] |
| `log_signed_doping` | point | sign(N) log10(1 + \|N\|) |
| `region_id` | point and cell | material region id (1 silicon, 2 oxide, ...) |
| `contact_id` | point | 0 interior, otherwise contact index (listed in the `contacts` attribute) |
| `phin`, `phip` | point | quasi-Fermi potentials [V], Boltzmann relation; NaN in insulators |

The bias point is stored in the `bias` attribute of the root element.

## Viewing in ParaView

1. **File > Open** and select the `.vtu` or `.vts` file, then press **Apply**.
2. Choose the colour array in the toolbar drop-down (for example `psi`,
   `log10_n`, `E_mag`, `log_signed_doping`). **region_id** shows the device
   structure; use a categorical colour map for it.
3. **Clip** (toolbar scissors icon) cuts the device with a plane; move the plane
   origin and normal in the Properties panel to look inside.
4. **Slice** shows a planar cross-section; **Contour** draws iso-surfaces of the
   selected scalar.
5. **Threshold** on `region_id` hides or isolates one material, e.g. show only
   silicon or make the oxide transparent.
6. For the vector field `E`, apply **Glyph** with Vectors = `E` to draw arrows.
7. Rotate with the left mouse button, pan with the middle button, zoom with the
   wheel. **File > Save Screenshot** exports an image.

For 2D results the mesh lies in the z = 0 plane; use the extruded files for a
3D view.

## Notes

* The writer is pure NumPy and the standard library; no extra dependency is needed.
* Quasi-Fermi potentials are computed from the Boltzmann relations
  phin = psi - V_T ln(n / n_i), phip = psi + V_T ln(p / n_i).
