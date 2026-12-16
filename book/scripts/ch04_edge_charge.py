"""Chapter 4, surface charge density on a microstrip and its edge singularity: figures/data/ch04_edge_charge.dat.

Microstrip w = h = 0.5 mm, zero thickness, eps_r = 4.4, strip at 1 V, grounded box 640 h, default graded mesh
(refine = 1/4). The nodal charges are the reaction K Phi at the strip nodes (the discrete charge of Chapter 4,
the same as the energy capacitance when summed); a nodal density is the nodal charge divided by the half-length of
the two strip edges that touch the node (both faces of the strip together). Columns: x/h of the node, distance to
the nearer edge divided by h, density sigma [nC/m^2] (for 1 V), and sigma * sqrt(distance/h) (tends to a constant
at the edge if sigma ~ r^{-1/2}). The fit of log sigma against log distance over 1e-4 h < r < 1e-2 h is printed.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch04_edge_charge.py
"""
import numpy as np

from ch03_common import BOX, EPS_R, H_SUB, write_table
from sifem import mesh2d, rlgc_static

mesh = mesh2d.microstrip(H_SUB, H_SUB, box=(BOX, BOX), refine=0.25)
phi, K = rlgc_static.solve_potentials(mesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"])
react = K @ phi[:, 0]
edges = mesh.curves["strip1"]
nodes = np.unique(edges)
half = np.zeros(mesh.n_nodes)
ln = np.hypot(*(mesh.nodes[edges[:, 0]] - mesh.nodes[edges[:, 1]]).T)
np.add.at(half, edges[:, 0], ln / 2)
np.add.at(half, edges[:, 1], ln / 2)
x = mesh.nodes[nodes, 0] / H_SUB
order = np.argsort(x)
nodes, x = nodes[order], x[order]
sig = react[nodes] / half[nodes]
dist = 0.5 - np.abs(x)
Q = react[nodes].sum()
print(f"nodes on strip {len(nodes)}, total charge {Q * 1e12:.4f} pC/m (C = {Q * 1e12:.4f} pF/m), mesh {mesh.n_nodes}")
keep = dist > 0  # the two end nodes (dist = 0) carry the charge of half an element: left out of the density plot
rows = [[xx, d, s * 1e9, s * 1e9 * np.sqrt(d)] for xx, d, s in zip(x[keep], dist[keep], sig[keep])]
sel = keep & (dist > 1e-4) & (dist < 1e-2) & (x > 0)
pfit = np.polyfit(np.log(dist[sel]), np.log(sig[sel]), 1)[0]
print(f"slope of log sigma vs log distance (1e-4 h .. 1e-2 h, right edge): {pfit:.3f} (expected -0.5)")
print(f"density at the centre: {sig[np.argmin(np.abs(x))] * 1e9:.2f} nC/m^2; parallel-plate value "
      f"eps0 eps_r V/h = {8.8541878128e-12 * EPS_R / H_SUB * 1e9:.2f} nC/m^2")
write_table("ch04_edge_charge.dat", ["x", "dist", "sigma", "scaled"], rows)
