"""Chapter 3, coax convergence data: figures/data/ch03_coax_convergence.dat.

Same case as checks/check_01_coax.py (a = 0.5 mm, b = 1.75 mm, eps_r = 2.1, uniform meshes h = (b-a)/n).
Columns: n, h [mm], nodes, relative errors of C: total (C_h/C - 1), FEM part (C_h/C_poly - 1), polygon part
(C_poly/C - 1), surface-flux capacitance (C_flux/C - 1), and the asymptotic polygon estimate
-(h_b^2/12)(1/a^2 - 1/b^2)/ln(b/a) evaluated with the actual mean chord length on the inner circle.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_coax.py
"""
import numpy as np
from scipy.constants import epsilon_0

from ch03_common import write_table
from sifem import mesh2d, rlgc_static

A, B, EPS_R = 0.5e-3, 1.75e-3, 2.1
C_EX = 2 * np.pi * epsilon_0 * EPS_R / np.log(B / A)


def mean_radius(n):
    al = np.pi / n
    return np.cos(al) * np.log((1 + np.sin(al)) / np.cos(al)) / al


rows = []
for n in [4, 8, 16, 32, 64, 128]:
    h = (B - A) / n
    mesh = mesh2d.coax(A, B, h)
    caps = rlgc_static.capacitance(mesh, {"dielectric": EPS_R}, ["inner"], ["outer"], with_flux=True)
    na, nb = len(mesh.curves["inner"]), len(mesh.curves["outer"])
    c_poly = 2 * np.pi * epsilon_0 * EPS_R / np.log(B * mean_radius(nb) / (A * mean_radius(na)))
    ch, cf = caps["C"][0, 0], caps["C_flux"][0, 0]
    # asymptotic polygon error with the chord counts actually used: m(n) ~ 1 - pi^2/(3 n^2)
    asym = (-np.pi ** 2 / (3 * na ** 2) + np.pi ** 2 / (3 * nb ** 2)) / np.log(B / A)
    rows.append([n, h * 1e3, mesh.n_nodes, ch / C_EX - 1, ch / c_poly - 1, c_poly / C_EX - 1, cf / C_EX - 1, asym])
    print(f"n={n:4d} nodes={mesh.n_nodes:7d} chords inner/outer={na}/{nb} total={rows[-1][3]:+.3e} "
          f"fem={rows[-1][4]:+.3e} poly={rows[-1][5]:+.3e} flux={rows[-1][6]:+.3e} asym={asym:+.3e}")
write_table("ch03_coax_convergence.dat", ["n", "h", "nodes", "total", "fem", "poly", "flux", "polyasym"], rows)
