"""Chapter 3, effect of the edge singularity: figures/data/ch03_grading.dat.

Air-filled microstrip, w/h = 1, zero thickness, grounded box 640 h. Relative error of the capacitance C0 against
the number of nodes, for (i) the default graded mesh (h_edge = w 1e-4) and (ii) a mesh without edge refinement
(h_edge = h_strip = w/20, still growing away from the strip), both refined by refine = 1, 1/2, 1/4, 1/8.
Reference: Richardson extrapolation (order 2) of the two finest graded meshes. Columns: refine, nodes and error
of the graded series, nodes and error of the ungraded series.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_grading.py
"""
import numpy as np

from ch03_common import BOX, H_SUB, write_table
from sifem import mesh2d, rlgc_static

W = H_SUB
REF = [1.0, 0.5, 0.25, 0.125]


def c0(mesh):
    return rlgc_static.capacitance(mesh, {"air": 1.0, "substrate": 1.0}, ["strip1"], ["ground", "walls"])["C"][0, 0]


graded, plain = [], []
for ref in REF:
    m = mesh2d.microstrip(W, H_SUB, box=(BOX, BOX), refine=ref)
    graded.append((m.n_nodes, c0(m)))
    m = mesh2d.microstrip(W, H_SUB, box=(BOX, BOX), refine=ref, h_edge=W / 20)
    plain.append((m.n_nodes, c0(m)))
    print(f"refine={ref}: graded nodes={graded[-1][0]} C0={graded[-1][1]:.10e}; "
          f"ungraded nodes={plain[-1][0]} C0={plain[-1][1]:.10e}")
c_ref = graded[-1][1] + (graded[-1][1] - graded[-2][1]) / 3
print(f"reference C0 = {c_ref:.10e} F/m (step {abs(graded[-1][1] - graded[-2][1]) / 3 / c_ref:.1e})")
rows = [[ref, g[0], g[1] / c_ref - 1, p[0], p[1] / c_ref - 1] for ref, g, p in zip(REF, graded, plain)]
for r in rows:
    print("refine={:g} graded N={:.0f} err={:+.3e}  ungraded N={:.0f} err={:+.3e}".format(*r))
gn, ge = np.log([r[1] for r in rows]), np.log([abs(r[2]) for r in rows])
pn, pe = np.log([r[3] for r in rows]), np.log([abs(r[4]) for r in rows])
print(f"slopes vs N: graded {np.polyfit(gn[:-1], ge[:-1], 1)[0]:.2f} (first three levels), "
      f"ungraded {np.polyfit(pn, pe, 1)[0]:.2f}")
write_table("ch03_grading.dat", ["refine", "Ng", "errg", "Nu", "erru"], rows)
