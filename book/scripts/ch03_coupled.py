"""Chapter 3, symmetric coupled microstrip pair against the gap: figures/data/ch03_coupled.dat.

w = h = 0.5 mm, eps_r = 4.4, zero thickness, grounded box 640 h, gap s/h from 0.2 to 5. Two graded meshes
(refine 1/2, 1/4) and Richardson extrapolation (order 2) of the even/odd capacitances. Columns: s/h, Z_even,
Z_odd, Z_diff = 2 Z_odd, Z_comm = Z_even/2, eps_eff even, odd, C11, C12 [pF/m], L11, L12 [nH/m], coupling
coefficients k_C = -C12/C11 and k_L = L12/L11, and the single-line Z0 at w/h = 1 for reference (last column).
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_coupled.py
"""
import numpy as np
from scipy.constants import c as cl, epsilon_0, mu_0

from ch03_common import BOX, EPS_R, FREQ, H_SUB, TAN_D, write_table
from sifem import mesh2d, rlgc_static

S = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
# single line at w/h = 1 (same extrapolation) for the large-gap limit
lev = []
for ref in (0.5, 0.25):
    m = mesh2d.microstrip(H_SUB, H_SUB, box=(BOX, BOX), refine=ref)
    r = rlgc_static.rlgc_static(m, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"], FREQ)
    lev.append(np.array([r.C[0, 0], r.C0[0, 0]]))
c1, c01 = lev[1] + (lev[1] - lev[0]) / 3
z_single = 1 / (cl * np.sqrt(c1 * c01))
print(f"single line w/h = 1: Z0 = {z_single:.4f} Ohm")

rows = []
for s in S:
    lev = []
    for ref in (0.5, 0.25):
        mesh = mesh2d.coupled_microstrip(H_SUB, s * H_SUB, H_SUB, box=(BOX, BOX), refine=ref)
        r = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS_R}, ["strip1", "strip2"],
                                    ["ground", "walls"], FREQ, tan_d={"substrate": TAN_D})
        C, C0 = r.C, r.C0
        # symmetrise (the mesh is not mirror-symmetric; differences are at discretisation level)
        cs, cm = (C[0, 0] + C[1, 1]) / 2, C[0, 1]
        c0s, c0m = (C0[0, 0] + C0[1, 1]) / 2, C0[0, 1]
        lev.append(np.array([cs, cm, c0s, c0m]))
    cs, cm, c0s, c0m = lev[1] + (lev[1] - lev[0]) / 3
    ce, co, c0e, c0o = cs + cm, cs - cm, c0s + c0m, c0s - c0m
    ze, zo = 1 / (cl * np.sqrt(ce * c0e)), 1 / (cl * np.sqrt(co * c0o))
    Lm = mu_0 * epsilon_0 * np.linalg.inv(np.array([[c0s, c0m], [c0m, c0s]]))
    rows.append([s, ze, zo, 2 * zo, ze / 2, ce / c0e, co / c0o, cs * 1e12, cm * 1e12, Lm[0, 0] * 1e9,
                 Lm[0, 1] * 1e9, -cm / cs, Lm[0, 1] / Lm[0, 0], z_single])
    print(f"s/h={s:4g} nodes={mesh.n_nodes:7d} Ze={ze:.3f} Zo={zo:.3f} Zdiff={2*zo:.3f} ee_e={ce/c0e:.4f} "
          f"ee_o={co/c0o:.4f} C11={cs*1e12:.3f} C12={cm*1e12:.3f} pF/m L11={Lm[0,0]*1e9:.2f} L12={Lm[0,1]*1e9:.2f} "
          f"nH/m kC={-cm/cs:.4f} kL={Lm[0,1]/Lm[0,0]:.4f}")
write_table("ch03_coupled.dat", ["s", "Ze", "Zo", "Zdiff", "Zcomm", "eee", "eeo", "C11", "C12", "L11", "L12",
                                 "kC", "kL", "Zsingle"], rows)
