"""Chapter 3, microstrip sweep over u = w/h: figures/data/ch03_microstrip_fem.dat and ch03_microstrip_hj.dat.

Zero-thickness strip, eps_r = 4.4, tan_d = 0.02 at 1 GHz, grounded box 640 h (its truncation error is <= 8e-6 by
check 2, negligible here). Two graded meshes (refine = 1/2, 1/4) and Richardson extrapolation with order 2, as in
check 2 (observed orders 1.92-2.07 there). Columns of the FEM file: u, Z01 (air-filled Z0), eps_eff, Z0, their
relative deviations from Hammerstad-Jensen, C, C0 [pF/m], G [mS/m], L [nH/m], tand_eff = G/(omega C), the
filling-factor estimate of tand_eff, the size of the extrapolation step on Z0 (relative), nodes of the finer mesh.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_microstrip.py
"""
import numpy as np
from scipy.constants import c as cl, epsilon_0, mu_0

from ch03_common import BOX, EPS_R, FREQ, H_SUB, TAN_D, hammerstad_jensen, write_table
from sifem import mesh2d, rlgc_static

U = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]
rows = []
for u in U:
    lev = []
    for ref in (0.5, 0.25):
        mesh = mesh2d.microstrip(u * H_SUB, H_SUB, box=(BOX, BOX), refine=ref)
        r = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"], FREQ,
                                    tan_d={"substrate": TAN_D})
        c, c0, g = r.C[0, 0], r.C0[0, 0], r.G[0, 0]
        lev.append(np.array([c, c0, g]))
    c, c0, g = lev[1] + (lev[1] - lev[0]) / 3
    z01 = 1 / (cl * c0)
    ee = c / c0
    z0 = 1 / (cl * np.sqrt(c * c0))
    z0_coarse = 1 / (cl * np.sqrt(lev[1][0] * lev[1][1]))
    hz01, hee, hz0 = hammerstad_jensen(u, EPS_R)
    tde = g / (2 * np.pi * FREQ * c)
    tde_ff = EPS_R * (ee - 1) / (ee * (EPS_R - 1)) * TAN_D
    rows.append([u, z01, ee, z0, z01 / hz01 - 1, ee / hee - 1, z0 / hz0 - 1, c * 1e12, c0 * 1e12, g * 1e3,
                 mu_0 * epsilon_0 / c0 * 1e9, tde, tde_ff, abs(z0 - z0_coarse) / z0, mesh.n_nodes])
    print(f"u={u:5g} nodes={mesh.n_nodes:7d} Z01={z01:.4f} ({rows[-1][4]:+.1e}) eps_eff={ee:.5f} "
          f"({rows[-1][5]:+.1e}) Z0={z0:.4f} ({rows[-1][6]:+.1e}) C={c*1e12:.3f} pF/m G={g*1e3:.4f} mS/m "
          f"L={rows[-1][10]:.3f} nH/m tand_eff={tde:.5f} filling-factor={tde_ff:.5f} step={rows[-1][13]:.1e}")
write_table("ch03_microstrip_fem.dat", ["u", "Z01", "epseff", "Z0", "dZ01", "deps", "dZ0", "C", "C0", "G", "L",
                                        "tandeff", "tandff", "step", "nodes"], rows)
uu = np.logspace(-1, 1, 161)
z01, ee, z0 = hammerstad_jensen(uu, EPS_R)
write_table("ch03_microstrip_hj.dat", ["u", "Z01", "epseff", "Z0"], np.column_stack([uu, z01, ee, z0]))
