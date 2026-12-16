"""Chapter 6, convergence of the port-mode quantities (the computations of check 5, re-run for the plots).

ch06_conv_wr42.dat  WR42 at 20 GHz, structured meshes n = 20, 40, 80, 160 (h = a/n): relative errors of k_c
                    (TE10, TE20, TE01), Z_pv, Z_pi (weighted broad-wall current), Z_pi (line current along the
                    bottom wall), Z_vi, and the L2 error of E_t against E0 sin(pi x/a) (7-point rule)
ch06_conv_coax.dat  PTFE coax at 10 GHz, gmsh annulus h = 0.1, 0.05, 0.025 mm: error of Z_pv (= Z_pi weighted),
                    and of Z_pi from single circular loops at 9 radii (columns l1..l9) and their max
Run:  sh tools/remote.sh python book/scripts/ch06_conv.py
"""
import warnings

import numpy as np

from ch06_common import (A_WG as a, B_WG as b, F_WG as f, R1, R2, ER_COAX, ETA0, C0, kc_rect, wr42_mesh,
                         write_table)
from sifem.portmodes import PortMesh, annulus_mesh, solve_modes

k0 = 2 * np.pi * f / C0
kc10, kc20, kc01 = kc_rect(1, 0), kc_rect(2, 0), kc_rect(0, 1)
beta10 = np.sqrt(k0**2 - kc10**2)
Zte = ETA0 * k0 / beta10
Zpv_ex, Zpi_ex, Zvi_ex = 2 * b / a * Zte, np.pi**2 / 8 * b / a * Zte, np.pi / 2 * b / a * Zte
E0 = np.sqrt(4 * Zte / (a * b))
vline = ((a / 2, 0.0), (a / 2, b))
bottom = lambda p: np.abs(p[:, 1]) < 1e-9 * b
s15 = np.sqrt(15.0)
pa, pb = (6 - s15) / 21, (6 + s15) / 21
D7 = np.array([[1 / 3, 1 / 3, 1 / 3, 9 / 40],
               *[[*np.roll([1 - 2 * pa, pa, pa], k), (155 - s15) / 1200] for k in range(3)],
               *[[*np.roll([1 - 2 * pb, pb, pb], k), (155 + s15) / 1200] for k in range(3)]])
rows = []
for n in (20, 40, 80, 160):
    mesh = PortMesh(*wr42_mesh(n))
    m = solve_modes(mesh, f, 1, vline=vline)[0]
    Z = m.impedances(iweight=mesh.conductor_weight(bottom))
    Zl = m.impedances(ipath=[(a, 0.0), (0.0, 0.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = solve_modes(mesh, f, 2, beta2=k0**2 - 0.5 * (kc20**2 + kc01**2))
    kcs = [np.sqrt(k0**2 - (md.beta**2).real) for md in ev]
    M = len(mesh.tris)
    t = np.repeat(np.arange(M), 7)
    lam = np.tile(D7[:, :3], (M, 1))
    w = np.repeat(mesh.area, 7) * np.tile(D7[:, 3], M)
    xy = np.einsum("kn,knd->kd", lam, mesh.nodes[mesh.tris[t]])
    Eh = m.E_t(t, lam)
    Eex = np.c_[np.zeros(len(xy)), E0 * np.sin(np.pi * xy[:, 0] / a)]
    L2 = np.sqrt(np.sum(w * np.sum(abs(Eh - Eex)**2, axis=1)) / np.sum(w * np.sum(Eex**2, axis=1)))
    kc_h = np.sqrt(k0**2 - m.beta.real**2)
    r = [n, a / n * 1e3, len(mesh.edges), kc_h / kc10 - 1, kcs[0] / kc20 - 1, kcs[1] / kc01 - 1,
         m.beta.real / beta10 - 1, Z["Z_pv"].real / Zpv_ex - 1, Z["Z_pi"].real / Zpi_ex - 1,
         Zl["Z_pi"].real / Zpi_ex - 1, Z["Z_vi"].real / Zvi_ex - 1, L2]
    rows.append(r)
    print("WR42 n=%d h=%.4f mm edges=%d  kc10 %.3e kc20 %.3e kc01 %.3e beta %.3e Zpv %.3e Zpi %.3e Zpi(line) %.3e "
          "Zvi %.3e L2 %.3e" % tuple(r), flush=True)
write_table("ch06_conv_wr42.dat", ["n", "h", "edges", "kc10", "kc20", "kc01", "beta", "Zpv", "Zpi", "Zpiline",
                                   "Zvi", "L2"], rows)

fc = 10e9
Z0 = ETA0 / (2 * np.pi * np.sqrt(ER_COAX)) * np.log(R2 / R1)
inner = lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.5 * (R1 + R2)
radii = R1 + (R2 - R1) * np.arange(1, 10) / 10
th = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
rows = []
for h in (0.1e-3, 0.05e-3, 0.025e-3):
    mesh = PortMesh(*annulus_mesh(R1, R2, h), eps_r=ER_COAX)
    m = solve_modes(mesh, fc, 1, vline=((R1, 0.0), (R2, 0.0)))[0]
    Z = m.impedances(iweight=mesh.conductor_weight(inner))
    loops = [m.impedances(ipath=r * np.c_[np.cos(th), np.sin(th)], closed=True)["Z_pi"].real / Z0 - 1
             for r in radii]
    r = [h * 1e3, len(mesh.edges), Z["Z_pv"].real / Z0 - 1, Z["Z_pi"].real / Z0 - 1, *loops,
         np.max(np.abs(loops))]
    rows.append(r)
    print(f"coax h={h*1e3:.4f} mm edges={len(mesh.edges)}: Zpv {r[2]:.3e} Zpi(w) {r[3]:.3e} loops "
          + " ".join(f"{x:+.2e}" for x in loops), flush=True)
write_table("ch06_conv_coax.dat", ["h", "edges", "Zpv", "Zpiw", *[f"l{i}" for i in range(1, 10)], "lmax"], rows)
