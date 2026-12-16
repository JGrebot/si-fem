"""Chapters 1 and 2: R(f), L(f) of the 50 Ohm FR-4 microstrip from the eddy-current solver (sifem.eddy, Chapter 5).

The line is the 50 Ohm microstrip of the SI dashboard (examples/si_dashboard.py, steps 1-2) and of Chapter 9:
substrate h = 0.5 mm, eps_r 4.4, tan d 0.02 at 1 GHz, copper strip t = 35 um, width w50 = 0.91783 mm (the dashboard's
secant iteration on the static Z0 of the thick strip). Same eddy-current problem as the dashboard: thick strip over a
35 um copper ground plane 25 mm wide (mesh2d.strip_over_ground, the check-4 grid at refine 0.5, h_skin =
delta(20 GHz)/2 before refinement), +1 A on the strip, -1 A on the ground, DC to 25 GHz.

Outputs in figures/data:
  ch02_rlgc.dat      f [Hz], R [Ohm/m], L [H/m], share of the loss in the strip (the table read by ch02_common)
  ch02_rlgc.txt      the numbers quoted in the text (static solve, R and L at selected frequencies)
Run on the desktop:  MEM=3000M sh tools/remote.sh python book/scripts/ch02_rlgc.py
"""
import numpy as np

from ch02_common import DATA, EPS, HS, SIGMA, T_CU, TAND, W, write_table
from sifem import eddy, mesh2d, rlgc_static

out = []


def say(s):
    print(s)
    out.append(s)


mesh = mesh2d.microstrip(W, HS, t=T_CU, refine=0.5)
st = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS}, ["strip1"], ["ground", "walls"], 1e9,
                             tan_d={"substrate": TAND})
say(f"static (thick strip w = {W * 1e3:.5f} mm): C = {st.C[0, 0] * 1e12:.3f} pF/m, C0 = {st.C0[0, 0] * 1e12:.3f} pF/m, "
    f"L_ext = {st.L[0, 0] * 1e9:.3f} nH/m, G(1 GHz) = {st.G[0, 0] * 1e3:.4f} mS/m, Z0 = {st.Z0:.3f} Ohm, "
    f"eps_eff = {st.eps_eff:.4f}")

box = 100 * HS
emesh = mesh2d.strip_over_ground(W, HS, T_CU, T_CU, (box, box), h_skin=eddy.skin_depth(20e9, SIGMA) / 2,
                                 w_gnd=box / 2, grade=0.3, refine=0.5)
solver = eddy.EddySolver(emesh, {"strip1": SIGMA, "ground_plane": SIGMA})
f = np.unique(np.concatenate([[0.0], np.geomspace(1e3, 1e9, 19), np.arange(1, 26) * 1e9]))
sw = eddy.rl_sweep(solver, f, ["strip1"], "ground_plane")
R, L = sw["R"][:, 0, 0], sw["L"][:, 0, 0]
cond = list(sw["conductors"])
strip_share = sw["loss"][:, cond.index("strip1"), 0] / sw["loss"][:, :, 0].sum(axis=1)
write_table("ch02_rlgc.dat", ["f", "R", "L", "strip"], np.column_stack([f, R, L, strip_share]), "%.10e")
say(f"eddy mesh {emesh.n_nodes} nodes")
r_dc_strip = 1 / (SIGMA * W * T_CU)
say(f"R_dc = {R[0]:.4f} Ohm/m (strip alone 1/(sigma w t) = {r_dc_strip:.4f}); L(DC) = {L[0] * 1e9:.2f} nH/m")
for fq in (1e6, 1e8, 1e9, 2e9, 5e9, 8e9, 1e10, 16e9, 2e10, 25e9):
    k = np.argmin(abs(f - fq))
    Rs = np.sqrt(np.pi * f[k] * 4e-7 * np.pi / SIGMA)
    say(f"{f[k] / 1e9:g} GHz: R = {R[k]:.3f} Ohm/m (one-face estimate R_s/w = {Rs / W:.3f}), "
        f"L = {L[k] * 1e9:.3f} nH/m, strip share {strip_share[k] * 100:.1f} %, "
        f"omega (L - L_ext) / R = {2 * np.pi * f[k] * (L[k] - st.L[0, 0]) / R[k]:.3f}")
hi = f >= 5e9
slope = np.polyfit(np.log(f[hi]), np.log(R[hi]), 1)[0]
say(f"log-log slope of R over 5-25 GHz: {slope:.3f}")
(DATA / "ch02_rlgc.txt").write_text("\n".join(out) + "\n")
