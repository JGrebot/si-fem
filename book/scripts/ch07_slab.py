"""Chapter 7: eps_r = 4 slab (3 mm) filling WR42 (geometry of check 8), FEM against the exact formula,
and the sign-flip experiment of the independent review (port term written for e^{-j w t}).

FEM at h = 0.6 mm (14k edges; check 8 goes to 0.42 mm), nine frequencies. Writes
figures/data/ch07_slab_exact.dat, ch07_slab_fem.dat and ch07_conj.txt.
Run: MEM=2000M sh tools/remote.sh python book/scripts/ch07_slab.py
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from ch07_common import A_WG, B_WG, DATA, guide_ports, slab_exact, write_table

from sifem.fem3d import Problem
from sifem.mesh3d import box_guide
from sifem.sparams import reciprocity_error, unitarity_error

z1, d, EPS = 3e-3, 3e-3, 4.0
L = 2 * z1 + d
fd = np.linspace(18e9, 26e9, 161)
ex = np.array([slab_exact(f, EPS) for f in fd])
write_table("ch07_slab_exact.dat", ["f", "s11db", "s21db", "s11ph", "s21ph"],
            [(f / 1e9, 20 * np.log10(abs(s[0])), 20 * np.log10(abs(s[1])), np.degrees(np.angle(s[0])),
              np.degrees(np.angle(s[1]))) for f, s in zip(fd, ex)])

freqs = np.linspace(18e9, 26e9, 9)
m = box_guide(A_WG, B_WG, L, 0.6e-3, blocks=[("slab", (0, 0, z1), (A_WG, B_WG, d))])
pr = Problem(m, guide_ports(m, L, xl=A_WG / 4), eps_r={"slab": EPS})
S, _, _ = pr.sweep(freqs)
exf = np.array([slab_exact(f, EPS) for f in freqs])
rows = []
for f, s, e in zip(freqs, S, exf):
    rows.append((f / 1e9, 20 * np.log10(abs(s[0, 0])), 20 * np.log10(abs(s[1, 0])),
                 np.degrees(np.angle(s[0, 0])), np.degrees(np.angle(s[1, 0])),
                 abs(s[0, 0] - e[0]), abs(s[1, 0] - e[1])))
write_table("ch07_slab_fem.dat", ["f", "s11db", "s21db", "s11ph", "s21ph", "e11", "e21"], rows)
print(f"slab h=0.6 mm, {m.n_edges} edges: max|dS11| {max(r[5] for r in rows):.3e} "
      f"max|dS21| {max(r[6] for r in rows):.3e}", flush=True)

# sign-flip experiment at 20 GHz: same matrices, port blocks and right-hand side with -j w mu0
f0 = 20e9
modes = pr.port_modes(f0)
A, rhs = pr.system(f0, modes)
nf = len(pr.free)
A = A.tocsc()
A0 = A[:nf, :nf]
Bc = A[:nf, nf:]
Dg = A[nf:, nf:]
Af = sps.bmat([[A0, -Bc], [-Bc.T, -Dg]], format="csc")


def S_of(M, r):
    sol = spla.splu(M).solve(r)
    return sol[nf:, :] - np.eye(r.shape[1])


S0 = S_of(A, rhs)
S1 = S_of(Af, -rhs)
e0 = slab_exact(f0, EPS)
u = np.concatenate([mm.u_vector() for ms in modes for mm in ms])
lines = [
    f"sign-flip experiment, slab eps 4, 20 GHz, h = 0.6 mm ({m.n_edges} edges)",
    f"max |Im u| / max |u| (port vectors real for lossless modes) = {np.abs(u.imag).max() / np.abs(u).max():.2e}",
    f"correct sign: |S11 - exact| = {abs(S0[0, 0] - e0[0]):.3e}  |S21 - exact| = {abs(S0[1, 0] - e0[1]):.3e}",
    f"correct sign: unitarity {unitarity_error(S0):.2e}  reciprocity {reciprocity_error(S0):.2e}",
    f"flipped sign: unitarity {unitarity_error(S1):.2e}  reciprocity {reciprocity_error(S1):.2e}",
    f"flipped sign: max |S_flip - conj(S)| = {np.abs(S1 - np.conj(S0)).max():.2e}",
    f"flipped sign: |S11 - exact| = {abs(S1[0, 0] - e0[0]):.3e}  |S21 - exact| = {abs(S1[1, 0] - e0[1]):.3e}",
    f"exact S11 = {e0[0]:.5f}  S21 = {e0[1]:.5f}",
    f"FEM   S11 = {S0[0, 0]:.5f}  S21 = {S0[1, 0]:.5f}",
    f"flip  S11 = {S1[0, 0]:.5f}  S21 = {S1[1, 0]:.5f}",
]
(DATA / "ch07_conj.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
