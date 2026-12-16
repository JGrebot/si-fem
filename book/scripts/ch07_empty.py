"""Chapter 7: empty WR42 section (geometry of check 6, L = 30 mm), error of S21 against exp(-j beta L)
versus frequency for three meshes, and versus mesh size. Coarser than check 6 (no 0.4 mm level) and
nine frequencies instead of five.

Writes figures/data/ch07_empty_f.dat (f, |S21 - exact| and |S11| per mesh, conj-error |2 sin beta L|)
and figures/data/ch07_empty_h.dat (mean edge, max errors, edges, LU fill, factor time).
Run: MEM=2000M sh tools/remote.sh python book/scripts/ch07_empty.py
"""
import numpy as np
from ch07_common import A_WG, B_WG, beta_te10, guide_ports, write_table

from sifem.fem3d import Problem
from sifem.mesh3d import box_guide

L = 30e-3
freqs = np.linspace(18e9, 26e9, 9)
ref = np.exp(-1j * beta_te10(freqs).real * L)
hs = [1.0e-3, 0.7e-3, 0.5e-3]
cols, rows = [], []
for h in hs:
    m = box_guide(A_WG, B_WG, L, h)
    pr = Problem(m, guide_ports(m, L))
    S, B, last = pr.sweep(freqs)
    e21 = np.maximum(np.abs(S[:, 1, 0] - ref), np.abs(S[:, 0, 1] - ref))
    e11 = np.maximum(np.abs(S[:, 0, 0]), np.abs(S[:, 1, 1]))
    cols += [e21, e11]
    st = last.stats
    rows.append((m.h_mean() * 1e3, e21.max(), e11.max(), m.n_edges, st["n_unknowns"], st["nnz_LU"],
                 st["t_factor"]))
    print(f"h={h*1e3:.2f} mm mean {m.h_mean()*1e3:.3f} mm edges {m.n_edges}: max|dS21| {e21.max():.3e}"
          f" max|S11| {e11.max():.3e}; dS21(f) = {np.round(e21, 5)}", flush=True)
conj_err = np.abs(np.conj(ref) - ref)
write_table("ch07_empty_f.dat", ["f", "e21a", "e11a", "e21b", "e11b", "e21c", "e11c", "conj"],
            [(f / 1e9, *[c[i] for c in cols], conj_err[i]) for i, f in enumerate(freqs)])
write_table("ch07_empty_h.dat", ["h", "e21", "e11", "edges", "unknowns", "nnzLU", "tfactor"], rows)
