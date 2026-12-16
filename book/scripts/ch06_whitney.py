"""Chapter 6, the three Whitney edge functions on one triangle: ch06_whitney.dat (quiver data).

N_ij = lambda_i grad lambda_j - lambda_j grad lambda_i on the triangle p0 = (0, 0), p1 = (2, 0), p2 = (0.7, 1.6),
sampled at barycentric points (i, j, k)/6 with i + j + k = 6 (all three > 0 or on the boundary).
Columns: x y, then (u, v) of N_01, N_12, N_20. Also prints the line integral of each function along each edge.
Run:  sh tools/remote.sh python book/scripts/ch06_whitney.py
"""
import numpy as np

from ch06_common import write_table

P = np.array([[0.0, 0.0], [2.0, 0.0], [0.7, 1.6]])
det = (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[2, 0] - P[0, 0]) * (P[1, 1] - P[0, 1])
g = np.empty((3, 2))
for i in range(3):
    j, k = (i + 1) % 3, (i + 2) % 3
    g[i] = [(P[j, 1] - P[k, 1]) / det, (P[k, 0] - P[j, 0]) / det]
EDGES = [(0, 1), (1, 2), (2, 0)]


def N(lam, e):
    i, j = EDGES[e]
    return lam[i] * g[j] - lam[j] * g[i]


rows = []
m = 6
for i in range(m + 1):
    for j in range(m + 1 - i):
        lam = np.array([i, j, m - i - j]) / m
        if np.count_nonzero(lam == 0) >= 2:
            continue                           # skip the vertices
        x = lam @ P
        rows.append([*x, *N(lam, 0), *N(lam, 1), *N(lam, 2)])
write_table("ch06_whitney.dat", ["x", "y", "u0", "v0", "u1", "v1", "u2", "v2"], rows)
# line integrals (5-point Gauss along each edge) and curl = 2 grad l_i x grad l_j
t, w = np.polynomial.legendre.leggauss(5)
t, w = 0.5 * (t + 1), 0.5 * w
for e in range(3):
    vals = []
    for f_ in range(3):
        a, b_ = EDGES[f_]
        s = 0.0
        for tt, ww in zip(t, w):
            lam = np.zeros(3)
            lam[a], lam[b_] = 1 - tt, tt
            s += ww * N(lam, e) @ (P[b_] - P[a])
        vals.append(s)
    i, j = EDGES[e]
    curl = 2 * (g[i, 0] * g[j, 1] - g[i, 1] * g[j, 0])
    print(f"N_{EDGES[e]}: integrals along edges 01, 12, 20 = " + ", ".join(f"{v:+.12f}" for v in vals)
          + f"; curl = {curl:.6f} = 1/area = {2/det:.6f}")
