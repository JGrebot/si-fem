"""Chapter 6, which part of the pencil causes the low-frequency breakdown? Printout only (ch06_lowfreq_scaling.txt).

Same test as the independent review (out/review/probe_c_modes.py, C5): PTFE coax, h = 0.05 mm. At each frequency
the TEM beta is computed (a) with the default solver and (b) after a diagonal rescaling of the phi unknowns by
1/sqrt(sigma) (a similarity transformation: same eigenvalues, the phi block of A - sigma B no longer scales with
sigma). If the zero phi block of A were the cause, (b) would cure it. Also prints the scale of the two parts of the
edge block of A - sigma B on the gradient subspace: |K| (curl-curl, zero on gradients) and k0^2 |T|.
Run:  sh tools/remote.sh python book/scripts/ch06_lowfreq_scaling.py
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ch06_common import R1, R2, ER_COAX, C0, DATA
from sifem.portmodes import PortMesh, annulus_mesh, solve_modes, _assemble

mesh = PortMesh(*annulus_mesh(R1, R2, 0.05e-3), eps_r=ER_COAX)
ne = len(mesh.free_e)
L = mesh.size
out = []
p = lambda s: (print(s, flush=True), out.append(s))
p(f"coax h = 0.05 mm, {ne} free edges, length scale L = {L*1e3:.3f} mm")
for fr in (1e4, 3e4, 1e5, 1e6, 1e7, 1e9):
    k = 2 * np.pi * fr / C0
    ms = solve_modes(mesh, fr, 1)
    e_def = abs(ms[0].beta / (k * np.sqrt(ER_COAX)) - 1) if ms else np.inf
    A_, Bm = _assemble(mesh, k * L)
    sigma = (1.001 * k * np.sqrt(ER_COAX) * L) ** 2
    s = np.r_[np.ones(ne), np.full(A_.shape[0] - ne, 1 / np.sqrt(sigma))]
    D = sps.diags(s)
    As, Bs = (D @ A_ @ D).tocsc(), (D @ Bm @ D).tocsc()
    try:
        lu = spla.splu((As - sigma * Bs).tocsc())
        op = spla.LinearOperator(As.shape, matvec=lambda v: lu.solve(Bs @ v), dtype=complex)
        mu, V = spla.eigs(op, k=4, which="LM", tol=1e-13,
                          v0=np.random.default_rng(0).standard_normal(As.shape[0]) + 0j)
        lam = sigma + 1 / mu
        good = [l for l, v in zip(lam, V.T) if np.linalg.norm(v[:ne]) > 1e-8 * np.linalg.norm(v)]
        bl = np.sqrt(min(good, key=lambda l: abs(l - sigma)).real) / L
        e_sc = abs(bl / (k * np.sqrt(ER_COAX)) - 1)
    except Exception as exc:
        e_sc = np.inf
    # size of the edge block parts: curl-curl K (O(1) in scaled units) against sigma T on the same edges
    Att = A_[:ne, :ne]
    Btt = -Bm[:ne, :ne]
    kk = abs(Att + (k * L) ** 2 * ER_COAX * Btt).max()          # K alone (Att = K - k0s^2 eps T)
    tt = abs(sigma * Btt).max()
    p(f"f = {fr:.0e} Hz: default error {e_def:.1e}, phi-rescaled error {e_sc:.1e}; max|K| = {kk:.2e}, "
      f"max|sigma T| = {tt:.2e}, ratio {tt/kk:.1e}")
(DATA / "ch06_lowfreq_scaling.txt").write_text("\n".join(out) + "\n")
