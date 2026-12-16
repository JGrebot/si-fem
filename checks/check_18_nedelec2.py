r"""Check 18 (PLAN.md): second-order Nedelec elements in 3D (sifem.nedelec2, Problem2).

Element level (one random tetrahedron, independent quadrature and finite differences):
  18.1  the 20 functions reproduce every field of R_2 = P1^3 + {x times (B x)} by L2 projection
        (max rel. L2 error < 1e-12) and do not reproduce the full quadratic (x^2, 0, 0) (> 1e-3):
        first kind, incomplete order (nedelec2 section 1)
  18.2  element matrices: T (exact monomial formula) vs a degree-15 collapsed Gauss quadrature of
        phi_a . phi_b, and K vs the same quadrature of curls computed by 4th-order central finite
        differences of the pointwise basis (independent of the curl formula): max rel. diff. < 1e-8
  18.3  exact sequence: element rank K = 11 (= 20 - 9, the gradients of P2), and on a mesh the
        assembled K annihilates the discrete gradients: max|K D| / (max|K| max|D|) < 1e-12
  18.4  tangential continuity across interior faces (random global DOFs, 3 random points on each
        of 300 faces, field evaluated from both tetrahedra): max |n x (E+ - E-)| / max|E| < 1e-12;
        the normal component does jump (> 1e-3, the test is not vacuous)
  18.5  trace = 2D port basis: on every port triangle the tangential trace of the 3D field built
        from random port DOFs (placed with _PortGeometry2.gedges) equals the PortMesh2 field with
        the same DOFs; and the 8 x 8 wall face mass (2D reference tensor) equals the quadrature of
        the 3D basis traces: max rel. diff. < 1e-12
Waveport problems (WR42, a = 10.668 mm, b = 4.318 mm, 18-26 GHz, 5 frequencies):
  18.6  empty guide L = 30 mm (as check 6): max_f |S21 - exp(-j beta L)| at the finest level < 1e-3
        and observed order (least squares over the 4 finest levels) >= 3 (theory: 4)
  18.7  same: max_f |S11|, |S22| at the finest level < 1e-4 and decreasing over the 4 finest levels
  18.8  eps 4 slab (3 mm, feeds 3 mm, as check 8): max_f |S11 - exact|, |S21 - exact| at the finest
        level < 1e-3, decreasing over the 4 finest levels
  18.9  lossless solves (all levels of 18.6 and 18.8): max |S^H S - I| < 1e-12, max |S - S^T| < 1e-12
  18.10 copper walls (sigma 5.8e7, L = 40 mm, as check 16): alpha from one solve,
        -ln(|S21|^2 / (1 - |S11|^2)) / (2L), vs Pozar's alpha_c: max_f rel. error at the finest level
        < 0.5 % and decreasing (order 1 reached 1.34 % at h = 0.5 mm)
  18.11 copper walls: discrete energy identity 1 - sum|S_m1|^2 = Solution.wall_loss (second-order
        face mass) < 1e-6 rel.; reciprocity max|S - S^T| < 1e-12; passivity sigma_max - 1 <= 1e-12
  18.12 cost at equal accuracy: order 1 on the same guide at h = 1.0, 0.7, 0.5 mm; the coarsest
        order-2 level with max_f |dS21| below the order-1 value at h = 0.5 mm needs fewer than 1/5
        of its LU entries (SuperLU L + U) (factorisation times are printed)

  18.13 (added after the first run, as a diagnosis of the 18.6/18.7 failures; its numbers were seen in
        a probe before it was added, so it is not a blind test) nested structured meshes: the box is
        cut into 2n x n x nz hexahedra, each split into 6 tetrahedra (Kuhn), n = 2, 4, 8, guide
        L = 10 mm, 18/22/26 GHz; halving h exactly keeps the mesh pattern, so the error constant
        is fixed and the order is measurable: observed order of max_f |dS21| on the finest pair
        >= 3.5, and max_f |S11| decreasing.

First run (16 Dec): 18.6 FAILED (order 2.26 over the four finest unstructured levels: errors
4.4e-4, 5.9e-4, 2.3e-4, 1.2e-4, the 1.25 mm mesh worse than the 1.6 mm one) and 18.7 FAILED
(|S11| 7.2e-6 then 1.8e-5 at the finest level). Diagnosis: Gmsh meshes at different h are not
nested; on unstructured tetrahedra the discrete dispersion constant differs from mesh to mesh, and
at errors of 1e-4 this mesh-to-mesh scatter is as large as the h^4 decrease between levels 25 %
apart. On nested Kuhn meshes (18.13) the same code gives |dS21| orders 3.3-3.5 then 4.2-4.3 and
|S11| decreasing by 20-40x per halving: the element converges at the theoretical rate. The targets
of 18.6 and 18.7 are unchanged and stay failed.

Targets were fixed before the first run of this script. Development probes (empty guide at 20 GHz
only, h = 2.5 ... 0.8 mm: |dS21| 3.1e-4, 3.2e-4, 1.9e-4, 7.7e-5, 4.0e-5; LU 3.4e5 ... 6.0e7)
informed the accuracy targets of 18.6-18.8 and 18.12; 18.10 was set from the theory
(alpha is a boundary quantity of the field; order 1 gave 1.3 % at h = 0.5 mm with order 2.2).

Run: MEM=3000M sh tools/remote.sh python checks/check_18_nedelec2.py
"""
import json
import resource
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C0, epsilon_0 as EPS0, mu_0 as MU0

from sifem import nedelec2 as N2
from sifem.fem3d import ImpedanceWall, Port, Problem, surface_impedance, wall_faces
from sifem.mesh3d import TET_FACES, Mesh3D, box_guide
from sifem.sparams import absorbed_power, reciprocity_error, sigma_max, unitarity_error

RESULTS, FAILED = {}, []
ETA0 = np.sqrt(MU0 / EPS0)


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 18.{key}  {quantity}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"18.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def ls_order(h, err):
    return float(np.polyfit(np.log(h), np.log(np.abs(err)), 1)[0])


def orders(h, err):
    return [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


dec = lambda e: all(e[i + 1] < e[i] for i in range(len(e) - 1))


# ---------------------------------------------------------------------------------------------
# element level
def tet_rule(n):
    """Collapsed (Duffy) Gauss-Legendre rule on the reference tet: barycentrics (K, 4), weights
    summing to 1 (multiply by the volume). Exact for polynomials of degree 2n - 3 at least."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1), 0.5 * w
    U, V, W = np.meshgrid(x, x, x, indexing="ij")
    WU, WV, WW = np.meshgrid(w, w, w, indexing="ij")
    l1 = U
    l2 = V * (1 - U)
    l3 = W * (1 - U) * (1 - V)
    wt = WU * WV * WW * (1 - U) ** 2 * (1 - V) * 6
    lam = np.c_[1 - (l1 + l2 + l3).ravel(), l1.ravel(), l2.ravel(), l3.ravel()]
    return lam, wt.ravel()


rng = np.random.default_rng(7)
Pt = np.array([[0, 0, 0], [1.0, 0.1, 0.2], [0.2, 0.9, -0.1], [0.3, 0.2, 1.1]]) + 0.1 * rng.standard_normal((4, 3))
Pt = Pt * 1e-3
vol, g = N2.tet_gradients(Pt[None])
lam, wq = tet_rule(9)
wq = wq * vol[0]
X = lam @ Pt
B = np.einsum("kac,cd->kad", N2.EVAL3.coeffs(lam), g[0])        # (K, 20, 3)
Tq = np.einsum("k,kad,kbd->ab", wq, B, B)
c0 = X.mean(axis=0)


def project(fun):
    F = fun(X)
    y = np.linalg.solve(Tq, np.einsum("k,kad,kd->a", wq, B, F))
    r = np.einsum("a,kad->kd", y, B) - F
    return np.sqrt(np.sum(wq * np.sum(r**2, 1)) / np.sum(wq * np.sum(F**2, 1)))


errs = []
for _ in range(5):
    A0, A1, Bm = rng.standard_normal(3), rng.standard_normal((3, 3)), rng.standard_normal((3, 3))
    errs.append(project(lambda x: A0 + (x - c0) @ A1.T / 1e-3 + np.cross(x - c0, (x - c0) @ Bm.T) / 1e-6))
e_in = max(errs)
e_out = project(lambda x: np.c_[((x - c0)[:, 0] / 1e-3) ** 2, 0 * x[:, :2]])
check(1, "R_2 reproduction (max rel L2) / full quadratic (x^2,0,0)", f"{e_in:.2e} / {e_out:.2e}", "0 / >0",
      e_in, "<1e-12 and >1e-3", e_in < 1e-12 and e_out > 1e-3)

K, T, _ = N2.element_matrices2(Pt[None])
K, T = K[0], T[0]
Dinv = np.linalg.inv(Pt[1:] - Pt[0])


def basis_at(x):
    xi = (x - Pt[0]) @ Dinv
    lm = np.c_[1 - xi.sum(1), xi]
    return np.einsum("kac,cd->kad", N2.EVAL3.coeffs(lm), g[0])


hfd = 1e-3 * 1e-3 * 0.05
curl = np.zeros((len(X), 20, 3))
deriv = np.zeros((len(X), 20, 3, 3))                          # d phi_a,i / d x_j
for j in range(3):
    e = np.zeros(3)
    e[j] = hfd
    deriv[:, :, :, j] = (-basis_at(X + 2 * e) + 8 * basis_at(X + e) - 8 * basis_at(X - e)
                         + basis_at(X - 2 * e)) / (12 * hfd)
curl[..., 0] = deriv[..., 2, 1] - deriv[..., 1, 2]
curl[..., 1] = deriv[..., 0, 2] - deriv[..., 2, 0]
curl[..., 2] = deriv[..., 1, 0] - deriv[..., 0, 1]
Kq = np.einsum("k,kad,kbd->ab", wq, curl, curl)
eT = np.abs(T - Tq).max() / np.abs(T).max()
eK = np.abs(K - Kq).max() / np.abs(K).max()
# the analytic pointwise curl agrees with the FD curl too
cb = N2.eval_curl(np.repeat(Pt[None], len(X), 0), lam, np.ones((len(X), 20)))
eC = np.abs(cb - curl.sum(1)).max() / np.abs(cb).max()
check(2, "element T, K vs quadrature (K from FD curls); pointwise curl", f"T {eT:.1e}, K {eK:.1e}, curl {eC:.1e}",
      0, max(eT, eK, eC), "<1e-8", max(eT, eK, eC) < 1e-8)

rk = np.linalg.matrix_rank(K, tol=1e-10 * np.abs(K).max())
a, b = 10.668e-3, 4.318e-3
msmall = box_guide(a, b, 6e-3, 2e-3)
dofs = N2.Dofs2(msmall)
KT = N2.assemble_regions2(msmall, dofs)
Kg = KT["air"][0]
Dg = dofs.gradient()
kd = abs(Kg @ Dg).max() / (abs(Kg).max() * abs(Dg).max())
check(3, "element rank K (=11); global max|K D| rel.", f"rank {rk}, {kd:.1e}", "11, 0", kd,
      "rank 11 and <1e-12", rk == 11 and kd < 1e-12)

# 18.4 tangential continuity across interior faces
xg = rng.standard_normal(dofs.n_dofs)
tf = dofs.tet_faces                                           # (M, 4)
owner = {}
pairs = []
for t in range(len(tf)):
    for k in range(4):
        f = tf[t, k]
        if f in owner:
            pairs.append((f, owner[f], (t, k)))
        else:
            owner[f] = (t, k)
sel = rng.choice(len(pairs), size=min(300, len(pairs)), replace=False)
jt, jn, emax = 0.0, 0.0, 0.0
for s in sel:
    f, (t1, k1), (t2, k2) = pairs[s]
    fv = dofs.faces[f]                                        # sorted global nodes
    r = rng.dirichlet(np.ones(3), size=3)                     # barycentric on the face
    Pf = msmall.nodes[fv]
    nrm = np.cross(Pf[1] - Pf[0], Pf[2] - Pf[0])
    nrm /= np.linalg.norm(nrm)
    Es = []
    for t, k in ((t1, k1), (t2, k2)):
        lt = np.zeros((3, 4))
        loc = [list(msmall.tets[t]).index(v) for v in fv]
        lt[:, loc] = r
        Es.append(N2.eval_field(msmall.nodes[msmall.tets[t]][None].repeat(3, 0), lt,
                                xg[dofs.tet_dofs[t]][None].repeat(3, 0)))
    dE = Es[0] - Es[1]
    jt = max(jt, np.abs(np.cross(nrm, dE)).max())
    jn = max(jn, np.abs(dE @ nrm).max())
    emax = max(emax, np.abs(Es[0]).max())
check(4, "tangential jump / normal jump across interior faces (rel.)", f"{jt/emax:.1e} / {jn/emax:.1e}",
      "0 / >0", jt / emax, "<1e-12 and >1e-3", jt / emax < 1e-12 and jn / emax > 1e-3)

# 18.5 trace = 2D port basis; face mass vs quadrature of the 3D traces
p1 = Port(msmall.select_plane((0, 0, 0), (0, 0, 1)), vline=((a / 2, 0, 0), (a / 2, b, 0)), label="1")
p2 = Port(msmall.select_plane((0, 0, 6e-3), (0, 0, 1)), vline=((a / 2, 0, 6e-3), (a / 2, b, 6e-3)), label="2")
pr = N2.Problem2(msmall, [p1, p2])
geo = pr.geo[0]
pm = geo.port_mesh(msmall, {}, {}, 20e9)
y = rng.standard_normal(pm.n_dofs)
x3 = np.zeros(dofs.n_dofs)
x3[geo.gedges] = y
from sifem.portmodes2 import D7  # noqa: E402
etr, emag, emass = 0.0, 0.0, 0.0
Mw, _ = N2.face_mass_matrices2(msmall.nodes[np.sort(geo.gnodes[geo.tris], axis=1)])
for t in range(len(geo.tris)):
    l2 = D7[:, :3]                                            # sorted 2D barycentrics
    sv = pm.stris[t]                                          # sorted port-local nodes
    gv = geo.gnodes[sv]                                       # global nodes (sorted too)
    tet = geo.tet[t]
    loc = [list(msmall.tets[tet]).index(v) for v in gv]
    lt = np.zeros((7, 4))
    lt[:, loc] = l2
    Ptet = msmall.nodes[msmall.tets[tet]][None].repeat(7, 0)
    E3 = N2.eval_field(Ptet, lt, x3[dofs.tet_dofs[tet]][None].repeat(7, 0))
    E3t = np.c_[E3 @ geo.ex, E3 @ geo.ey]
    E2 = np.einsum("a,kad->kd", y[pm.tri_dofs[t]], pm.basis2(np.full(7, t), l2))
    etr = max(etr, np.abs(E3t - E2).max())
    emag = max(emag, np.abs(E2).max())
    # face mass from the 3D basis traces (local 3D DOFs living on this face)
    tdofs = dofs.tet_dofs[tet]
    fd = dofs.tri_dofs(gv[None])[0]
    pos = [list(tdofs).index(d_) for d_ in fd]
    Bt = np.einsum("kac,kcd->kad", N2.EVAL3.coeffs(lt), N2.tet_gradients(Ptet)[1])[:, pos]   # (7, 8, 3)
    Btt = np.stack([Bt @ geo.ex, Bt @ geo.ey], axis=2)
    Mq = np.einsum("k,kad,kbd->ab", D7[:, 3] * pm.area[t], Btt, Btt)
    emass = max(emass, np.abs(Mq - Mw[t]).max() / np.abs(Mw[t]).max())
check(5, "trace of 3D field = 2D port field; face mass vs 3D-trace quadrature", f"{etr/emag:.1e}; {emass:.1e}",
      0, max(etr / emag, emass), "<1e-12", max(etr / emag, emass) < 1e-12)

# ---------------------------------------------------------------------------------------------
freqs = np.linspace(18e9, 26e9, 5)
k0 = 2 * np.pi * freqs / C0
kc = np.pi / a
beta = np.sqrt(k0**2 - kc**2)


def ports(m, Lz):
    q1 = Port(m.select_plane((0, 0, 0), (0, 0, 1)), vline=((a / 2, 0, 0), (a / 2, b, 0)), label="1")
    q2 = Port(m.select_plane((0, 0, Lz), (0, 0, 1)), vline=((a / 2, 0, Lz), (a / 2, b, Lz)), label="2")
    return [q1, q2]


unit_max, recip_max = 0.0, 0.0
rows = []
# ---- 18.6-18.7 empty guide ------------------------------------------------------------------------
L = 30e-3
ref21 = np.exp(-1j * beta * L)
hs2 = [2.0e-3, 1.6e-3, 1.25e-3, 1.0e-3, 0.8e-3]
e21, e11, hm2, curves = [], [], [], []
for h in hs2:
    m = box_guide(a, b, L, h)
    pr = N2.Problem2(m, ports(m, L))
    S, Bt_, last = pr.sweep(freqs)
    e21.append(max(np.abs(S[:, 1, 0] - ref21).max(), np.abs(S[:, 0, 1] - ref21).max()))
    e11.append(max(np.abs(S[:, 0, 0]).max(), np.abs(S[:, 1, 1]).max()))
    unit_max = max(unit_max, unitarity_error(S).max())
    recip_max = max(recip_max, reciprocity_error(S).max())
    hm2.append(m.h_mean())
    st = last.stats
    curves.append(np.abs(S[:, 1, 0] - ref21))
    rows.append(dict(order=2, h=h, h_mean=hm2[-1], n_edges=m.n_edges, n_unknowns=st["n_unknowns"],
                     nnz_LU=st["nnz_LU"], t_factor=st["t_factor"], err_S21=e21[-1], err_S11=e11[-1],
                     peak_rss_MB=rss()))
    print(f"  order 2, h={h*1e3:.2f} mm (mean edge {hm2[-1]*1e3:.3f}): {m.n_edges} edges, {st['n_unknowns']} "
          f"unknowns, LU {st['nnz_LU']:.2e}, factor {st['t_factor']:.1f} s, RSS {rss():.0f} MB | "
          f"max|dS21| {e21[-1]:.3e}  max|S11| {e11[-1]:.3e}  per f: "
          + " ".join(f"{v:.1e}" for v in curves[-1]), flush=True)
print("      orders |dS21|: " + ", ".join(f"{x:.2f}" for x in orders(hm2, e21))
      + " ; |S11|: " + ", ".join(f"{x:.2f}" for x in orders(hm2, e11)), flush=True)
o21 = ls_order(hm2[1:], e21[1:])
check(6, "empty WR42 max_f|S21-exp(-j beta L)| (finest), LS order (4 finest)", f"{e21[-1]:.3e}, order {o21:.2f}",
      0, e21[-1], "<1e-3 and order>=3", e21[-1] < 1e-3 and o21 >= 3)
check(7, "empty WR42 max_f|S11|,|S22| (finest), decreasing (4 finest)", f"{e11[-1]:.3e}", 0, e11[-1],
      "<1e-4 and decreasing", e11[-1] < 1e-4 and dec(e11[1:]))

# ---- 18.12 order-1 reference on the same guide --------------------------------------------------
e21_1, rows1 = [], []
for h in [1.0e-3, 0.7e-3, 0.5e-3]:
    m = box_guide(a, b, L, h)
    pr = Problem(m, ports(m, L))
    S, _, last = pr.sweep(freqs)
    e21_1.append(max(np.abs(S[:, 1, 0] - ref21).max(), np.abs(S[:, 0, 1] - ref21).max()))
    st = last.stats
    rows1.append(dict(order=1, h=h, h_mean=m.h_mean(), n_edges=m.n_edges, n_unknowns=st["n_unknowns"],
                      nnz_LU=st["nnz_LU"], t_factor=st["t_factor"], err_S21=e21_1[-1], peak_rss_MB=rss()))
    print(f"  order 1, h={h*1e3:.2f} mm: {m.n_edges} edges, {st['n_unknowns']} unknowns, LU {st['nnz_LU']:.2e}, "
          f"factor {st['t_factor']:.1f} s | max|dS21| {e21_1[-1]:.3e}", flush=True)
ok2 = [r for r in rows if r["err_S21"] <= e21_1[-1]]
if ok2:
    r2 = max(ok2, key=lambda r: r["h"])
    ratio = r2["nnz_LU"] / rows1[-1]["nnz_LU"]
    print(f"      equal accuracy: order 2 h = {r2['h']*1e3:.2f} mm (|dS21| {r2['err_S21']:.1e}, LU {r2['nnz_LU']:.1e}, "
          f"factor {r2['t_factor']:.2f} s) vs order 1 h = 0.5 mm (|dS21| {e21_1[-1]:.1e}, LU {rows1[-1]['nnz_LU']:.1e}, "
          f"factor {rows1[-1]['t_factor']:.2f} s)", flush=True)
else:
    ratio = np.inf
RESULTS["cost"] = dict(order2=rows, order1=rows1)

# ---- 18.8 slab ------------------------------------------------------------------------------------
z1, d, EPS = 3e-3, 3e-3, 4.0
Ls = 2 * z1 + d


def exact(f, eps2):
    w = 2 * np.pi * f
    kk = w / C0
    b1 = np.sqrt(complex(kk**2 - kc**2))
    b2 = np.sqrt(complex(kk**2 * eps2 - kc**2))
    Z1, Z2 = w * MU0 / b1, w * MU0 / b2
    t = b2 * d
    A_, B_, C_, D_ = np.cos(t), 1j * Z2 * np.sin(t), 1j * np.sin(t) / Z2, np.cos(t)
    den = A_ + B_ / Z1 + C_ * Z1 + D_
    ph = np.exp(-2j * b1 * z1)
    return (A_ + B_ / Z1 - C_ * Z1 - D_) / den * ph, 2 / den * ph


ex = np.array([exact(f, EPS) for f in freqs])
hss = [1.6e-3, 1.25e-3, 1.0e-3, 0.8e-3, 0.63e-3]
es11, es21, hms = [], [], []
for h in hss:
    m = box_guide(a, b, Ls, h, blocks=[("slab", (0, 0, z1), (a, b, d))])
    pr = N2.Problem2(m, ports(m, Ls), eps_r={"slab": EPS})
    S, _, last = pr.sweep(freqs)
    es11.append(np.abs(S[:, 0, 0] - ex[:, 0]).max())
    es21.append(np.abs(S[:, 1, 0] - ex[:, 1]).max())
    unit_max = max(unit_max, unitarity_error(S).max())
    recip_max = max(recip_max, reciprocity_error(S).max())
    hms.append(m.h_mean())
    print(f"  slab, order 2, h={h*1e3:.2f} mm: {m.n_edges} edges, {last.stats['n_unknowns']} unknowns: "
          f"max|dS11| {es11[-1]:.3e} max|dS21| {es21[-1]:.3e}", flush=True)
print("      orders S11: " + ", ".join(f"{x:.2f}" for x in orders(hms, es11))
      + " ; S21: " + ", ".join(f"{x:.2f}" for x in orders(hms, es21)), flush=True)
w8 = max(es11[-1], es21[-1])
check(8, "eps-4 slab max_f|S11-ex|, |S21-ex| (finest), decreasing (4 finest)", f"{es11[-1]:.3e}, {es21[-1]:.3e}",
      0, w8, "<1e-3 and decreasing", w8 < 1e-3 and dec(es11[1:]) and dec(es21[1:]))
check(9, "lossless: max|S^H S - I|, max|S - S^T| (all solves)", f"{unit_max:.1e}, {recip_max:.1e}", 0,
      max(unit_max, recip_max), "<1e-12", max(unit_max, recip_max) < 1e-12)

# ---- 18.10-18.11 copper walls ---------------------------------------------------------------------
Lc, sig = 40e-3, 5.8e7


def alpha_c(f):
    kk = 2 * np.pi * f / C0
    bb = np.sqrt(kk**2 - kc**2)
    Rs = surface_impedance(f, sig).real
    return Rs * (2 * b * np.pi**2 + a**3 * kk**2) / (a**3 * b * bb * kk * ETA0)


aref = alpha_c(freqs)
ea, hml, ident, rec_l, pas = [], [], 0.0, 0.0, -np.inf
for h in [1.6e-3, 1.25e-3, 1.0e-3]:
    m = box_guide(a, b, Lc, h)
    pp = ports(m, Lc)
    pr = N2.Problem2(m, pp, impedance=[ImpedanceWall(wall_faces(m, pp[0].faces, pp[1].faces), sigma=sig,
                                                     label="Cu")])
    S, Pw = [], []
    for f in freqs:
        sol = pr.solve(f, keep_fields=True)
        S.append(sol.S)
        Pw.append(sol.wall_loss())
    S, Pw = np.array(S), np.array(Pw)
    Pabs = absorbed_power(S)
    ident = max(ident, (np.abs(Pabs - Pw) / np.abs(Pw)).max())
    rec_l = max(rec_l, reciprocity_error(S).max())
    pas = max(pas, (sigma_max(S) - 1).max())
    al = -np.log(np.abs(S[:, 1, 0]) ** 2 / (1 - np.abs(S[:, 0, 0]) ** 2)) / (2 * Lc)
    ea.append(np.abs(al / aref - 1).max())
    hml.append(m.h_mean())
    print(f"  Cu walls, order 2, h={h*1e3:.2f} mm: alpha rel. err per f " + " ".join(f"{x:+.2e}" for x in al / aref - 1),
          flush=True)
check(10, "Cu walls alpha vs Pozar (finest), decreasing", f"{ea[-1]:.3e}", 0, ea[-1], "<5e-3 and decreasing",
      ea[-1] < 5e-3 and dec(ea))
check(11, "Cu walls: energy identity rel.; |S-S^T|; sigma_max-1", f"{ident:.1e}; {rec_l:.1e}; {pas:+.1e}", 0, ident,
      "<1e-6; <1e-12; <=1e-12", ident < 1e-6 and rec_l < 1e-12 and pas <= 1e-12)
check(12, "cost: LU entries of order 2 at the accuracy of order 1 (h=0.5 mm) / order 1", f"{ratio:.3f}", "<0.2",
      ratio, "<0.2", ratio < 0.2)

# ---- 18.13 nested Kuhn meshes (diagnosis of 18.6/18.7) -------------------------------------------
KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]


def kuhn_box(nx, ny, nz, Lz):
    xs, ys, zs = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), np.linspace(0, Lz, nz + 1)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.c_[Xg.ravel(), Yg.ravel(), Zg.ravel()]
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = [idx(i + (c >> 2 & 1), j + (c >> 1 & 1), k + (c & 1)) for c in range(8)]
                tets += [[v[q] for q in t] for t in KUHN]
    return Mesh3D(nodes, np.array(tets), np.zeros(len(tets), int), ["air"])


Lk = 10e-3
fk = np.array([18e9, 22e9, 26e9])
bk = np.sqrt((2 * np.pi * fk / C0) ** 2 - kc**2)
ek, ek11 = [], []
for n in (2, 4, 8):
    m = kuhn_box(2 * n, n, int(round(2 * n * Lk / a)), Lk)
    pr = N2.Problem2(m, ports(m, Lk))
    S, _, last = pr.sweep(fk)
    ek.append(np.abs(S[:, 1, 0] - np.exp(-1j * bk * Lk)).max())
    ek11.append(np.abs(S[:, 0, 0]).max())
    print(f"  Kuhn n={n}: {last.stats['n_unknowns']} unknowns, LU {last.stats['nnz_LU']:.1e}: max|dS21| {ek[-1]:.3e}, "
          f"max|S11| {ek11[-1]:.3e}", flush=True)
ok_ = [float(np.log2(ek[i] / ek[i + 1])) for i in range(2)]
print("      Kuhn orders |dS21|: " + ", ".join(f"{x:.2f}" for x in ok_), flush=True)
RESULTS["kuhn"] = dict(errors_S21=list(map(float, ek)), errors_S11=list(map(float, ek11)), orders=ok_)
check(13, "nested Kuhn meshes: order of max_f|dS21| (finest pair); |S11| decreasing", f"{ok_[-1]:.2f}", 4,
      abs(ok_[-1] - 4), ">=3.5 and decreasing", ok_[-1] >= 3.5 and dec(ek11))

# figure
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].loglog(np.array(hm2) * 1e3, e21, "o-", label="order 2: max |S21 - exact|")
ax[0].loglog(np.array(hm2) * 1e3, e11, "s-", label="order 2: max |S11|")
ax[0].loglog([r["h_mean"] * 1e3 for r in rows1], e21_1, "^-", label="order 1: max |S21 - exact|")
hh = np.array(hm2) * 1e3
ax[0].loglog(hh, e21[-1] * (hh / hh[-1]) ** 4, "k:", label="O(h^4)")
ax[0].set_xlabel("mean edge (mm)"), ax[0].set_ylabel("abs. error"), ax[0].legend(fontsize=8)
ax[0].set_title("empty WR42, L = 30 mm, 18-26 GHz")
ax[1].loglog([r["nnz_LU"] for r in rows], e21, "o-", label="order 2")
ax[1].loglog([r["nnz_LU"] for r in rows1], e21_1, "^-", label="order 1")
ax[1].set_xlabel("LU entries (L + U)"), ax[1].set_ylabel("max |S21 - exact|"), ax[1].legend()
ax[1].set_title("cost at equal accuracy")
fig.tight_layout()
fig.savefig("figures/m3_nedelec2.png", dpi=150)
with open("out/check_18.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
print(f"check 18: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
