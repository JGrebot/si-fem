r"""Check 19 (PLAN.md): second-order port modes (sifem.portmodes2) against closed forms.

The 2D solver uses the first-kind degree-2 edge space for E_t (8 functions per triangle) and P2 for
phi (Lee-Sun-Cendes); its functions are the traces of the 3D second-order elements (nedelec2), so
these modes are the waveport data of the order-2 3D solver. References as in check 5 (Pozar,
Microwave Engineering, Sec. 3.3, and the LSM10 root derived in check 5's docstring).

Meshes. Observed orders are measured on NESTED meshes: a coarse Gmsh triangulation refined
uniformly (every triangle split into 4 at its edge midpoints), so h halves exactly and the error
constant is stable; the meshes stay unstructured like the 3D port faces. (A first development probe
on the alternating-diagonal structured grids of check 5 gave pattern-dependent errors, e.g. TE10
k_c errors -3.6e-10 at n = 8 and +1.8e-9 at n = 16, +8.2e-9 at n = 32, +5.1e-10 at n = 64: genuine
discretisation errors - unchanged under a rotation of the mesh - but with mesh-pattern
superconvergence that makes orders between successive grids meaningless.)

Expected (portmodes2 docstring section 4): beta^2, beta, k_c O(h^4); line voltages and impedances
built from the field O(h^2) or better; coax geometry (inscribed polygon) O(h^2).

Sub-checks (targets fixed before the first run of this script; the accuracy targets 19.2-19.4 were
informed by the development probes quoted above, the orders are the theoretical ones minus 0.5):
  Element level (one random triangle; independent 7-point and 12-point quadratures):
  19.1  the 8 functions reproduce every field of the space (linear fields and the rotational
        quadratic x times (alpha.x) z-type field), by L2 projection: max rel. error         < 1e-12;
        and do NOT reproduce a general quadratic (incomplete space): error                  > 1e-3
  19.2  gradients of P2 are in the space: int W_a . grad L_n by quadrature = (T D)_an        < 1e-12
  WR42 (a = 10.668 mm, b = 4.318 mm), 20 GHz, nested meshes h0 = 2 mm / 2^k, k = 0..4:
  19.3  TE10 k_c rel. error at the finest level                                             < 1e-8
  19.4  TE20 k_c, TE01 k_c (evanescent at 20 GHz) rel. error at the finest level            < 1e-7
  19.5  observed order of the TE10 beta error (least squares over levels 1-4)              >= 3.5
  19.6  observed orders of the TE20, TE01 k_c errors (same)                                >= 3.5
  19.7  TE10 Z_pv (centre voltage line) vs 2 (b/a) Z_TE, finest level, rel.               < 1e-6
  19.8  lossy TE10 (eps 2.2 (1 - 0.01 j)): complex beta rel. error at the finest level      < 1e-8,
        order >= 3.5, Im beta < 0 and Re beta > 0 on every level
  19.9  slab-loaded WR42 (eps 4 for y < b/3) LSM10 beta, nested structured meshes (interface on a
        grid line), finest rel. error < 1e-8 and order >= 3.5
  19.10 unconjugated orthogonality of TE10 and TE20 at 30 GHz: max |(u_1 . e_2)/N_1|, |(u_2 . e_1)/N_2|
        < 1e-10 (an independent test that u_vector, H_t and the quadrature agree with the pencil)
  19.11 (CONSISTENCY) Re P = 1 W, N = 2, (u . e)/N = 1 for TE10 (imposed by normalize)      < 1e-12
  Coax (a = 0.5 mm, b = 1.75 mm, eps_r 2.1, 10 GHz; Gmsh meshes, circles as inscribed polygons):
  19.12 (CONSISTENCY) TEM beta = k0 sqrt(eps_r) (exact on every mesh, portmodes section 3)  < 1e-10
  19.13 Z_pv rel. error at h = 0.025 mm                                                     < 1e-4,
        observed order >= 1.8 (geometry-limited: the polygon, not the elements)

Run: sh tools/remote.sh python checks/check_19_portmodes2.py
"""
import json
import sys
import warnings

import numpy as np
from scipy.constants import c as C0, epsilon_0, mu_0
from scipy.optimize import brentq

from sifem import nedelec2 as N2
from sifem.portmodes import annulus_mesh, rect_mesh, rectangle_mesh_gmsh
from sifem.portmodes2 import D7, PortMesh2, solve_modes2

ETA0 = np.sqrt(mu_0 / epsilon_0)
RESULTS, FAILED = {}, []
CONSISTENCY = {11, 12}


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    label = f"CONSISTENCY {quantity}" if key in CONSISTENCY else quantity
    print(f"CHECK 19.{key}  {label}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"19.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def ls_order(h, err):
    return float(np.polyfit(np.log(h), np.log(np.abs(err)), 1)[0])


def show(name, h, err):
    err = np.abs(np.asarray(err))
    o = [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]
    print(f"      {name}: errors " + ", ".join(f"{e:.2e}" for e in err)
          + "  orders " + ", ".join(f"{x:.2f}" for x in o), flush=True)
    RESULTS.setdefault("orders", {})[name] = dict(h=list(map(float, h)), errors=list(map(float, err)),
                                                  orders=o)


def refine(nodes, tris):
    """Uniform (red) refinement: each triangle into 4 at its edge midpoints."""
    tris = np.asarray(tris)
    nn = len(nodes)
    e = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    ue, inv = np.unique(e, axis=0, return_inverse=True)
    mid = nn + inv.reshape(-1, 3)                          # midpoint of (0,1), (1,2), (2,0)
    new = np.vstack([nodes, nodes[ue].mean(axis=1)])
    a, b_, c = tris.T
    m01, m12, m20 = mid.T
    t = np.vstack([np.c_[a, m01, m20], np.c_[m01, b_, m12], np.c_[m20, m12, c], np.c_[m01, m12, m20]])
    return new, t


a, b = 10.668e-3, 4.318e-3
vline = ((a / 2, 0.0), (a / 2, b))
kc = lambda m, n: np.pi * np.hypot(m / a, n / b)

# ---- 19.1-19.2 element level ---------------------------------------------------------------------
rng = np.random.default_rng(3)
P = rng.standard_normal((3, 2))
Pm = PortMesh2(P, np.array([[0, 1, 2]]))
area = Pm.area[0]
# 12-point degree-6 rule from the 7-point rule's sub-triangles would do; use a Duffy-collapsed Gauss rule
gx, gw = np.polynomial.legendre.leggauss(8)
u_, v_ = np.meshgrid(0.5 * (gx + 1), 0.5 * (gx + 1), indexing="ij")
W_ = np.outer(gw, gw) * 0.25
l1 = u_.ravel()
l2 = (v_ * (1 - u_)).ravel()
wq = (W_ * (1 - u_)).ravel() * 2 * area                   # sums to area
lam = np.c_[1 - l1 - l2, l1, l2]
lam_s = lam                                                 # bary in sorted order (identity: tri sorted)
t0 = np.zeros(len(lam), int)
X = lam @ Pm.nodes[Pm.stris[0]]
Bf = Pm.basis2(t0, lam_s)                                   # (K, 8, 2)
Mloc = np.einsum("k,kad,kbd->ab", wq, Bf, Bf)
c0 = X.mean(axis=0)


def project(fun):
    F = fun(X)
    y = np.linalg.solve(Mloc, np.einsum("k,kad,kd->a", wq, Bf, F))
    return np.sqrt(np.sum(wq * np.sum((np.einsum("a,kad->kd", y, Bf) - F) ** 2, 1))
                   / np.sum(wq * np.sum(F**2, 1)))


errs = []
for _ in range(5):
    A0, A1, al = rng.standard_normal(2), rng.standard_normal((2, 2)), rng.standard_normal(2)
    # space = P1^2 + {(-y, x) (alpha . (x, y))}
    f = lambda x: A0 + (x - c0) @ A1.T + np.c_[-(x - c0)[:, 1], (x - c0)[:, 0]] * ((x - c0) @ al)[:, None]
    errs.append(project(f))
e_in = max(errs)
e_out = project(lambda x: np.c_[(x - c0)[:, 0] ** 2, 0 * x[:, 0]])
check(1, "2D element: reproduction of R_2 fields (max rel L2) / of (x^2, 0)", f"{e_in:.2e} / {e_out:.2e}",
      "0 / >0", e_in, "<1e-12 and >1e-3", e_in < 1e-12 and e_out > 1e-3)
# 19.2: int W_a . grad L_n = (T D)_an on the single triangle
_, _, Mphi = N2.ref(3)
GL = Pm.p2_gradients(t0, lam_s)                             # (K, 6, 2)
G_quad = np.einsum("k,kad,knd->an", wq, Bf, GL)
Dl = Pm.D.toarray()                                          # (8, n_phi) for one triangle
phi_order = Pm.tri_phi[0]                                    # local P2 -> global phi index
G_TD = (Mloc @ Dl)[:, phi_order]
e = np.abs(G_quad - G_TD).max() / np.abs(G_quad).max()
check(2, "2D element: int W.grad L (quadrature) = T D", f"{e:.2e}", 0, e, "<1e-12", e < 1e-12)

# ---- WR42 on nested unstructured meshes ------------------------------------------------------------
f20 = 20e9
k0 = 2 * np.pi * f20 / C0
nodes0, tris0 = rectangle_mesh_gmsh(a, b, 2e-3)
levels = []
nd, tr = nodes0, tris0
for k in range(5):
    levels.append((2e-3 / 2**k, nd, tr))
    nd, tr = refine(nd, tr)
hs, e10, e20, e01, eb, ez = [], [], [], [], [], []
Zte = lambda beta: ETA0 * k0 / beta
for h, nd, tr in levels:
    pm = PortMesh2(nd, tr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms = solve_modes2(pm, f20, n_modes=3, vline=vline)
    b2 = np.array([m.beta**2 for m in ms]).real
    kch = np.sqrt(k0**2 - b2)
    m = ms[0]
    bex = np.sqrt(k0**2 - kc(1, 0) ** 2)
    Zpv = m.impedances()["Z_pv"].real
    Zex = 2 * (b / a) * Zte(bex)
    hs.append(h)
    e10.append(kch[0] / kc(1, 0) - 1)
    e20.append(kch[1] / kc(2, 0) - 1)
    e01.append(kch[2] / kc(0, 1) - 1)
    eb.append(m.beta.real / bex - 1)
    ez.append(Zpv / Zex - 1)
    print(f"   h = {h*1e3:.4f} mm, {len(tr)} triangles, {pm.n_dofs} DOFs: k_c errors TE10 {e10[-1]:+.3e} "
          f"TE20 {e20[-1]:+.3e} TE01 {e01[-1]:+.3e}; beta TE10 {eb[-1]:+.3e}; Z_pv {ez[-1]:+.3e}", flush=True)
    if h == levels[-1][0]:
        P_, N_, A_ = m.complex_power(), m.cross_norm(), m.amplitude(m.e)
show("TE10 k_c", hs, e10)
show("TE20 k_c", hs, e20)
show("TE01 k_c", hs, e01)
show("TE10 beta", hs, eb)
show("TE10 Z_pv", hs, ez)
check(3, "WR42 TE10 k_c (finest nested level)", f"{kc(1,0)*(1+e10[-1]):.12g}", f"{kc(1,0):.12g}",
      abs(e10[-1]), "rel<1e-8", abs(e10[-1]) < 1e-8)
w = max(abs(e20[-1]), abs(e01[-1]))
check(4, "WR42 TE20, TE01 k_c (finest)", f"{e20[-1]:+.2e}, {e01[-1]:+.2e}", 0, w, "rel<1e-7", w < 1e-7)
o10 = ls_order(hs[1:], eb[1:])
check(5, "TE10 beta observed order (LS, levels 1-4)", f"{o10:.2f}", 4, abs(o10 - 4), ">=3.5", o10 >= 3.5)
o20, o01 = ls_order(hs[1:], e20[1:]), ls_order(hs[1:], e01[1:])
check(6, "TE20, TE01 k_c observed orders (LS, levels 1-4)", f"{o20:.2f}, {o01:.2f}", 4,
      abs(min(o20, o01) - 4), ">=3.5", min(o20, o01) >= 3.5)
check(7, "TE10 Z_pv vs 2(b/a)Z_TE (finest)", f"{ez[-1]:+.3e}", 0, abs(ez[-1]), "rel<1e-6", abs(ez[-1]) < 1e-6)
en = max(abs(P_ - 1), abs(N_ - 2), abs(A_ - 1))
check(11, "TE10 Re P = 1, N = 2, (u.e)/N = 1", f"P={P_:.15f} N={N_:.15f} amp={A_:.15f}", "1, 2, 1", en,
      "<1e-12", en < 1e-12)

# ---- 19.8 lossy TE10 ---------------------------------------------------------------------------------
eps_l = 2.2 * (1 - 0.01j)
bl = np.sqrt(k0**2 * eps_l - kc(1, 0) ** 2)
bl = bl if bl.imag < 0 else -bl
el, signs = [], True
for h, nd, tr in levels:
    m = solve_modes2(PortMesh2(nd, tr, eps_r=eps_l), f20, 1, vline=vline)[0]
    el.append(abs(m.beta / bl - 1))
    signs &= (m.beta.imag < 0) and (m.beta.real > 0)
show("lossy TE10 complex beta", hs, el)
ol = ls_order(hs[1:], el[1:])
check(8, "lossy TE10 complex beta (finest), order, signs", f"err {el[-1]:.2e}, order {ol:.2f}, signs {signs}",
      f"{bl:.10g}", el[-1], "rel<1e-8, order>=3.5, Im<0<Re", el[-1] < 1e-8 and ol >= 3.5 and signs)

# ---- 19.9 slab-loaded WR42 (LSM10) ----------------------------------------------------------------
e1, e2, d = 4.0, 1.0, b / 3
kx = np.pi / a


def ksin(q, x):
    return np.sqrt(q) * np.sin(np.sqrt(q) * x) if q >= 0 else -np.sqrt(-q) * np.sinh(np.sqrt(-q) * x)


def kcos(q, x):
    return np.cos(np.sqrt(q) * x) if q >= 0 else np.cosh(np.sqrt(-q) * x)


def F(beta):
    q1, q2 = k0**2 * e1 - kx**2 - beta**2, k0**2 * e2 - kx**2 - beta**2
    return ksin(q1, d) / e1 * kcos(q2, b - d) + ksin(q2, b - d) / e2 * kcos(q1, d)


bmax = np.sqrt(k0**2 * e1 - kx**2)
grid = np.linspace(1e-6 * bmax, bmax * (1 - 1e-12), 200001)
vals = np.array([F(x) for x in grid])
idx = np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))
bref = max(brentq(F, grid[i], grid[i + 1], xtol=1e-13 * bmax, rtol=1e-15, maxiter=500) for i in idx)
print(f"   LSM10 exact beta = {bref:.13f} rad/m", flush=True)
nd, tr = rect_mesh(np.linspace(0, a, 7), np.linspace(0, b, 4))      # y lines at 0, b/3, 2b/3, b
hsl, esl = [], []
for k in range(5):
    cy = nd[tr][:, :, 1].mean(axis=1)
    m = solve_modes2(PortMesh2(nd, tr, eps_r=np.where(cy < d, e1, e2)), f20, 1, vline=vline)[0]
    hsl.append(a / 6 / 2**k)
    esl.append(m.beta.real / bref - 1)
    print(f"   LSM10 level {k}: {len(tr)} triangles, beta = {m.beta.real:.12f}, rel err {esl[-1]:+.3e}",
          flush=True)
    nd, tr = refine(nd, tr)
show("LSM10 beta", hsl, esl)
os_ = ls_order(hsl[1:], esl[1:])
check(9, "slab-loaded WR42 LSM10 beta (finest), order", f"err {esl[-1]:+.2e}, order {os_:.2f}", f"{bref:.12f}",
      abs(esl[-1]), "rel<1e-8, order>=3.5", abs(esl[-1]) < 1e-8 and os_ >= 3.5)

# ---- 19.10 orthogonality ---------------------------------------------------------------------------
pm = PortMesh2(*levels[2][1:])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m1, m2 = solve_modes2(pm, 30e9, 2, vline=vline)
o = max(abs(m1.u_vector() @ m2.e) / abs(m1.cross_norm()), abs(m2.u_vector() @ m1.e) / abs(m2.cross_norm()))
check(10, "TE10/TE20 unconjugated orthogonality at 30 GHz", f"{o:.2e}", 0, o, "<1e-10", o < 1e-10)

# ---- 19.12-19.13 coax ------------------------------------------------------------------------------
r1, r2, er = 0.5e-3, 1.75e-3, 2.1
Z0 = ETA0 / (2 * np.pi * np.sqrt(er)) * np.log(r2 / r1)
fc = 10e9
kc0 = 2 * np.pi * fc / C0
ch, cz, cb = [0.1e-3, 0.05e-3, 0.025e-3], [], []
for h in ch:
    nodes, tris = annulus_mesh(r1, r2, h)
    pmc = PortMesh2(nodes, tris, eps_r=er)
    m = solve_modes2(pmc, fc, 1, vline=((r1, 0.0), (r2, 0.0)))[0]
    cz.append(m.impedances()["Z_pv"].real / Z0 - 1)
    cb.append(abs(m.beta.real / (kc0 * np.sqrt(er)) - 1))
    # diagnosis (information, not a check): the inscribed polygons have N sides; with the
    # area-equivalent radius r_eq = r sqrt(N sin(2 pi/N) / (2 pi)) the geometric error of
    # Z = eta/(2 pi sqrt(eps)) ln(b/a) is (d b/b - d a/a) / ln(b/a)
    rr = np.hypot(*nodes.T)
    n1, n2 = (np.sum(np.abs(rr - r) < 1e-9 * r2) for r in (r1, r2))
    shrink = lambda N: np.sqrt(N * np.sin(2 * np.pi / N) / (2 * np.pi)) - 1
    zgeo = (shrink(n2) - shrink(n1)) / np.log(r2 / r1)
    print(f"   coax h = {h*1e3:.3f} mm, {len(tris)} triangles: beta err {cb[-1]:.2e}, Z_pv err {cz[-1]:+.3e}; "
          f"polygons N = {n1}, {n2}: area-radius estimate of the geometric error {zgeo:+.3e}, "
          f"remainder {cz[-1] - zgeo:+.1e}", flush=True)
show("coax Z_pv", ch, cz)
check(12, "coax TEM beta = k0 sqrt(eps_r)", f"{max(cb):.2e}", 0, max(cb), "<1e-10", max(cb) < 1e-10)
oc = ls_order(ch, cz)
check(13, "coax Z_pv (h = 0.025 mm), order (geometry-limited)", f"err {cz[-1]:+.2e}, order {oc:.2f}",
      f"{Z0:.8f}", abs(cz[-1]), "rel<1e-4, order>=1.8", abs(cz[-1]) < 1e-4 and oc >= 1.8)

with open("out/check_19.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
n_ind = len([k for k in RESULTS if k.startswith("19.") and int(k.split(".")[1]) not in CONSISTENCY])
print(f"check 19: {len(FAILED)} failed; {n_ind} independent, {len(CONSISTENCY)} consistency sub-checks")
sys.exit(1 if FAILED else 0)
