"""Check 5 (PLAN.md): waveport eigenmodes of sifem.portmodes against closed forms.

References (all derived in the sifem/portmodes.py docstring; TE fields as in Pozar, Microwave
Engineering, Sec. 3.3):
  rectangular a x b guide, PEC: k_c(mn) = pi sqrt((m/a)^2 + (n/b)^2), beta = sqrt(k0^2 - k_c^2),
  Z_TE = eta0 k0 / beta; TE10 with the centre voltage line and the broad-wall current:
  Z_pv = 2 (b/a) Z_TE, Z_pi = (pi^2/8)(b/a) Z_TE, Z_vi = (pi/2)(b/a) Z_TE.
  Symmetry: half-height cut (E normal to it) = PEC wall, impedance multiplier 2;
            half-width cut (E tangential) = PMC wall, multiplier 1/2.
  coax a < r < b, eps_r: TEM beta = k0 sqrt(eps_r), Z0 = eta0 / (2 pi sqrt(eps_r)) ln(b/a)
  (the usual "60/sqrt(eps_r) ln(b/a)" rounds eta0/(2 pi) = 59.958 to 60, a 7e-4 relative error,
  larger than the 1e-3 target allows; the exact constant is used).

Independent verifications and consistency checks. A sub-check is labelled CONSISTENCY when it holds by
construction (the code or the discretisation makes it exact, so it cannot measure the approximation error):
  05.5        Z_w = int|E_t|^2/(2P) = omega mu0 / beta_h exactly for a discrete TE mode (phi = 0), i.e. 05.2 again;
  05.13-05.15 half-width model: the PMC cut sits on a mirror plane of the structured mesh, same numbers as 05.2,
              05.6, 05.7;
  05.16, 05.20  the discrete TEM beta of a homogeneous coax equals k0 sqrt(eps_r) on every mesh (portmodes
              docstring, "TEM and quasi-TEM"); only the round-off of the eigen-solve is measured;
  05.18, 05.19  Z_pi = Z_pv for the discrete TEM mode (current_weighted is the discrete charge times v), so
              Z_vi = Z_pv too;
  05.21       Z_pv(f) of the discrete TEM mode does not depend on f (same mesh): round-off only;
  05.22-05.25 normalisation (Re P = 1, N = 2), amplitude (u.e)/N = 1 and phase (V real positive) are imposed by
              PortMode.normalize;
  05.32, 05.36  see below.
The others are compared with an exact or closed-form reference (or, for 05.35, with a property no line of the
code imposes). The script prints the two counts at the end.

Stronger sub-checks (targets fixed before the first run):
  05.27-05.30 lossy TE10, WR42 filled with eps = 2.2 (1 - 0.01 j), 20 GHz, n = 20 ... 160:
      beta = sqrt(k0^2 eps - k_c^2) with Im beta < 0 (decay towards +z for e^{+jwt}; then Re beta > 0, forward).
      05.27 complex beta, rel. error < 1e-3 at the finest mesh; 05.28 observed order (least-squares slope of
      |beta_h / beta - 1| over the four meshes) >= 1.8; 05.29 alpha = -Im beta, rel. error < 1e-3 (the loss
      itself, 6e-3 of beta, would be invisible in 05.27); 05.30 Im beta < 0 and Re beta > 0 on every mesh
      (solve_modes picks the root with Im beta <= 0, so Re beta > 0 is what tests the sign of the loss term in
      the assembled pencil: a conjugated eps would give Re beta < 0 here).
  05.31-05.32 lossy coax TEM, eps = 2.1 (1 - 0.02 j), 10 GHz: Z0 = eta0 ln(b/a) / (2 pi sqrt(eps)) is complex
      with Im Z0 > 0 (Z0 = sqrt(j w L / (G + j w C)) has a positive phase for e^{+jwt}).
      05.31 complex Z_pv, rel. error < 1e-3 at the finest mesh. 05.32 (CONSISTENCY) arg Z_pv = arg Z0 to
      < 1e-9 rad: for the discrete TEM mode Z_pv = w mu0 |V|^2 / (beta_h int|E_t|^2) and beta_h is exact, so
      the phase is exact by construction; the check guards the conjugations in P and Z_pv (P instead of P*
      flips the sign).
  05.33-05.34 WR42 loaded with a slab eps_1 = 4 on the bottom third (0 < y < d = b/3), air above, 20 GHz.
      E of the fundamental mode is normal to the interface. Reference: the LSM_10 mode (H_y = 0), derived here.
      Take H = curl(psi y_hat) with psi = sin(pi x/a) f(y) exp(-j beta z) in each layer; then
      E = curl H / (j w eps) = (grad(d_y psi) - y_hat lap psi) / (j w eps), so H_y = 0 and
          E_x = d_x d_y psi / (j w eps),  E_z = d_z d_y psi / (j w eps),  H_x = -d_z psi,  H_z = d_x psi,
      and the Helmholtz equation gives f'' + k_i^2 f = 0 with k_i^2 = k0^2 eps_i - (pi/a)^2 - beta^2.
      PEC walls y = 0, b (E_x = E_z = 0): f' = 0, so f = A cos(k_1 y) below, B cos(k_2 (b - y)) above.
      (PEC walls x = 0, a: E_y, E_z ~ sin(pi x/a) vanish.) Interface y = d: tangential H continuous -> f
      continuous; tangential E continuous -> f'/eps continuous. Dividing the two conditions:
          (k_1/eps_1) tan(k_1 d) + (k_2/eps_2) tan(k_2 (b - d)) = 0 .
      Multiplied by cos(k_1 d) cos(k_2 (b - d)) it becomes the pole-free, real function
          F(beta) = (k_1/eps_1) sin(k_1 d) cos(k_2 (b-d)) + (k_2/eps_2) sin(k_2 (b-d)) cos(k_1 d),
      with k sin(k x) = -kappa sinh(kappa x) and cos(k x) = cosh(kappa x) when k^2 = -kappa^2 < 0 (field
      evanescent in the air layer). The fundamental (LSM_10) is the largest root beta in (0, sqrt(k0^2 eps_1 -
      (pi/a)^2)); it is bracketed on a fine grid and refined with brentq (xtol 1e-12 relative). Meshes n x ny =
      22 x 9, 44 x 18, 88 x 36, 176 x 72 (h_x ~ h_y, interface y = b/3 on a grid line).
      05.33 beta rel. error < 1e-3 at the finest mesh; 05.34 observed order (least-squares slope) >= 1.8.
  05.35-05.36 WR42 at 30 GHz (TE10 and TE20 both propagate), n = 40: 05.35 unconjugated orthogonality
      max(|int e_1 x h_2| / |N_1|, |int e_2 x h_1| / |N_2|) < 1e-10. For the discrete modes this is the
      B-orthogonality of the generalized eigenvectors (the phi rows of the pencil give G^T e = (S - k0^2 M) phi);
      it holds only if H_t, u_vector and the cross-product quadrature agree with the assembled matrices, and no
      line of the code imposes it. 05.36 (CONSISTENCY) a mixed field 0.3 e_1 + (0.7 - 0.2 j) e_2 returns its
      amplitudes to < 1e-10: by linearity this follows from 05.35 and 05.24.

Run: sh tools/remote.sh python checks/check_05_port_modes.py
"""
import json
import sys
import warnings

import numpy as np
from scipy.constants import c as C0, epsilon_0, mu_0
from scipy.optimize import brentq

from sifem.portmodes import (PortMesh, annulus_mesh, rect_mesh, rectangle_mesh_gmsh, solve_modes)

ETA0 = np.sqrt(mu_0 / epsilon_0)
RESULTS, FAILED = {}, []
# sub-checks that hold by construction (see the module docstring); printed with the label CONSISTENCY
CONSISTENCY = {5, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 32, 36}


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    kind = "consistency" if key in CONSISTENCY else "independent"
    label = f"CONSISTENCY {quantity}" if kind == "consistency" else quantity
    fmt = (lambda z: f"{z:.10g}") if np.isrealobj(value) and np.isrealobj(reference) else \
        (lambda z: f"{complex(z):.10g}")
    print(f"CHECK 05.{key}  {label}  value={fmt(value)}  reference={fmt(reference)}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"05.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status, kind=kind)
    if not ok:
        FAILED.append(key)


def rel_check(key, quantity, value, reference, tol=1e-3):
    err = abs(value / reference - 1)
    check(key, quantity, value, reference, err, f"rel<{tol:g}", err < tol)


def ls_order(h, err):
    """Least-squares slope of log|err| against log h."""
    return float(np.polyfit(np.log(h), np.log(np.abs(err)), 1)[0])


def orders(h, err):
    h, err = np.asarray(h, float), np.abs(np.asarray(err, float))
    return [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]


def show_orders(name, h, err):
    o = orders(h, err)
    print(f"      {name}: errors " + ", ".join(f"{e:.2e}" for e in np.abs(err))
          + "  observed orders " + ", ".join(f"{x:.2f}" for x in o), flush=True)
    RESULTS.setdefault("orders", {})[name] = dict(h=list(map(float, h)),
                                                  errors=list(map(float, np.abs(err))), orders=o)
    return o


# Dunavant 7-point rule (degree 5): independent of the module's 3-point rule
_s15 = np.sqrt(15.0)
_pa, _pb = (6 - _s15) / 21, (6 + _s15) / 21
_D7 = np.array([[1 / 3, 1 / 3, 1 / 3, 9 / 40],
                *[[*np.roll([1 - 2 * _pa, _pa, _pa], k), (155 - _s15) / 1200] for k in range(3)],
                *[[*np.roll([1 - 2 * _pb, _pb, _pb], k), (155 + _s15) / 1200] for k in range(3)]])


def quad7(mesh):
    M = len(mesh.tris)
    t = np.repeat(np.arange(M), 7)
    lam = np.tile(_D7[:, :3], (M, 1))
    w = np.repeat(mesh.area, 7) * np.tile(_D7[:, 3], M)
    xy = np.einsum("kn,knd->kd", lam, mesh.nodes[mesh.tris[t]])
    return t, lam, w, xy


# ---------------------------------------------------------------------------
# 1. WR42 at 20 GHz
a, b, f = 10.668e-3, 4.318e-3, 20e9
k0 = 2 * np.pi * f / C0
kc = lambda m, n: np.pi * np.hypot(m / a, n / b)
beta10 = np.sqrt(k0**2 - kc(1, 0) ** 2)
Zte = ETA0 * k0 / beta10
Zpv_ex, Zpi_ex, Zvi_ex = 2 * b / a * Zte, np.pi**2 / 8 * b / a * Zte, np.pi / 2 * b / a * Zte
vline = ((a / 2, 0.0), (a / 2, b))
bottom = lambda p: np.abs(p[:, 1]) < 1e-9 * b
print(f"WR42 a={a*1e3} mm b={b*1e3} mm f=20 GHz: k0={k0:.4f}  kc10={kc(1,0):.4f}  beta10={beta10:.4f} "
      f"Z_TE={Zte:.4f} Ohm", flush=True)

ns = [20, 40, 80, 160]
hs, rows = [], []
shift_evan = k0**2 - 0.5 * (kc(2, 0) ** 2 + kc(0, 1) ** 2)     # between TE20 and TE01 (both evanescent)
for n in ns:
    ny = max(2, round(n * b / a))
    nodes, tris = rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b, ny + 1))
    mesh = PortMesh(nodes, tris)
    m = solve_modes(mesh, f, 1, vline=vline)[0]
    Z = m.impedances(iweight=mesh.conductor_weight(bottom))
    Zline = m.impedances(ipath=[(a, 0.0), (0.0, 0.0)])
    t, lam, w = mesh.quad_midpoints()
    Et = m.E_t(t, lam)
    Zw = np.sum(w * np.sum(abs(Et) ** 2, axis=1)) / (2 * m.power())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = solve_modes(mesh, f, 2, beta2=shift_evan)
    kc_ev = [np.sqrt(k0**2 - (md.beta**2).real) for md in ev]          # descending beta^2: TE20, TE01
    # mode profile against E_y = E0 sin(pi x / a), E0 from P = E0^2 a b / (4 Z_TE) = 1 W
    t7, l7, w7, xy7 = quad7(mesh)
    E0 = np.sqrt(4 * Zte / (a * b))
    Eex = np.c_[np.zeros(len(xy7)), E0 * np.sin(np.pi * xy7[:, 0] / a)]
    Eh = m.E_t(t7, l7)
    L2 = np.sqrt(np.sum(w7 * np.sum(abs(Eh - Eex) ** 2, axis=1)) / np.sum(w7 * np.sum(Eex**2, axis=1)))
    Hh = m.H_t(t7, l7)
    P7 = 0.5 * np.sum(w7 * (Eh[:, 0] * np.conj(Hh[:, 1]) - Eh[:, 1] * np.conj(Hh[:, 0]))).real
    hs.append(a / n)
    rows.append(dict(n=n, edges=len(mesh.edges), kc10=np.sqrt(k0**2 - m.beta.real**2), beta=m.beta.real,
                     Zw=Zw, Zpv=Z["Z_pv"].real, Zpi=Z["Z_pi"].real, Zvi=Z["Z_vi"].real,
                     Zpi_line=Zline["Z_pi"].real, kc20=kc_ev[0], kc01=kc_ev[1], L2=L2, P7=P7,
                     N=m.cross_norm(), amp=m.amplitude(m.e), V=m.voltage(), mode=m, mesh=mesh))
    print(f"   n={n:4d} ({len(mesh.edges)} edges): beta={m.beta.real:.6f}  Zpv={Z['Z_pv'].real:.5f}  "
          f"Zpi={Z['Z_pi'].real:.5f}  L2(E_t)={L2:.3e}", flush=True)

R = rows[-1]
rel_check(1, "WR42 TE10 k_c (rad/m)", R["kc10"], kc(1, 0))
rel_check(2, "WR42 TE10 beta (rad/m)", R["beta"], beta10)
rel_check(3, "WR42 TE20 k_c (rad/m)", R["kc20"], kc(2, 0))
rel_check(4, "WR42 TE01 k_c (rad/m)", R["kc01"], kc(0, 1))
rel_check(5, "WR42 TE10 wave impedance int|E_t|^2/(2P) (Ohm)", R["Zw"], Zte)
rel_check(6, "WR42 TE10 Z_pv (Ohm)", R["Zpv"], Zpv_ex)
rel_check(7, "WR42 TE10 Z_pi, weighted broad-wall current (Ohm)", R["Zpi"], Zpi_ex)
rel_check(8, "WR42 TE10 Z_vi (Ohm)", R["Zvi"], Zvi_ex)
print("   convergence under refinement (h = a/n, n = " + ", ".join(map(str, ns)) + "):")
show_orders("TE10 k_c", hs, [r["kc10"] / kc(1, 0) - 1 for r in rows])
show_orders("TE20 k_c", hs, [r["kc20"] / kc(2, 0) - 1 for r in rows])
show_orders("TE01 k_c", hs, [r["kc01"] / kc(0, 1) - 1 for r in rows])
show_orders("TE10 Z_w", hs, [r["Zw"] / Zte - 1 for r in rows])
show_orders("TE10 Z_pv", hs, [r["Zpv"] / Zpv_ex - 1 for r in rows])
show_orders("TE10 Z_pi (weighted current)", hs, [r["Zpi"] / Zpi_ex - 1 for r in rows])
show_orders("TE10 Z_pi (line current on the wall, HFSS-style, info)", hs,
            [r["Zpi_line"] / Zpi_ex - 1 for r in rows])

# unstructured mesh, to show nothing relies on the structured grid
nodes, tris = rectangle_mesh_gmsh(a, b, a / 80)
mu = solve_modes(PortMesh(nodes, tris), f, 1, vline=vline)[0]
print(f"   unstructured gmsh mesh h=a/80 ({len(tris)} triangles):")
rel_check(9, "WR42 TE10 k_c, unstructured mesh (rad/m)", np.sqrt(k0**2 - mu.beta.real**2), kc(1, 0))

# ---------------------------------------------------------------------------
# 2. Symmetry planes and the impedance multiplier (n = 160 resolution)
n = ns[-1]
hx = a / n
# half height: E_y is normal to the mid-height plane -> PEC wall; V halves, I unchanged, P halves
nyh = max(2, round(b / 2 / hx))
nodes, tris = rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b / 2, nyh + 1))
mesh_h = PortMesh(nodes, tris)
mh = solve_modes(mesh_h, f, 1, vline=((a / 2, 0.0), (a / 2, b / 2)))[0]
Zh = mh.impedances(iweight=mesh_h.conductor_weight(bottom), multiplier=2.0)
print("   half-height model, PEC symmetry plane at y = b/2, impedance multiplier 2:")
rel_check(10, "half-height (PEC cut) TE10 beta (rad/m)", mh.beta.real, beta10)
rel_check(11, "half-height (PEC cut) 2 x Z_pv (Ohm)", Zh["Z_pv"].real, Zpv_ex)
rel_check(12, "half-height (PEC cut) 2 x Z_pi (Ohm)", Zh["Z_pi"].real, Zpi_ex)
# half width: E_y is tangential to the mid-width plane -> PMC wall; V unchanged, I halves, P halves
ny = max(2, round(b / hx))
nodes, tris = rect_mesh(np.linspace(0, a / 2, n // 2 + 1), np.linspace(0, b, ny + 1))
mesh_w = PortMesh(nodes, tris, pmc=[((a / 2, 0.0), (a / 2, b))])
mw = solve_modes(mesh_w, f, 1, vline=((a / 2, 0.0), (a / 2, b)))[0]
Zw_ = mw.impedances(iweight=mesh_w.conductor_weight(bottom), multiplier=0.5)
print("   half-width model, PMC symmetry plane at x = a/2, impedance multiplier 1/2:")
rel_check(13, "half-width (PMC cut) TE10 beta (rad/m)", mw.beta.real, beta10)
rel_check(14, "half-width (PMC cut) 0.5 x Z_pv (Ohm)", Zw_["Z_pv"].real, Zpv_ex)
rel_check(15, "half-width (PMC cut) 0.5 x Z_pi (Ohm)", Zw_["Z_pi"].real, Zpi_ex)
# a PMC wall at mid-height is the wrong symmetry for TE10: no propagating mode is left
mesh_bad = PortMesh(nodes=mesh_h.nodes, tris=mesh_h.tris, pmc=[((0.0, b / 2), (a, b / 2))])
bad = [md for md in solve_modes(mesh_bad, f, 3) if (md.beta**2).real > 0]
print(f"   INFO half-height with a PMC top wall (wrong symmetry for TE10): {len(bad)} propagating "
      f"modes at 20 GHz (lowest cut-off of that guide is pi/b, i.e. {C0 / (2 * b) / 1e9:.1f} GHz)")
RESULTS["info_pmc_top_propagating_modes"] = len(bad)

# ---------------------------------------------------------------------------
# 3. Coax TEM
r1, r2, er = 0.5e-3, 1.75e-3, 2.1
Z0 = ETA0 / (2 * np.pi * np.sqrt(er)) * np.log(r2 / r1)
print(f"coax a={r1*1e3} mm b={r2*1e3} mm eps_r={er}: Z0 = {Z0:.6f} Ohm "
      f"(60/sqrt(eps_r) ln(b/a) = {60/np.sqrt(er)*np.log(r2/r1):.6f})", flush=True)
cline = ((r1, 0.0), (r2, 0.0))
inner = lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.5 * (r1 + r2)
fc = 10e9
kc0 = 2 * np.pi * fc / C0
ch, crow = [0.1e-3, 0.05e-3, 0.025e-3], []
for h in ch:
    nodes, tris = annulus_mesh(r1, r2, h)
    mesh = PortMesh(nodes, tris, eps_r=er)
    m = solve_modes(mesh, fc, 1, vline=cline)[0]
    Z = m.impedances(iweight=mesh.conductor_weight(inner))
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    loop = 0.5 * (r1 + r2) * np.c_[np.cos(th), np.sin(th)]
    Zl = m.impedances(ipath=loop, closed=True)
    crow.append(dict(h=h, beta=m.beta.real, Zpv=Z["Z_pv"].real, Zpi=Z["Z_pi"].real,
                     Zvi=Z["Z_vi"].real, Zloop=Zl["Z_pi"].real, mesh=mesh, mode=m))
    print(f"   h={h*1e3:.4f} mm ({len(mesh.edges)} edges): beta/(k0 sqrt(eps_r)) - 1 = "
          f"{m.beta.real/(kc0*np.sqrt(er))-1:.2e}  Z_pv={Z['Z_pv'].real:.6f}  Z_pi={Z['Z_pi'].real:.6f}  "
          f"Z_vi={Z['Z_vi'].real:.6f}  (Z_pi from one loop: {Zl['Z_pi'].real:.6f})", flush=True)
C = crow[-1]
rel_check(16, "coax TEM beta at 10 GHz (rad/m)", C["beta"], kc0 * np.sqrt(er))
rel_check(17, "coax Z_pv (Ohm)", C["Zpv"], Z0)
rel_check(18, "coax Z_pi, weighted current (Ohm)", C["Zpi"], Z0)
rel_check(19, "coax Z_vi (Ohm)", C["Zvi"], Z0)
print("   convergence under refinement (gmsh annulus, nodes on both circles, h halved):")
show_orders("coax Z_pv", ch, [r["Zpv"] / Z0 - 1 for r in crow])
show_orders("coax Z_pi (weighted current)", ch, [r["Zpi"] / Z0 - 1 for r in crow])
show_orders("coax Z_pi (single loop at mid radius, info)", ch, [r["Zloop"] / Z0 - 1 for r in crow])

# frequency sweep on the h = 0.05 mm mesh: 1-20 GHz must be accurate; then find where it breaks
mesh = crow[1]["mesh"]
wc = mesh.conductor_weight(inner)
Zref = crow[1]["Zpv"]                     # same-mesh value at 10 GHz (TEM: frequency independent)


def sweep_point(fr):
    k = 2 * np.pi * fr / C0
    ms = solve_modes(mesh, fr, 1, vline=cline)
    if not ms:
        return np.inf, np.inf
    Z = ms[0].impedances(iweight=wc)
    return abs(ms[0].beta / (k * np.sqrt(er)) - 1), abs(Z["Z_pv"] / Zref - 1)


band = [1e9, 2e9, 5e9, 10e9, 20e9]
bres = [sweep_point(fr) for fr in band]
eb, ez = max(r[0] for r in bres), max(r[1] for r in bres)
check(20, "coax 1-20 GHz: max |beta/(k0 sqrt(eps_r)) - 1|", eb, 0.0, eb, "abs<1e-3", eb < 1e-3)
check(21, "coax 1-20 GHz: max |Z_pv(f)/Z_pv(10 GHz) - 1| (same mesh)", ez, 0.0, ez, "abs<1e-3", ez < 1e-3)
low = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
lres = [sweep_point(fr) for fr in low]
print("   low-frequency sweep (same mesh): " + "; ".join(
    f"{fr:.0e} Hz: beta err {r[0]:.1e}, Z err {r[1]:.1e}" for fr, r in zip(low, lres)))
f_low = min(fr for i, fr in enumerate(low + band)
            if all(max(r) < 1e-3 for r in (lres + bres)[i:]))
print(f"   INFO lowest frequency from which beta and Z_pv stay within 1e-3: {f_low:.0e} Hz")
RESULTS["coax_sweep"] = dict(freqs=list(map(float, low + band)),
                             beta_err=[float(r[0]) for r in lres + bres],
                             z_err=[float(r[1]) for r in lres + bres], f_lowest_accurate=float(f_low))

# ---------------------------------------------------------------------------
# 4. Mode profile and normalisation (WR42 TE10)
P7 = max(abs(r["P7"] - 1) for r in rows)
check(22, "TE10 power (1/2)Re int E_t x H_t* (7-point rule, all meshes) (W)", rows[-1]["P7"], 1.0, P7,
      "abs<1e-10", P7 < 1e-10)
eN = max(abs(r["N"] - 2) for r in rows)
check(23, "TE10 unconjugated norm int E_t x H_t (all meshes)", rows[-1]["N"].real, 2.0, eN,
      "abs<1e-10", eN < 1e-10)
eA = max(abs(r["amp"] - 1) for r in rows)
check(24, "TE10 modal amplitude (u.e)/N of the mode itself (all meshes)", rows[-1]["amp"].real, 1.0, eA,
      "abs<1e-10", eA < 1e-10)
eV = max(abs(r["V"].imag) / abs(r["V"]) for r in rows)
ok_sign = all(r["V"].real > 0 for r in rows) and eV < 1e-12
check(25, "TE10 phase: Im V / |V| on the integration line, V > 0", eV, 0.0, eV, "abs<1e-12, Re V>0", ok_sign)
o = show_orders("TE10 E_t relative L2 error vs sin(pi x/a)", hs, [r["L2"] for r in rows])
check(26, "TE10 E_t L2 error, observed order (last pair; theory 1)", o[-1], 1.0, abs(o[-1] - 1),
      "order>=0.9", o[-1] >= 0.9)



# ---------------------------------------------------------------------------
# 5. Stronger sub-checks (targets fixed before the first run; see the module docstring)
def lossy_te10():
    ec = 2.2 * (1 - 0.01j)
    bex = np.sqrt(k0**2 * ec - kc(1, 0) ** 2 + 0j)
    bex = bex if bex.imag <= 0 else -bex
    print(f"lossy WR42 TE10, eps_r = {ec:.4f}, 20 GHz: exact beta = {bex:.10f} rad/m", flush=True)
    hh, bh = [], []
    for n in ns:
        ny = max(2, round(n * b / a))
        nodes, tris = rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b, ny + 1))
        md = solve_modes(PortMesh(nodes, tris, eps_r=ec), f, 1, vline=vline)[0]
        hh.append(a / n)
        bh.append(complex(md.beta))
        print(f"   n={n:4d}: beta = {md.beta:.10f}  |beta/beta_ex - 1| = {abs(md.beta / bex - 1):.3e}  "
              f"alpha err {(-md.beta.imag) / (-bex.imag) - 1:+.3e}  Re P = {md.power():.6f}", flush=True)
    bh = np.array(bh)
    err = np.abs(bh / bex - 1)
    show_orders("lossy TE10 beta (complex)", hh, err)
    show_orders("lossy TE10 alpha", hh, (-bh.imag) / (-bex.imag) - 1)
    rel_check(27, "lossy WR42 TE10 complex beta (rad/m)", bh[-1], bex)
    p = ls_order(hh, err)
    check(28, "lossy WR42 TE10 beta, observed order (least squares, n = 20-160)", p, 2.0, abs(p - 2),
          "order>=1.8", p >= 1.8)
    rel_check(29, "lossy WR42 TE10 alpha = -Im beta (Np/m)", -bh[-1].imag, -bex.imag)
    ok = bool(np.all(bh.imag < 0) and np.all(bh.real > 0))
    worst = float(np.max(bh.imag))
    check(30, "lossy WR42 TE10 sign: max Im beta over meshes (< 0), with Re beta > 0 (e^{+jwt}, forward decay)",
          worst, bex.imag, abs(worst - bex.imag), "Im<0 and Re>0 on all meshes", ok)


def lossy_coax():
    ec = 2.1 * (1 - 0.02j)
    fr = 10e9
    k = 2 * np.pi * fr / C0
    Zex = ETA0 * np.log(r2 / r1) / (2 * np.pi * np.sqrt(ec))
    print(f"lossy coax, eps_r = {ec:.4f}, 10 GHz: exact Z0 = {Zex:.10f} Ohm, beta = {k * np.sqrt(ec):.10f}",
          flush=True)
    zs = []
    for h in ch:
        nodes, tris = annulus_mesh(r1, r2, h)
        mesh_ = PortMesh(nodes, tris, eps_r=ec)
        md = solve_modes(mesh_, fr, 1, vline=cline)[0]
        Z = md.impedances(iweight=mesh_.conductor_weight(inner))
        zs.append(complex(Z["Z_pv"]))
        print(f"   h={h*1e3:.4f} mm: beta = {md.beta:.8f} (rel {abs(md.beta / (k * np.sqrt(ec)) - 1):.1e})  "
              f"Z_pv = {Z['Z_pv']:.8f}  Z_pi = {Z['Z_pi']:.8f}  rel err Z_pv {abs(Z['Z_pv'] / Zex - 1):.3e}",
              flush=True)
    show_orders("lossy coax Z_pv (complex)", ch, np.abs(np.array(zs) / Zex - 1))
    rel_check(31, "lossy coax complex Z_pv (Ohm)", zs[-1], Zex)
    da = abs(np.angle(zs[-1]) - np.angle(Zex))
    check(32, "lossy coax arg Z_pv (rad; exact > 0 for e^{+jwt})", np.angle(zs[-1]), np.angle(Zex), da,
          "abs<1e-9", da < 1e-9)


def slab_wr42():
    e1, e2, d = 4.0, 1.0, b / 3
    kx = np.pi / a

    def ksin(q, x):                    # k sin(k x) with k^2 = q (real for q < 0 too)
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
    roots = [brentq(F, grid[i], grid[i + 1], xtol=1e-12 * bmax, rtol=1e-15, maxiter=500) for i in idx]
    bref = max(roots)
    # independent bracket check: F changes sign across bref +- 1e-12 bref
    bracket = np.sign(F(bref * (1 - 1e-12))) != np.sign(F(bref * (1 + 1e-12)))
    print(f"slab-loaded WR42 (eps_1 = 4 for y < b/3), 20 GHz: LSM roots (rad/m) "
          + ", ".join(f"{r:.12f}" for r in roots) + f"; fundamental LSM10 beta = {bref:.12f}, "
          f"sign change across +-1e-12 relative: {bracket}", flush=True)
    RESULTS["slab_lsm_roots"] = [float(r) for r in roots]
    hh, bh = [], []
    for j in range(4):
        n, ny = 22 * 2**j, 9 * 2**j
        nodes, tris = rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b, ny + 1))
        cy = nodes[tris][:, :, 1].mean(axis=1)
        md = solve_modes(PortMesh(nodes, tris, eps_r=np.where(cy < d, e1, e2)), f, 1, vline=vline)[0]
        hh.append(a / n)
        bh.append(md.beta.real)
        print(f"   n x ny = {n} x {ny}: beta = {md.beta.real:.10f}  rel err {md.beta.real / bref - 1:+.3e}",
              flush=True)
    err = np.array(bh) / bref - 1
    show_orders("slab-loaded LSM10 beta", hh, err)
    rel_check(33, "slab-loaded WR42 LSM10 beta (rad/m)", bh[-1], bref)
    p = ls_order(hh, err)
    check(34, "slab-loaded WR42 LSM10 beta, observed order (least squares)", p, 2.0, abs(p - 2), "order>=1.8",
          p >= 1.8)


def orthogonality():
    n = 40
    nodes, tris = rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b, round(n * b / a) + 1))
    mesh_ = PortMesh(nodes, tris)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # TE20 has no voltage on the centre line
        m1, m2 = solve_modes(mesh_, 30e9, 2, vline=vline)
    k30 = 2 * np.pi * 30e9 / C0
    print(f"WR42 at 30 GHz, n = {n}: beta = {m1.beta:.6f}, {m2.beta:.6f} "
          f"(exact TE10 {np.sqrt(k30**2 - kc(1, 0)**2):.6f}, TE20 {np.sqrt(k30**2 - kc(2, 0)**2):.6f})", flush=True)
    o12 = abs(m1.u_vector() @ m2.e) / abs(m1.cross_norm())
    o21 = abs(m2.u_vector() @ m1.e) / abs(m2.cross_norm())
    print(f"   (u1 . e2)/N1 = {o12:.3e}, (u2 . e1)/N2 = {o21:.3e}", flush=True)
    o = max(o12, o21)
    check(35, "WR42 30 GHz TE10/TE20 unconjugated orthogonality max|int e_m x h_n|/|N_m|", o, 0.0, o,
          "abs<1e-10", o < 1e-10)
    c1, c2 = 0.3, 0.7 - 0.2j
    x = c1 * m1.e + c2 * m2.e
    r1_, r2_ = m1.amplitude(x), m2.amplitude(x)
    print(f"   mixed field amplitudes: {r1_:.12f} (0.3), {r2_:.12f} (0.7-0.2j)", flush=True)
    ea = max(abs(r1_ - c1), abs(r2_ - c2))
    check(36, "WR42 30 GHz amplitudes of 0.3 e_1 + (0.7-0.2j) e_2 (max abs error)", ea, 0.0, ea, "abs<1e-10",
          ea < 1e-10)


lossy_te10()
lossy_coax()
slab_wr42()
orthogonality()

# ---------------------------------------------------------------------------
# figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib.ticker

S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
m, ms_ = rows[1]["mode"], rows[1]["mesh"]
tc = np.arange(len(ms_.tris))
lc = np.full((len(tc), 3), 1 / 3)
Ec = m.E_t(tc, lc).real
tri = mtri.Triangulation(ms_.nodes[:, 0] * 1e3, ms_.nodes[:, 1] * 1e3, ms_.tris)
pc = ax[0, 0].tripcolor(tri, facecolors=np.hypot(*Ec.T), cmap="Blues", shading="flat")
sel = tc[::7]
ax[0, 0].quiver(ms_.centroids[sel, 0] * 1e3, ms_.centroids[sel, 1] * 1e3, Ec[sel, 0], Ec[sel, 1],
                color="#333333", width=0.003)
ax[0, 0].plot([a / 2 * 1e3] * 2, [0, b * 1e3], color=S[1], lw=2, label="integration line")
ax[0, 0].set_xlim(0, a * 1e3); ax[0, 0].set_ylim(0, b * 1e3)
ax[0, 0].set_aspect("equal"); ax[0, 0].legend(loc="upper right", fontsize=8)
ax[0, 0].set_title("WR42 TE10, 20 GHz: |E_t| (V/m) at 1 W, n = 40", fontsize=10)
ax[0, 0].set_xlabel("x (mm)"); ax[0, 0].set_ylabel("y (mm)")
fig.colorbar(pc, ax=ax[0, 0], shrink=0.6)
m, ms_ = crow[0]["mode"], crow[0]["mesh"]
tc = np.arange(len(ms_.tris))
Ec = m.E_t(tc, np.full((len(tc), 3), 1 / 3)).real
tri = mtri.Triangulation(ms_.nodes[:, 0] * 1e3, ms_.nodes[:, 1] * 1e3, ms_.tris)
pc = ax[0, 1].tripcolor(tri, facecolors=np.hypot(*Ec.T), cmap="Blues", shading="flat")
ax[0, 1].triplot(tri, color="white", lw=0.2)
ax[0, 1].plot([r1 * 1e3, r2 * 1e3], [0, 0], color=S[1], lw=2, label="integration line")
ax[0, 1].set_aspect("equal"); ax[0, 1].legend(loc="upper right", fontsize=8)
ax[0, 1].set_title("coax TEM: |E_t| (V/m) at 1 W, h = 0.1 mm mesh", fontsize=10)
ax[0, 1].set_xlabel("x (mm)"); ax[0, 1].set_ylabel("y (mm)")
fig.colorbar(pc, ax=ax[0, 1], shrink=0.6)
conv = [("WR42 TE10 k_c", np.array(hs) / a, [r["kc10"] / kc(1, 0) - 1 for r in rows]),
        ("WR42 TE10 Z_pv", np.array(hs) / a, [r["Zpv"] / Zpv_ex - 1 for r in rows]),
        ("WR42 TE10 Z_pi", np.array(hs) / a, [r["Zpi"] / Zpi_ex - 1 for r in rows]),
        ("coax Z0 (Z_pv = Z_pi)", np.array(ch) / r2, [r["Zpv"] / Z0 - 1 for r in crow]),
        ("WR42 TE10 E_t, L2", np.array(hs) / a, [r["L2"] for r in rows])]
for (lab, hh, ee), col in zip(conv, S):
    ax[1, 0].loglog(hh, np.abs(ee), "o-", color=col, lw=2, ms=6, label=lab)
hh = np.array(hs) / a
ax[1, 0].loglog(hh, 0.5 * hh**2, "--", color="#9c9c9c", lw=1)
ax[1, 0].text(hh[1], 0.5 * hh[1] ** 2 * 0.4, "h^2", color="#666666", fontsize=8)
ax[1, 0].axhline(1e-3, color="#9c9c9c", lw=1, ls=":")
ax[1, 0].set_xlabel("h / (guide size)"); ax[1, 0].set_ylabel("relative error")
ax[1, 0].set_title("convergence under refinement", fontsize=10)
ax[1, 0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1, 0].legend(fontsize=8, loc="lower right"); ax[1, 0].grid(alpha=0.3, which="both", lw=0.5)
fr = np.array(low + band)
be = np.array([r[0] for r in lres + bres])
fin = np.isfinite(be)
ax[1, 1].loglog(fr[fin], np.maximum(be[fin], 1e-16), "o-", color=S[0], lw=2, ms=6,
                label="|beta / (k0 sqrt(eps_r)) - 1|")
ax[1, 1].axvspan(1e9, 20e9, color=S[2], alpha=0.12, label="1-20 GHz band")
ax[1, 1].axhline(1e-3, color="#9c9c9c", lw=1, ls=":")
for x in fr[~fin]:
    ax[1, 1].axvline(x, color=S[1], lw=1, ls="--")
ax[1, 1].set_xlabel("frequency (Hz)"); ax[1, 1].set_ylabel("relative error")
ax[1, 1].set_title("coax TEM at low frequency (h = 0.05 mm); dashed: no mode found", fontsize=10)
ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3, which="both", lw=0.5)
fig.tight_layout()
fig.savefig("figures/m2_port_modes.png", dpi=150)

with open("out/check_05.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1, default=lambda x: x.real if isinstance(x, complex) else str(x))
kinds = [v["kind"] for k, v in RESULTS.items() if k.startswith("05.")]
print(f"SUMMARY check 05: {len(kinds)} sub-checks, {kinds.count('independent')} independent verifications, "
      f"{kinds.count('consistency')} consistency checks")
print("FAILED: " + ", ".join(map(str, FAILED)) if FAILED else "all check 05 sub-checks PASS")
sys.exit(1 if FAILED else 0)
