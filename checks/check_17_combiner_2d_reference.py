r"""Check 17: near-exact 2D reference for the 20 GHz WR42 combiner (H-plane reduction, sifem.hplane2d).

The combiner is an H-plane device: its 3D field is E_z(x, y) z_hat, solution of the 2D Helmholtz
equation in the outline (derivation in sifem/hplane2d.py). P2 and P3 Lagrange FEM on corner-graded
meshes with exact modal (DtN) ports gives S to ~1e-7, i.e. a reference against which the 3D FEM
(check 12) and the HFSS tutorial numbers can be judged sharply.

Port numbering: Ansys tutorial (port 1 x = -944 mil, y < 0; 3 its mirror; 2 x = 1562 mil, y < 0; 4
its mirror). Phase reference: TE10 with E_z > 0 at each port face, e^{+jwt}.

Targets (fixed before the first run; never loosened):
  17.1  straight PEC WR42, L = 20 mm, 20 GHz, M = 1: |S21 - exp(-j beta L)| and |S11|.
        P2 at h = 0.25 mm: both < 1e-5, observed order (h = 1, 0.5, 0.25 mm, LSQ) >= 3 (theory 4)
  17.2  same, P3 at h = 0.25 mm: both < 1e-7, observed order >= 5 (theory 6)
  17.3  combiner, PEC, P2 h = 0.5 mm, M = 10, 20 GHz: max|S^H S - I| < 1e-12 and max|S - S^T| < 1e-12
  17.4  thick symmetric iris (aperture a/2, t = 1 mm, ports 3 mm away so evanescent modes reach them),
        20 GHz: FEM (P3, h = 0.25 mm, M = 10) against our mode matching extrapolated in N:
        |dS11|, |dS21| < 1e-4 (M = 1 printed for comparison, no target)
  17.5  lossy straight WR42 (aluminium, Leontovich floor + side walls, half height 85 mil): attenuation
        of the 2D model vs Pozar's TE10 formula: rel. diff < 1e-3; FEM P2 h = 0.25 mm S21 against
        exp(-j beta_lossy L): < 1e-5 and |S11| < 1e-5
  17.6  converged PEC reference (M = 10), crossing |S12| = |S14|: uncertainty < 1 MHz
        (uncertainty = max(Richardson bound of P3, |P3 extrapolated - P2 extrapolated|))
  17.7  phase(S12) - phase(S14) at the crossing: positive, |dev from +90| < 5 deg
  17.8  |S11| and |S22| minima (PEC): frequency uncertainty < 1 MHz each (if interior to 18.9-21 GHz)
  17.9  3D (check 12) error against the 2D PEC reference decreases monotonically with h (4 levels)
  17.10 lossy reference: crossing uncertainty < 1 MHz; reciprocity max|S - S^T| < 1e-12; passivity
        (largest singular value of S <= 1)
Reported without pass/fail: M = 1 vs M = 10 (port truncation); a wide scan 15-26 GHz locating the
|S22| minimum; 2D P1 and P2 on ungraded meshes at the 3D mesh sizes (P1 for a z-invariant E_z is what
lowest-order Nedelec elements reduce to: it shows the size of a low-order solver's error); HFSS differences (with HFSS's own
uncertainty implied by Max Delta S = 0.005 and the 10 MHz sweep step), 3D observed order.

Run: MEM=3000M sh tools/remote.sh python checks/check_17_combiner_2d_reference.py
(CHECK17_SMOKE=1: coarse levels only, to test the script.)
"""
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.constants import c as C0
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

from sifem import hplane2d as hp

SMOKE = os.environ.get("CHECK17_SMOKE") == "1"
T0 = time.perf_counter()
RESULTS, FAILED = {}, []
MM = 1e-3
LOSSY = dict(sigma=hp.SIGMA_AL, height=hp.HEIGHT)
HFSS = dict(f_cross=19.94e9, dB_cross=-3.09, f_s11min=20.04e9, step=10e6, max_delta_s=0.005)
# check 12 (3D, PEC, h nominal) from out/check_12.json of 15 Dec (note numbering; crossing and phase
# difference are invariant under the renumbering by mirror symmetry + reciprocity)
D3 = dict(h=[1.131e-3, 0.8e-3, 0.566e-3, 0.4e-3],
          f_cross=[19968576065.39, 19953373612.30, 19946139601.41, 19929203461.92],
          dB_cross=[-3.0620579, -3.0594668, -3.0573360, -3.0556043],
          dphi=[89.4589, 89.9237, 89.7496, 89.7796])
F_LO, F_HI = 18.9e9, 21.0e9
BAND = (19.5e9, 20.4e9)


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 17.{key}  {quantity}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"17.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def lsq_order(h, e):
    h, e = np.asarray(h), np.abs(np.asarray(e))
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def db(x):
    return 20 * np.log10(np.abs(x))


# ------------------------------------------------------------------ 17.1, 17.2: straight guide
a = hp.WR42_A
f0 = 20e9
k0 = 2 * np.pi * f0 / C0
beta = np.sqrt(k0 ** 2 - (np.pi / a) ** 2)
L = 20 * MM
poly, ports = hp.straight_polygon(a, L)
HS = [1.0 * MM, 0.5 * MM, 0.25 * MM]
straight = {}
for p, tol, omin in [(2, 1e-5, 3.0), (3, 1e-7, 5.0)]:
    e21, e11 = [], []
    for h in HS:
        S = hp.HPlane(poly, ports, h, p=p, nmodes=1).solve(f0)
        e21.append(abs(S[1, 0] - np.exp(-1j * beta * L)))
        e11.append(abs(S[0, 0]))
        print(f"  straight P{p} h={h/MM:.3f} mm: |S21-exp(-j beta L)|={e21[-1]:.3e} |S11|={e11[-1]:.3e} "
              f"phase(S21)={np.degrees(np.angle(S[1,0])):.6f} exact={np.degrees(np.angle(np.exp(-1j*beta*L))):.6f}",
              flush=True)
    o21 = lsq_order(HS, e21)
    straight[p] = dict(h=HS, e21=e21, e11=e11, order21=o21)
    check(p - 1, f"straight WR42 P{p}: |S21-exp(-j beta L)|, |S11| at h=0.25 mm; order of S21 error",
          f"{e21[-1]:.3e}, {e11[-1]:.3e}; order {o21:.2f}", "0", max(e21[-1], e11[-1]),
          f"<{tol:g} each, order >= {omin}", e21[-1] < tol and e11[-1] < tol and o21 >= omin)

# ------------------------------------------------------------------ 17.3: unitarity, reciprocity
OUT = hp.combiner_outline()
PSIDES = hp.combiner_port_segments(OUT)
pr = hp.HPlane(OUT, PSIDES, 0.5 * MM, p=2, nmodes=10)
S = pr.solve(f0)
eu, es = np.abs(S.conj().T @ S - np.eye(4)).max(), np.abs(S - S.T).max()
check(3, "combiner PEC P2 h=0.5 mm M=10 at 20 GHz: max|S^H S - I|, max|S - S^T|", f"{eu:.2e}, {es:.2e}",
      "0", max(eu, es), "<1e-12", max(eu, es) < 1e-12)

# ------------------------------------------------------------------ 17.4: iris vs mode matching
d_ap, t_ir, L_ir = a / 2, 1.0 * MM, 3.0 * MM
NS = [100, 200, 400, 800, 1600] if not SMOKE else [50, 100, 200]
mm = [hp.iris_mode_matching(a, d_ap, t_ir, f0, N) for N in NS]
s11 = np.array([m[0] for m in mm])
s21 = np.array([m[1] for m in mm])
for N, x, y in zip(NS, s11, s21):
    print(f"  mode matching N={N}: S11={x:.9f} S21={y:.9f}", flush=True)
def extrap_N(v):
    d1, d2 = v[-2] - v[-3], v[-1] - v[-2]
    q = abs(d1) / abs(d2)
    pN = np.log2(q)
    ve = v[-1] + d2 / (2 ** pN - 1)
    return ve, pN, abs(ve - v[-1])
s11_mm, p11, u11 = extrap_N(s11)
s21_mm, p21, u21 = extrap_N(s21)
print(f"  mode matching extrapolated: S11={s11_mm:.9f} (order in N {p11:.2f}, +-{u11:.1e}), "
      f"S21={s21_mm:.9f} (order {p21:.2f}, +-{u21:.1e})", flush=True)
ipoly, iports = hp.iris_polygon(a, d_ap, t_ir, L_ir)
iris = {}
for M in (1, 10):
    for p, h in ([(3, 0.25 * MM)] if M == 1 else [(2, 0.25 * MM), (3, 0.5 * MM), (3, 0.25 * MM)]):
        Si = hp.HPlane(ipoly, iports, h, p=p, nmodes=M).solve(f0)
        ph = np.exp(2j * beta * L_ir)
        d11, d21 = abs(Si[0, 0] * ph - s11_mm), abs(Si[1, 0] * ph - s21_mm)
        iris[(M, p, h)] = (d11, d21)
        print(f"  iris FEM P{p} h={h/MM:.3f} mm M={M}: S11={Si[0,0]*ph:.9f} S21={Si[1,0]*ph:.9f} "
              f"|dS11|={d11:.2e} |dS21|={d21:.2e}", flush=True)
d11, d21 = iris[(10, 3, 0.25 * MM)]
check(4, "iris (a/2, t=1 mm) P3 h=0.25 mm M=10 vs mode matching: |dS11|, |dS21| (M=1: "
      f"{iris[(1, 3, 0.25*MM)][0]:.1e}, {iris[(1, 3, 0.25*MM)][1]:.1e}; MM unc. {max(u11, u21):.1e})",
      f"{d11:.2e}, {d21:.2e}", f"MM S11={s11_mm:.6f}", max(d11, d21), "<1e-4", max(d11, d21) < 1e-4)

# ------------------------------------------------------------------ 17.5: lossy straight guide
kap2, pz = hp.floor_wavenumber(f0, LOSSY["sigma"], LOSSY["height"])
Q = kap2 * hp.ETA0 / (k0 * hp.surface_impedance(f0, LOSSY["sigma"]))
t1 = hp.transverse_modes(a, 1, Q)[0][0]
beta_l = hp.branch(kap2 - t1 ** 2)
alpha_model = -beta_l.imag
alpha_pozar = hp.pozar_alpha_te10(f0, a, 2 * LOSSY["height"], LOSSY["sigma"])
ea = abs(alpha_model / alpha_pozar - 1)
Sl = hp.HPlane(poly, ports, 0.25 * MM, p=2, nmodes=1, walls=LOSSY).solve(f0)
el21, el11 = abs(Sl[1, 0] - np.exp(-1j * beta_l * L)), abs(Sl[0, 0])
print(f"  lossy WR42 at 20 GHz: Z_s={hp.surface_impedance(f0, LOSSY['sigma']):.5f} ohm, p_z={pz:.4f} 1/m, "
      f"Q={Q:.4e} 1/m, alpha model={alpha_model:.6f} Np/m ({8.686*alpha_model:.5f} dB/m), "
      f"Pozar={alpha_pozar:.6f}; Re(beta) shift={beta_l.real-beta:.5f} rad/m", flush=True)
check(5, "lossy WR42: alpha (2D model vs Pozar, rel.); FEM P2 h=0.25 |S21-exp(-j beta L)|, |S11|",
      f"{ea:.2e}; {el21:.2e}, {el11:.2e}", f"Pozar {alpha_pozar:.5f} Np/m", ea,
      "<1e-3; <1e-5, <1e-5", ea < 1e-3 and el21 < 1e-5 and el11 < 1e-5)


# ------------------------------------------------------------------ combiner analysis per level
def cspline(F, S):
    re = CubicSpline(F, S.real, axis=0)
    im = CubicSpline(F, S.imag, axis=0)
    return lambda f: re(f) + 1j * im(f)


def analyse(pr, label):
    """Sweep + direct-solve refinement: crossing |S12| = |S14|, minima of |S11| and |S22|."""
    t0 = time.perf_counter()
    F = np.round(np.arange(F_LO, F_HI + 1, 100e6))
    Ss = np.array([pr.solve(f) for f in F])
    sp_ = cspline(F, Ss)
    nsolve = len(F)
    q = dict(ndof=int(pr.ndof), ntri=int(len(pr.mesh.tris)))
    # crossing: spline root nearest 19.95 GHz in the band, then secant on direct solves
    fg = np.linspace(*BAND, 2001)
    g = db(sp_(fg)[:, 0, 1]) - db(sp_(fg)[:, 0, 3])
    roots = [brentq(lambda f: db(sp_(f)[0, 1]) - db(sp_(f)[0, 3]), fg[i], fg[i + 1])
             for i in np.nonzero(np.sign(g[:-1]) != np.sign(g[1:]))[0]]
    q["n_cross"] = len(roots)
    fc = min(roots, key=lambda r: abs(r - 19.95e9))
    def gfun(f):
        S_ = pr.solve(f)
        return db(S_[0, 1]) - db(S_[0, 3]), S_
    fa, fb = fc - 2e6, fc + 2e6
    ga, _ = gfun(fa)
    gb, _ = gfun(fb)
    nsolve += 2
    for _ in range(12):
        fn = fb - gb * (fb - fa) / (gb - ga)
        fa, ga = fb, gb
        fb = fn
        gb, Sc = gfun(fb)
        nsolve += 1
        if abs(fb - fa) < 1e3:
            break
    q["f_cross"] = fb
    q["f_cross_spline"] = fc
    q["dB_cross"] = 0.5 * (db(Sc[0, 1]) + db(Sc[0, 3]))
    q["dphi_cross"] = float(np.degrees(np.angle(Sc[0, 1] / Sc[0, 3])))
    q["S_cross"] = Sc
    # slopes of |S12|, |S14| in dB per MHz at the crossing (central difference of direct solves)
    Sp, Sm = pr.solve(fb + 5e6), pr.solve(fb - 5e6)
    nsolve += 2
    q["slope12"] = (db(Sp[0, 1]) - db(Sm[0, 1])) / 10.0
    q["slope14"] = (db(Sp[0, 3]) - db(Sm[0, 3])) / 10.0
    # minima of |S11| (x = -944 end) and |S22| (x = 1562 end)
    fd = np.linspace(F_LO, F_HI, 4001)
    for key, (i, j) in (("s11", (0, 0)), ("s22", (1, 1))):
        v = np.abs(sp_(fd)[:, i, j])
        k = int(np.argmin(v))
        interior = 0 < k < len(fd) - 1
        fm = fd[k]
        resid = np.nan
        if interior:
            for _ in range(4):
                off = np.arange(-30e6, 30.1e6, 10e6)
                Sv = np.array([pr.solve(fm + o)[i, j] for o in off])
                nsolve += len(off)
                x = off / 30e6
                Vm = np.vander(x, 5, increasing=True)
                cf = np.linalg.lstsq(Vm, Sv, rcond=None)[0]
                resid = float(np.abs(Vm @ cf - Sv).max())
                poly_ = lambda xx: np.vander(np.atleast_1d(xx), 5, increasing=True) @ cf
                xs = np.linspace(-1, 1, 4001)
                k2 = int(np.argmin(np.abs(poly_(xs))))
                r = minimize_scalar(lambda xx: float(np.abs(poly_(xx)[0]) ** 2),
                                    bounds=(xs[max(k2 - 1, 0)], xs[min(k2 + 1, 4000)]), method="bounded",
                                    options=dict(xatol=1e-9))
                fnew = fm + r.x * 30e6
                val = float(np.abs(poly_(r.x)[0]))
                deriv = abs(np.polynomial.polynomial.polyval(r.x, cf[1:] * np.arange(1, 5))) / 30e6
                moved = abs(fnew - fm)
                fm = fnew
                if moved < 5e6:
                    break
            q[f"f_{key}min"] = fm
            q[f"{key}min_dB"] = db(val)
            q[f"{key}_dSdf"] = float(deriv)          # |dS_ii/df| at the minimum (1/Hz)
        else:
            q[f"f_{key}min"] = fm
            q[f"{key}min_dB"] = float(db(v[k]))
            q[f"{key}_dSdf"] = np.nan
        q[f"{key}_interior"] = bool(interior)
        q[f"{key}_fit_resid"] = resid
    S20 = Ss[np.argmin(np.abs(F - 20e9))]
    q["S20"] = S20
    q["nsolve"] = nsolve
    q["time"] = time.perf_counter() - t0
    print(f"  [{label}] ndof={q['ndof']} f_cross={q['f_cross']/1e9:.7f} GHz ({q['dB_cross']:.5f} dB, "
          f"dphi={q['dphi_cross']:.4f} deg, {q['n_cross']} root(s)); |S11| min {q['f_s11min']/1e9:.6f} GHz "
          f"({q['s11min_dB']:.2f} dB, interior {q['s11_interior']}); |S22| min {q['f_s22min']/1e9:.6f} GHz "
          f"({q['s22min_dB']:.2f} dB, interior {q['s22_interior']}); |S12|,|S14| at 20 GHz "
          f"{abs(S20[0,1]):.7f}, {abs(S20[0,3]):.7f}; {nsolve} solves, {q['time']:.0f} s", flush=True)
    return q


QUANT = ["f_cross", "dB_cross", "dphi_cross", "f_s11min", "s11min_dB", "f_s22min", "s22min_dB"]


def richardson(hs, vals, p_theory):
    """Extrapolation from the three finest levels with the observed order (if within [1, 2 p_theory])
    else the theoretical one; bound = 1.25 |Q3 - Q2| / (r^p - 1), at least |Q_ext - Q3|."""
    h = np.asarray(hs[-3:])
    v = np.asarray(vals[-3:], float)
    r = np.sqrt(h[0] / h[2])
    d1, d2 = v[1] - v[0], v[2] - v[1]
    pobs = np.log(abs(d1) / abs(d2)) / np.log(r) if d1 * d2 > 0 and d2 != 0 else np.nan
    puse = pobs if (np.isfinite(pobs) and 1.0 <= pobs <= 2 * p_theory) else p_theory
    ext = v[2] + d2 / (r ** puse - 1)
    bound = max(1.25 * abs(d2) / (r ** puse - 1), abs(ext - v[2]))
    return dict(values=[float(x) for x in vals], h=[float(x) for x in hs], order=float(pobs),
                order_used=float(puse), extrapolated=float(ext), bound=float(bound))


def study(levels, walls, M, tag):
    out = {}
    for p, hs in levels.items():
        qs = []
        for h in hs:
            prb = hp.HPlane(OUT, PSIDES, h, p=p, nmodes=M, walls=walls)
            qs.append(analyse(prb, f"{tag} P{p} h={h/MM:.3f} mm M={M}"))
            del prb
        conv = {k: richardson(hs, [q[k] for q in qs], 2 * p) for k in QUANT}
        out[p] = dict(levels=qs, conv=conv, h=hs)
        print(f"  [{tag} P{p}] convergence table:", flush=True)
        for k in QUANT:
            c = conv[k]
            sc = 1e-9 if k.startswith("f_") else 1.0
            diffs = np.diff(c["values"])
            print(f"    {k:11s} " + "  ".join(f"{x*sc:.8f}" for x in c["values"])
                  + f" | changes " + " ".join(f"{x*sc:+.2e}" for x in diffs)
                  + f" | order {c['order']:.2f} (used {c['order_used']:.2f}) ext {c['extrapolated']*sc:.8f}"
                  f" +- {c['bound']*sc:.1e}", flush=True)
    return out


def combine(res, key):
    """Reference value and uncertainty from the P2 and P3 studies."""
    c3, c2 = res[3]["conv"][key], res[2]["conv"][key] if 2 in res else None
    u = c3["bound"]
    if c2 is not None:
        u = max(u, abs(c3["extrapolated"] - c2["extrapolated"]))
    return c3["extrapolated"], u


if SMOKE:
    LEV_PEC = {2: [1.0 * MM, 0.707 * MM, 0.5 * MM], 3: [1.0 * MM, 0.707 * MM, 0.5 * MM]}
    LEV_LOSSY = {3: [1.0 * MM, 0.707 * MM, 0.5 * MM]}
else:
    LEV_PEC = {2: [1.0 * MM, 0.707 * MM, 0.5 * MM, 0.354 * MM, 0.25 * MM, 0.177 * MM],
               3: [1.0 * MM, 0.707 * MM, 0.5 * MM, 0.354 * MM, 0.25 * MM]}
    LEV_LOSSY = {3: [0.707 * MM, 0.5 * MM, 0.354 * MM, 0.25 * MM]}

print("PEC reference (M = 10)", flush=True)
PEC = study(LEV_PEC, None, 10, "PEC")
print("PEC, M = 1 (single-mode ports like the 3D waveports), P3 two finest levels", flush=True)
M1 = {}
for h in LEV_PEC[3][-2:]:
    M1[h] = analyse(hp.HPlane(OUT, PSIDES, h, p=3, nmodes=1), f"PEC P3 h={h/MM:.3f} mm M=1")
print("Lossy reference (aluminium floor + side walls, M = 10)", flush=True)
LOS = study(LEV_LOSSY, LOSSY, 10, "lossy")

ref = {k: combine(PEC, k) for k in QUANT}
refl = {k: combine(LOS, k) for k in QUANT}
fin = PEC[3]["levels"][-1]
finl = LOS[3]["levels"][-1]
s12, s14 = fin["slope12"], fin["slope14"]

print(f"PEC reference: f_cross = {ref['f_cross'][0]/1e9:.7f} +- {ref['f_cross'][1]/1e6:.3f} MHz; "
      f"level {ref['dB_cross'][0]:.6f} +- {ref['dB_cross'][1]:.1e} dB; dphi {ref['dphi_cross'][0]:.4f} "
      f"+- {ref['dphi_cross'][1]:.1e} deg; |S11| min {ref['f_s11min'][0]/1e9:.6f} +- "
      f"{ref['f_s11min'][1]/1e6:.3f} MHz ({ref['s11min_dB'][0]:.2f} dB, interior {fin['s11_interior']}); "
      f"|S22| min {ref['f_s22min'][0]/1e9:.6f} +- {ref['f_s22min'][1]/1e6:.3f} MHz "
      f"({ref['s22min_dB'][0]:.2f} dB); slopes d|S12|/df={s12*100:.4f}, d|S14|/df={s14*100:.4f} dB/100 MHz",
      flush=True)
check(6, "PEC crossing |S12|=|S14| frequency (GHz) and its uncertainty",
      f"{ref['f_cross'][0]/1e9:.7f} +- {ref['f_cross'][1]/1e6:.4f} MHz",
      "P3 Richardson; P2 ext " + f"{PEC[2]['conv']['f_cross']['extrapolated']/1e9:.7f}",
      ref["f_cross"][1] / ref["f_cross"][0], "unc < 1 MHz", ref["f_cross"][1] < 1e6)
dphi = ref["dphi_cross"][0]
check(7, "PEC phase(S12)-phase(S14) at the crossing (deg)", f"{dphi:.4f}", "+90", abs(dphi - 90),
      "positive and |dev| < 5", 0 < dphi and abs(dphi - 90) < 5)
# documented target: < 1 MHz for each minimum that is interior to 18.9-21 GHz (|S11| must be: HFSS has it)
ok8 = fin["s11_interior"] and ref["f_s11min"][1] < 1e6 and \
    (not fin["s22_interior"] or ref["f_s22min"][1] < 1e6)
check(8, "PEC |S11|, |S22| minimum frequencies (GHz) and uncertainties",
      f"{ref['f_s11min'][0]/1e9:.6f} +- {ref['f_s11min'][1]/1e6:.3f} MHz, "
      f"{ref['f_s22min'][0]/1e9:.6f} +- {ref['f_s22min'][1]/1e6:.3f} MHz (interior: {fin['s11_interior']}, "
      f"{fin['s22_interior']})", "-",
      max(ref['f_s11min'][1], ref['f_s22min'][1]) / 20e9,
      "unc < 1 MHz each minimum interior to 18.9-21 GHz; |S11| interior", ok8)
# where is the |S22| minimum? wide scan, P3 h = 0.5 mm, M = 10 (diagnostic)
_pw = hp.HPlane(OUT, PSIDES, 0.5 * MM, p=3, nmodes=10)
FW = np.linspace(15e9, 26e9, 45 if not SMOKE else 12)
SW = np.array([_pw.solve(f) for f in FW])
kw = int(np.argmin(np.abs(SW[:, 1, 1])))
print("  wide scan 15-26 GHz (P3 h=0.5 mm): |S22| dB " + " ".join(f"{f/1e9:.2f}:{db(x):.1f}" for f, x in
      zip(FW, SW[:, 1, 1])) + f"; smallest at {FW[kw]/1e9:.2f} GHz ({db(SW[kw,1,1]):.2f} dB)", flush=True)
print("  wide scan: |S11| dB " + " ".join(f"{f/1e9:.2f}:{db(x):.1f}" for f, x in zip(FW, SW[:, 0, 0])), flush=True)
WIDE = dict(f=FW, S11=SW[:, 0, 0], S22=SW[:, 1, 1])
del _pw

# port truncation M = 1 vs M = 10 (same meshes)
trunc = {}
for h, q1 in M1.items():
    q10 = PEC[3]["levels"][LEV_PEC[3].index(h)]
    trunc[h] = {k: q1[k] - q10[k] for k in QUANT}
    print(f"  M=1 minus M=10 (P3 h={h/MM:.3f} mm): df_cross={trunc[h]['f_cross']/1e6:+.4f} MHz "
          f"({trunc[h]['f_cross']/1e6*s12:+.5f} dB on |S12|), d level={trunc[h]['dB_cross']:+.2e} dB, "
          f"d dphi={trunc[h]['dphi_cross']:+.2e} deg, df_s11min={trunc[h]['f_s11min']/1e6:+.3f} MHz, "
          f"df_s22min={trunc[h]['f_s22min']/1e6:+.3f} MHz", flush=True)

# ------------------------------------------------------------------ 3D comparison
d3 = dict(D3)
src = "defaults (out/check_12.json of 15 Dec)"
try:
    j12 = json.load(open("out/check_12.json"))
    lv = j12["levels"]
    d3 = dict(h=[l["h"] for l in lv], f_cross=[l["q"]["f_cross"] for l in lv],
              dB_cross=[l["q"]["dB_cross"] for l in lv], dphi=[l["q"]["dphi_cross"] for l in lv])
    src = "out/check_12.json"
except Exception:
    pass
fr = ref["f_cross"][0]
e3 = np.array(d3["f_cross"]) - fr
print(f"3D (check 12, {src}) against the 2D PEC reference {fr/1e9:.7f} GHz:", flush=True)
for h, f3, e, lvl, ph in zip(d3["h"], d3["f_cross"], e3, d3["dB_cross"], d3["dphi"]):
    print(f"  h={h/MM:.3f} mm: f_cross={f3/1e9:.5f} GHz  diff={e/1e6:+8.2f} MHz ({e/fr:+.2e} rel., "
          f"{e/1e6*s12:+.4f} dB on |S12|, {e/1e6*s14:+.4f} dB on |S14|)  level {lvl:.4f} dB "
          f"(diff {lvl-ref['dB_cross'][0]:+.4f})  dphi {ph:.3f} (diff {ph-dphi:+.3f})", flush=True)
ae = np.abs(e3)
mono = bool(np.all(np.diff(ae) < 0))
o3 = lsq_order(d3["h"], ae) if np.all(ae > 0) else np.nan
o3c = lsq_order(d3["h"][:3], ae[:3])
pair = [np.log(ae[i] / ae[i + 1]) / np.log(d3["h"][i] / d3["h"][i + 1]) for i in range(len(ae) - 1)]
el3 = np.array(d3["dB_cross"]) - ref["dB_cross"][0]
ol3 = lsq_order(d3["h"], np.abs(el3))
print(f"  3D observed order of f_cross error: LSQ all levels {o3:.2f}, three coarsest {o3c:.2f}, pairwise "
      + ", ".join(f"{x:.2f}" for x in pair) + f"; of the level error: LSQ {ol3:.2f}", flush=True)
# Diagnostic: 2D P1 and P2 on UNGRADED meshes (no corner refinement) at the 3D mesh sizes and below.
# P1 for E_z is what the lowest-order Nedelec space reduces to for a z-invariant E_z field on vertical
# edges, so this isolates the discretisation (dispersion + corner) error of a low-order solver.
UNGR = {}
for p, hs in ((1, [1.131e-3, 0.8e-3, 0.566e-3, 0.4e-3, 0.283e-3, 0.2e-3, 0.141e-3]),
              (2, [1.131e-3, 0.8e-3, 0.566e-3, 0.4e-3])):
    if SMOKE:
        hs = hs[:3]
    UNGR[p] = dict(h=hs, f_cross=[], dB_cross=[], dphi=[])
    for h in hs:
        prb = hp.HPlane(OUT, PSIDES, h, p=p, nmodes=1, R=1e-12)
        qq = analyse(prb, f"PEC P{p} UNGRADED h={h/MM:.3f} mm M=1")
        UNGR[p]["f_cross"].append(qq["f_cross"])
        UNGR[p]["dB_cross"].append(qq["dB_cross"])
        UNGR[p]["dphi"].append(qq["dphi_cross"])
    eu_ = np.array(UNGR[p]["f_cross"]) - fr
    UNGR[p]["order"] = lsq_order(hs[-3:], eu_[-3:]) if np.all(eu_[-3:] != 0) else np.nan
    print(f"  ungraded P{p}: f_cross - ref (MHz) " + ", ".join(f"h={h/MM:.3f}: {e/1e6:+.2f}" for h, e in
          zip(hs, eu_)) + f"; observed order (3 finest) {UNGR[p]['order']:.2f}", flush=True)
check(9, "3D f_cross error vs 2D reference decreases monotonically with h (MHz)",
      ", ".join(f"{x/1e6:+.2f}" for x in e3), f"{fr/1e9:.7f} GHz", ae[-1] / fr, "monotone decrease", mono)

# ------------------------------------------------------------------ lossy reference and HFSS
Sx = finl["S_cross"]
recip = float(np.abs(Sx - Sx.T).max())
smax = float(np.linalg.svd(Sx, compute_uv=False).max())
check(10, "lossy crossing frequency uncertainty; reciprocity; passivity sigma_max(S)",
      f"{refl['f_cross'][0]/1e9:.7f} +- {refl['f_cross'][1]/1e6:.4f} MHz; {recip:.1e}; {smax:.6f}", "-",
      refl["f_cross"][1] / refl["f_cross"][0], "unc < 1 MHz; < 1e-12; <= 1",
      refl["f_cross"][1] < 1e6 and recip < 1e-12 and smax <= 1)
print(f"Lossy reference: f_cross = {refl['f_cross'][0]/1e9:.7f} +- {refl['f_cross'][1]/1e6:.3f} MHz "
      f"(lossy - PEC {(refl['f_cross'][0]-fr)/1e6:+.3f} MHz); level {refl['dB_cross'][0]:.5f} dB "
      f"(lossy - PEC {refl['dB_cross'][0]-ref['dB_cross'][0]:+.5f} dB); dphi {refl['dphi_cross'][0]:.4f} deg; "
      f"|S11| min {refl['f_s11min'][0]/1e9:.6f} GHz ({refl['s11min_dB'][0]:.2f} dB); |S22| min "
      f"{refl['f_s22min'][0]/1e9:.6f} GHz ({refl['s22min_dB'][0]:.2f} dB)", flush=True)

# HFSS's own uncertainty: Max Delta S = 0.005 on one entry moves 20 log10|S| by 8.686 * 0.005 / |S|
Sabs = 10 ** (refl["dB_cross"][0] / 20)
ddb_one = 8.686 * HFSS["max_delta_s"] / Sabs
gslope = abs(finl["slope12"] - finl["slope14"])                 # dB per MHz of |S12|/|S14|
df_one, df_both = ddb_one / gslope, 2 * ddb_one / gslope
df_s11 = HFSS["max_delta_s"] / finl["s11_dSdf"]
df_s22 = HFSS["max_delta_s"] / finl["s22_dSdf"] if finl["s22_interior"] else np.nan
print(f"HFSS uncertainty implied by Max Delta S = {HFSS['max_delta_s']}: |S| ~ {Sabs:.3f} -> "
      f"{ddb_one:.3f} dB per entry; crossing shift {df_one/1e0:.1f} MHz (one entry) to {df_both:.1f} MHz "
      f"(S12 and S14 in opposite directions); 10 MHz sweep step -> +-5 MHz; |S11| min shift ~ "
      f"{df_s11/1e6:.0f} MHz, |S22| min shift ~ {df_s22/1e6:.0f} MHz (0.005 / |dS/df| at the minimum)",
      flush=True)
cmp = []
for name, hv, rv, ru, unit, hu in [
        ("f_cross (GHz)", HFSS["f_cross"], refl["f_cross"][0], refl["f_cross"][1], 1e9, df_one * 1e6),
        ("level at crossing (dB)", HFSS["dB_cross"], refl["dB_cross"][0], refl["dB_cross"][1], 1, ddb_one),
        ("|S11| min f (GHz), x=-944 end", HFSS["f_s11min"], refl["f_s11min"][0], refl["f_s11min"][1], 1e9, df_s11),
        ("|S22| min f (GHz), x=1562 end", HFSS["f_s11min"], refl["f_s22min"][0], refl["f_s22min"][1], 1e9, df_s22)]:
    diff = rv - hv
    extra = ""
    if unit == 1e9 and "cross" in name:
        extra = f" = {diff/1e6*finl['slope12']:+.4f} dB on |S12|, {diff/1e6*finl['slope14']:+.4f} dB on |S14|"
    print(f"  HFSS vs 2D lossy: {name}: HFSS {hv/unit:.4f}, 2D {rv/unit:.6f} +- {ru/unit:.1e}, "
          f"2D - HFSS = {diff/unit:+.5f} ({diff/hv:+.2e} rel.){extra}; HFSS own unc. ~ {hu/unit:.4f}", flush=True)
    cmp.append(dict(quantity=name, hfss=hv, ref2d=rv, unc2d=ru, diff=diff, hfss_unc=hu))

# ------------------------------------------------------------------ figures
print("figures: dense sweeps (P3 h=0.5 mm, M=10; S changes < 1e-4 to the reference there)", flush=True)
prp = hp.HPlane(OUT, PSIDES, 0.5 * MM, p=3, nmodes=10)
prl = hp.HPlane(OUT, PSIDES, 0.5 * MM, p=3, nmodes=10, walls=LOSSY)
FD = np.linspace(19.5e9, 20.4e9, 91 if not SMOKE else 19)
SP = np.array([prp.solve(f) for f in FD])
SL = np.array([prl.solve(f) for f in FD])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for (i, j), col, lab in [((0, 1), "C0", "|S12|"), ((0, 3), "C1", "|S14|")]:
    ax[0].plot(FD / 1e9, db(SP[:, i, j]), col, label=f"{lab} 2D PEC")
    ax[0].plot(FD / 1e9, db(SL[:, i, j]), col + "--", label=f"{lab} 2D lossy (Al)")
ax[0].plot(np.array(d3["f_cross"]) / 1e9, d3["dB_cross"], "ks", mfc="none", label="3D crossing (PEC), h levels")
for h, f3, l3 in zip(d3["h"], d3["f_cross"], d3["dB_cross"]):
    ax[0].annotate(f"{h/MM:.2f}", (f3 / 1e9, l3), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax[0].plot(fr / 1e9, ref["dB_cross"][0], "k*", ms=10, label="2D PEC crossing")
ax[0].plot(refl["f_cross"][0] / 1e9, refl["dB_cross"][0], "r*", ms=10, label="2D lossy crossing")
ax[0].errorbar(HFSS["f_cross"] / 1e9, HFSS["dB_cross"], xerr=df_one / 1e9, yerr=ddb_one, fmt="rd",
               mfc="none", capsize=3, label="HFSS (lossy) +- Max Delta S")
ax[0].set_xlim(19.8, 20.1)
ax[0].set_ylim(-3.2, -2.95)
ax[0].set_xlabel("f (GHz)")
ax[0].set_ylabel("dB")
ax[0].set_title("Transmissions near the crossing")
ax[0].legend(fontsize=7)
ax[0].grid(alpha=0.3)
ax[1].plot(FD / 1e9, db(SP[:, 0, 0]), "C2", label="|S11| 2D PEC (x = -944 end)")
ax[1].plot(FD / 1e9, db(SL[:, 0, 0]), "C2--", label="|S11| 2D lossy")
ax[1].plot(FD / 1e9, db(SP[:, 1, 1]), "C3", label="|S22| 2D PEC (x = 1562 end)")
ax[1].plot(FD / 1e9, db(SL[:, 1, 1]), "C3--", label="|S22| 2D lossy")
ax[1].plot(FD / 1e9, db(SP[:, 0, 2]), "C4", label="|S13| 2D PEC")
ax[1].axvline(HFSS["f_s11min"] / 1e9, color="r", ls=":", label="HFSS |S11| min 20.04 GHz")
ax[1].set_xlabel("f (GHz)")
ax[1].set_ylabel("dB")
ax[1].set_title("Reflections and isolation")
ax[1].legend(fontsize=7)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/m3b_2d_sparams.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for p, mk in ((2, "o-"), (3, "s-")):
    hs = np.array(PEC[p]["h"])
    e = np.abs(np.array(PEC[p]["conv"]["f_cross"]["values"]) - fr)
    ax.loglog(hs / MM, np.maximum(e, 1.0), mk, label=f"2D P{p} (graded), |f - f_ref|")
ax.loglog(np.array(d3["h"]) / MM, np.maximum(ae, 1.0), "k^-", label="3D Nedelec (check 12)")
for p, mk in ((1, "v--"), (2, "D--")):
    ax.loglog(np.array(UNGR[p]["h"]) / MM, np.maximum(np.abs(np.array(UNGR[p]["f_cross"]) - fr), 1.0), mk,
              mfc="none", label=f"2D P{p} ungraded")
ax.axhline(abs(HFSS["f_cross"] - refl["f_cross"][0]), color="r", ls=":",
           label="|HFSS - 2D lossy reference|")
ax.axhline(max(ref["f_cross"][1], 1.0), color="g", ls="--", label="2D reference uncertainty")
ax.set_xlabel("h (mm)")
ax.set_ylabel("crossing frequency error (Hz)")
ax.set_title("Convergence of the |S12| = |S14| crossing (PEC)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("figures/m3b_2d_convergence.png", dpi=150)
plt.close(fig)

# field map: a2 = 1, a4 = j (combines at port 1), 20 GHz, PEC P2 h = 0.5 mm
Sf, U = pr.solve(20e9, fields=True)
u = U[:, 1] + 1j * U[:, 3]
nv = len(pr.mesh.nodes)
fig, ax = plt.subplots(figsize=(7.5, 6.5))
tri = Triangulation(pr.mesh.nodes[:, 0] / MM, pr.mesh.nodes[:, 1] / MM, pr.mesh.tris)
tc = ax.tripcolor(tri, np.abs(u[:nv]), shading="gouraud", cmap="inferno")
fig.colorbar(tc, ax=ax, label="|E_z| (a2 = 1, a4 = j)")
ax.set_aspect("equal")
ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.set_title(f"2D reference field at 20 GHz: |b1|^2 = {abs(Sf[0,1]+1j*Sf[0,3])**2:.4f}, "
             f"|b3|^2 = {abs(Sf[2,1]+1j*Sf[2,3])**2:.1e}")
fig.tight_layout()
fig.savefig("figures/m3b_2d_field.png", dpi=150)
plt.close(fig)


# ------------------------------------------------------------------ json
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, complex) or isinstance(o, np.complexfloating):
        return [float(np.real(o)), float(np.imag(o))]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


RESULTS.update(dict(
    reference_pec={k: dict(value=v[0], unc=v[1]) for k, v in ref.items()},
    reference_lossy={k: dict(value=v[0], unc=v[1]) for k, v in refl.items()},
    pec={p: dict(conv=PEC[p]["conv"], levels=PEC[p]["levels"]) for p in PEC},
    lossy={p: dict(conv=LOS[p]["conv"], levels=LOS[p]["levels"]) for p in LOS},
    port_truncation_M1_minus_M10=trunc, ungraded=UNGR, wide_scan=WIDE, straight=straight, iris=dict(
        mm_S11=s11_mm, mm_S21=s21_mm, mm_unc=max(u11, u21), fem={str(k): v for k, v in iris.items()}),
    lossy_wr42=dict(alpha_model=alpha_model, alpha_pozar=alpha_pozar, pz=pz, kappa2=kap2),
    three_d=dict(source=src, data=d3, diff_Hz=e3, order_lsq=o3, order_coarse3=o3c, order_pairwise=pair),
    hfss=dict(values=HFSS, compare=cmp, df_one_entry=df_one, df_both=df_both, ddb_one_entry=ddb_one),
    slopes_dB_per_MHz=dict(pec=[s12, s14], lossy=[finl["slope12"], finl["slope14"]]),
    runtime_s=time.perf_counter() - T0))
os.makedirs("out", exist_ok=True)
with open("out/check_17.json", "w") as fh:
    json.dump(clean(RESULTS), fh, indent=1)
print(f"runtime {time.perf_counter() - T0:.0f} s; failed: {FAILED if FAILED else 'none'}", flush=True)
sys.exit(1 if FAILED else 0)
