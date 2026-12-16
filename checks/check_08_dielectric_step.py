"""Check 8 (PLAN.md): dielectric slab filling the full WR42 cross-section, 3D FEM against the exact
single-mode answer; plus the symmetry half models and a rotated copy (needed by M3b).

Geometry: WR42 (a = 10.668 mm, b = 4.318 mm), air feed z1, slab eps_r = 4 (lossless) of thickness d,
air feed z1 again; ports at z = 0 and z = L = 2 z1 + d.

Exact reference. The slab is uniform across the whole cross-section, so the TE10 transverse profile
E_y = sin(pi x / a) satisfies the wall conditions in every region with the same shape, and the
interface conditions at the slab faces (tangential E and H continuous) can be met with that one
profile; by uniqueness the field is TE10 everywhere and no higher mode is excited. (Equivalently,
the modes of the air and slab regions have the same transverse functions, so the mode-coupling
matrix at the interface is diagonal.) Each region is then a transmission line with
beta_i = sqrt(k0^2 eps_i - (pi/a)^2) and TE wave impedance Z_i = w mu0 / beta_i, and with e^{jwt}
(Pozar, Microwave Engineering, Ch. 4) the slab's ABCD matrix is
  [[cos t, j Z2 sin t], [j sin t / Z2, cos t]],  t = beta2 d,
  S11 = (A + B/Z1 - C Z1 - D) / Den,  S21 = 2 / Den,  Den = A + B/Z1 + C Z1 + D,
referenced to the slab faces; the air feeds add exp(-2 j beta1 z1) to S11 and exp(-2 j beta1 z1) to
S21 (total feed length 2 z1). Power-wave S on 1 W modes referenced to the air TE10 impedance equals
this impedance-normalised S (both ports in air).

S11 and S21 are compared as complex numbers (phase included): with check 6 this is the test of the
e^{+jwt} convention (conj(S) would pass the unitarity/reciprocity tests of check 7 but not this).

Sub-checks:
  08.1  |S11 - S11_exact| < 1e-2 at the finest mesh (worst over the sweep), decreasing with h;
  08.2  |S21 - S21_exact| < 1e-2, same;
  08.3  half-height model (top face y = b/2 PEC): converges to the full model's exact answer
        (< 1e-2 at the finest of its meshes, decreasing with h);
  08.4  half-width model (face x = a/2 PMC): same;
  08.5  rotated full model (port normals along a generic direction): S equals the unrotated model on
        the same mesh to round-off (< 1e-9) (tests port frames of arbitrary orientation);
  08.6  lossy slab (eps_r = 4 (1 - 0.02 j)): exact formula with complex eps (< 1e-2) (tests complex
        eps in 3D and in the port solver; needed by M4).
Observed convergence orders are printed.

Run: MEM=6000M sh tools/remote.sh python checks/check_08_dielectric_step.py
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c as C0, mu_0

from sifem.fem3d import Port, Problem
from sifem.mesh3d import box_guide, rotation

RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 08.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"08.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def orders(h, err):
    return [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]


a, b = 10.668e-3, 4.318e-3
z1, d, EPS = 3e-3, 3e-3, 4.0
L = 2 * z1 + d
freqs = np.linspace(18e9, 26e9, 5)


def exact(f, eps2, z1=z1, d=d):
    w = 2 * np.pi * f
    k0 = w / C0
    kc = np.pi / a
    b1 = np.sqrt(complex(k0**2 - kc**2))
    b2 = np.sqrt(complex(k0**2 * eps2 - kc**2))
    if b2.imag > 0:
        b2 = -b2
    Z1, Z2 = w * mu_0 / b1, w * mu_0 / b2
    t = b2 * d
    A, B, Cc, D = np.cos(t), 1j * Z2 * np.sin(t), 1j * np.sin(t) / Z2, np.cos(t)
    den = A + B / Z1 + Cc * Z1 + D
    ph = np.exp(-2j * b1 * z1)
    return (A + B / Z1 - Cc * Z1 - D) / den * ph, 2 / den * ph


def slab_mesh(h, aa=a, bb=b):
    return box_guide(aa, bb, L, h, blocks=[("slab", (0, 0, z1), (aa, bb, d))])


def ports_z(m, xl, bb, R=np.eye(3), t=np.zeros(3)):
    """Ports at z = 0 and z = L (in the frame rotated by R); integration lines along +y at x = xl."""
    ez = R @ np.array([0, 0, 1.0])
    P = lambda p: R @ np.asarray(p, float) + t
    p1 = Port(m.select_plane(P((0, 0, 0)), ez), vline=(P((xl, 0, 0)), P((xl, bb, 0))), label="1")
    p2 = Port(m.select_plane(P((0, 0, L)), ez), vline=(P((xl, 0, L)), P((xl, bb, L))), label="2")
    return [p1, p2]


def run(m, eps2, xl, bb, pmc=(), R=np.eye(3), t=np.zeros(3)):
    pr = Problem(m, ports_z(m, xl, bb, R, t), eps_r={"slab": eps2}, pmc=pmc)
    S, beta, last = pr.sweep(freqs)
    return S, last.stats


ex = np.array([exact(f, EPS) for f in freqs])          # (F, 2): S11, S21

# 1-2: convergence of the full model
hs = [1.2e-3, 0.85e-3, 0.6e-3, 0.42e-3]
e11, e21, hm, rows = [], [], [], []
for h in hs:
    m = slab_mesh(h)
    S, st = run(m, EPS, a / 4, b)
    e11.append(np.abs(S[:, 0, 0] - ex[:, 0]).max())
    e21.append(np.abs(S[:, 1, 0] - ex[:, 1]).max())
    hm.append(m.h_mean())
    rows.append(dict(h=h, h_mean=hm[-1], n_edges=m.n_edges, err_S11=e11[-1], err_S21=e21[-1],
                     t_factor=st["t_factor"], nnz_LU=st["nnz_LU"]))
    print(f"  h={h*1e3:.2f} mm (mean edge {hm[-1]*1e3:.3f} mm), {m.n_edges} edges: "
          f"max|dS11|={e11[-1]:.3e} max|dS21|={e21[-1]:.3e}  factor {st['t_factor']:.2f} s, "
          f"LU nnz {st['nnz_LU']:.2e}", flush=True)
    S_fine = S
o11, o21 = orders(hm, e11), orders(hm, e21)
print("      observed orders S11: " + ", ".join(f"{x:.2f}" for x in o11)
      + " ; S21: " + ", ".join(f"{x:.2f}" for x in o21), flush=True)
RESULTS["convergence"] = dict(rows=rows, orders_S11=o11, orders_S21=o21)
dec = lambda e: all(e[i + 1] < e[i] for i in range(len(e) - 1))
check(1, "max_f |S11-S11_exact| (finest; decreasing with h)", f"{e11[-1]:.3e}", 0, e11[-1],
      "<1e-2 and decreasing", e11[-1] < 1e-2 and dec(e11))
check(2, "max_f |S21-S21_exact| (finest; decreasing with h)", f"{e21[-1]:.3e}", 0, e21[-1],
      "<1e-2 and decreasing", e21[-1] < 1e-2 and dec(e21))

h_sym = hs[-1]
hs_half = [0.6e-3, 0.42e-3, 0.3e-3]          # half models are half the size: one level finer


def half_study(name, make, pmc_of, bb):
    errs = []
    for h in hs_half:
        m = make(h)
        S, _ = run(m, EPS, a / 4, bb, pmc=pmc_of(m))
        errs.append(np.abs(S[:, [0, 1], 0] - ex).max())
        print(f"  {name} h={h*1e3:.2f} mm, {m.n_edges} edges: max|S-S_exact| = {errs[-1]:.3e}",
              flush=True)
    RESULTS[f"{name}_errors"] = dict(h=hs_half, errors=list(map(float, errs)))
    return errs


# 3: half height, top face PEC (it is just a guide of height b/2: every boundary face is PEC)
errs = half_study("half_height", lambda h: slab_mesh(h, bb=b / 2), lambda m: (), b / 2)
check(3, "half-height (PEC y=b/2) max|S-S_exact| (finest; decreasing)", f"{errs[-1]:.3e}", 0,
      errs[-1], "<1e-2 and decreasing", errs[-1] < 1e-2 and dec(errs))

# 4: half width, face x = a/2 PMC
errs = half_study("half_width", lambda h: slab_mesh(h, aa=a / 2),
                  lambda m: [m.select_plane((a / 2, 0, 0), (1, 0, 0))], b)
check(4, "half-width (PMC x=a/2) max|S-S_exact| (finest; decreasing)", f"{errs[-1]:.3e}", 0,
      errs[-1], "<1e-2 and decreasing", errs[-1] < 1e-2 and dec(errs))

# 5: rotated copy of the same mesh
m = slab_mesh(0.85e-3)
S0, _ = run(m, EPS, a / 4, b)
R = rotation((1.0, -2.0, 0.7), 1.1)
shift = np.array([0.01, -0.02, 0.005])
mr = m.transformed(R, shift=shift)
S1, _ = run(mr, EPS, a / 4, b, R=R, t=shift)
err = np.abs(S1 - S0).max()
check(5, "rotated model max|S_rot-S|", f"{err:.3e}", 0, err, "<1e-9", err < 1e-9)

# 6: lossy slab
eps_l = EPS * (1 - 0.02j)
m = slab_mesh(h_sym)
S, _ = run(m, eps_l, a / 4, b)
exl = np.array([exact(f, eps_l) for f in freqs])
err = np.abs(S[:, [0, 1], 0] - exl).max()
check(6, "lossy slab tan d=0.02 max|S-S_exact|", f"{err:.3e}", 0, err, "<1e-2", err < 1e-2)

# figure: S11 and S21 vs the exact answer (finest mesh) and the convergence
fd = np.linspace(freqs[0], freqs[-1], 81)
exd = np.array([exact(f, EPS) for f in fd])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(fd / 1e9, 20 * np.log10(np.abs(exd[:, 0])), "k-", label="|S11| exact")
ax[0].plot(freqs / 1e9, 20 * np.log10(np.abs(S_fine[:, 0, 0])), "o", label="|S11| 3D FEM")
ax[0].plot(fd / 1e9, 20 * np.log10(np.abs(exd[:, 1])), "k--", label="|S21| exact")
ax[0].plot(freqs / 1e9, 20 * np.log10(np.abs(S_fine[:, 1, 0])), "s", label="|S21| 3D FEM")
ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("dB"), ax[0].legend()
ax[0].set_title(f"WR42, slab eps_r={EPS:g}, d={d*1e3:g} mm")
ax[1].loglog(np.array(hm) * 1e3, e11, "o-", label="max |S11 - exact|")
ax[1].loglog(np.array(hm) * 1e3, e21, "s-", label="max |S21 - exact|")
hh = np.array(hm) * 1e3
ax[1].loglog(hh, e11[0] * (hh / hh[0]) ** 2, "k:", label="O(h^2)")
ax[1].axhline(1e-2, color="r", lw=0.8, ls="--", label="target")
ax[1].set_xlabel("mean edge length (mm)"), ax[1].set_ylabel("abs. error"), ax[1].legend()
fig.tight_layout()
fig.savefig("figures/m3_dielectric_step.png", dpi=150)

with open("out/check_08.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
sys.exit(1 if FAILED else 0)
