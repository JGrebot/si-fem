"""Chapter 5, round copper wire: exact (Bessel) internal impedance, FEM points, mesh convergence, current profiles.

Same wire as checks/check_03_round_wire.py: a = 0.5 mm, sigma = 5.8e7 S/m, A = 0 on r = b = 2a (an ideal return
sheet), current 1 A, internal impedance from the loss and the magnetic energy inside the wire (Poynting through
r = a). Same four graded meshes (h_surf = a/40 ... a/320, grade 0.2 ... 0.025) and the same frequencies.

Outputs (figures/data/):
  ch05_wire_exact.dat    a/delta, R/R0 and L_int/L0 (exact), the high-frequency asymptotes a/(2 delta) + 1/4 and
                         2 delta/a, and the local slope dlogR/dlogf (exact) with its asymptote 1/2 - delta/(4a)
  ch05_wire_fem.dat      a/delta, R/R0 and L_int/L0 from the finest mesh, plus a/delta = 28, 40 on that mesh
  ch05_wire_conv.dat     per mesh level: h_surf/a, nodes, max |R error|, max |L_int error| (DC .. a/delta = 20)
  ch05_wire_hdelta.dat   every (level, frequency > 0): h_surf/delta, |R error|, |L_int error|
  ch05_wire_profile.dat  r/a and |J(r)|/|J(a)| (exact) for a/delta = 1, 3, 10
  ch05_numbers.txt       skin depth and surface resistance of copper and aluminium; check of the asymptotes
Run on the desktop:  sh tools/remote.sh python book/scripts/ch05_wire.py
"""
import numpy as np
from scipy.constants import mu_0
from scipy.special import jve

from ch03_common import DATA, write_table
from sifem import eddy, mesh2d

A, SIGMA = 0.5e-3, 5.8e7
B = 2 * A
R0, L0 = 1 / (SIGMA * np.pi * A * A), mu_0 / (8 * np.pi)
LEVELS = [1, 0.5, 0.25, 0.125]
AD = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 20])
AD_EXTRA = np.array([28.0, 40.0])
lines = []


def say(s):
    print(s)
    lines.append(s)


def freq_of(ad):
    return np.asarray(ad, float) ** 2 / (np.pi * mu_0 * SIGMA * A * A)


def exact(ad):
    f = freq_of(ad)
    z = eddy.wire_internal_impedance(f, A, SIGMA)
    w = 2 * np.pi * np.where(f > 0, f, 1.0)
    return z.real / R0, np.where(f > 0, z.imag / w, L0) / L0


# ---------------------------------------------------------------- numbers of the half-space section
say("Skin depth and surface resistance (mu = mu0)")
for name, s in (("copper", 5.8e7), ("aluminium", 3.8e7)):
    for f in (1e9, 10e9, 20e9):
        d = eddy.skin_depth(f, s)
        say(f"  {name:9s} sigma = {s:.2e} S/m  f = {f / 1e9:4.0f} GHz: delta = {d * 1e6:.3f} um, "
            f"R_s = 1/(sigma delta) = {1e3 / (s * d):.2f} mOhm, L_s = mu0 delta/2 = {mu_0 * d / 2 * 1e15:.1f} fH (per square)")
for f in (50.0, 1e6):
    say(f"  copper at {f:g} Hz: delta = {eddy.skin_depth(f, 5.8e7) * 1e3:.3f} mm")
say(f"  copper, sigma/(omega eps0) at 20 GHz = {5.8e7 / (2 * np.pi * 20e9 * 8.8541878128e-12):.2e}")
say(f"  wire a = 0.5 mm: R0 = {R0 * 1e3:.3f} mOhm/m, L0 = mu0/(8 pi) = {L0 * 1e9:.2f} nH/m, "
    f"a/delta = 1 at f = {freq_of(1) / 1e3:.2f} kHz, a/delta = 20 at {freq_of(20) / 1e6:.3f} MHz")
for f in (1e6, 1e9, 20e9):
    z = eddy.wire_internal_impedance(f, A, SIGMA)
    say(f"  wire at {f / 1e9:g} GHz: a/delta = {A / eddy.skin_depth(f, SIGMA):.1f}, R = {z.real:.4f} Ohm/m "
        f"(R/R0 = {z.real / R0:.2f}), L_int = {z.imag / (2 * np.pi * f) * 1e9:.4f} nH/m")

# ---------------------------------------------------------------- exact curves
ad = np.concatenate([np.linspace(0, 2, 81)[:-1], np.geomspace(2, 60, 200)])
r, l = exact(ad)
ad_pos = ad[ad > 0]
lr = np.log(exact(ad_pos)[0])
slope = 0.5 * np.gradient(lr, np.log(ad_pos))         # dlogR/dlogf = (1/2) dlogR/dlog(a/delta)
rows = []
for i, x in enumerate(ad):
    s = slope[i - 1] if x > 0 else 0.0
    rows.append([x, r[i], l[i], x / 2 + 0.25, 2 / x if x > 0 else 99, s, 0.5 - 1 / (4 * x) if x > 0 else -1])
write_table("ch05_wire_exact.dat", ["ad", "R", "L", "Rasym", "Lasym", "slope", "slopeasym"], rows)
for x in (5, 10, 20, 40):
    rr, ll = exact(np.array([x]))
    say(f"  exact at a/delta = {x}: R/R0 = {rr[0]:.5f} (a/2d + 1/4 = {x / 2 + 0.25:.5f}), "
        f"L/L0 = {ll[0]:.5f} (2d/a = {2 / x:.5f}), R - omega L_int = {rr[0] - ll[0] * x * x / 4:.5f} R0")
fexa = freq_of(np.geomspace(20, 40, 9))
pex = np.polyfit(np.log(fexa), np.log(eddy.wire_internal_impedance(fexa, A, SIGMA).real), 1)[0]
say(f"  exact least-squares slope over a/delta 20-40: {pex:.5f}")

# current profiles |J0(k r) / J0(k a)|, scaled Bessel functions: jve(0, z) = J0(z) exp(-|Im z|)
rr = np.linspace(0, 1, 201)
prof = []
for x in (1, 3, 10):
    k = (1 - 1j) * x / A
    num = jve(0, k * rr * A) * np.exp(np.abs((k * rr * A).imag) - abs((k * A).imag))
    prof.append(np.abs(num / jve(0, k * A)))
write_table("ch05_wire_profile.dat", ["r", "J1", "J3", "J10"], np.column_stack([rr] + prof))

# ---------------------------------------------------------------- FEM: the meshes of check 3
conv, hd, fem = [], [], []
for lev in LEVELS:
    hs = A / 40 * lev
    mesh = mesh2d.round_wire(A, B, h_surf=hs, grade=0.2 * lev)
    solver = eddy.EddySolver(mesh, {"wire": SIGMA})
    ads = np.concatenate([AD, AD_EXTRA]) if lev == LEVELS[-1] else AD
    eR, eL, vals = [], [], []
    for x in ads:
        sol = solver.solve(float(freq_of(x)), [1.0])
        Rf = solver.losses(sol)[0, 0] / R0
        Lf = solver.energy_matrix(sol, ["wire"])[0, 0].real / L0
        Re, Le = exact(np.array([x]))
        eR.append(Rf / Re[0] - 1)
        eL.append(Lf / Le[0] - 1)
        vals.append([x, Rf, Lf])
        if x > 0:
            d = eddy.skin_depth(freq_of(x), SIGMA)
            hd.append([lev, hs / d, abs(eR[-1]), abs(eL[-1])])
    n20 = len(AD)
    conv.append([hs / A, mesh.n_nodes, np.max(np.abs(eR[:n20])), np.max(np.abs(eL[:n20]))])
    say(f"  level h_surf = a/{A / hs:.0f}: {mesh.n_nodes} nodes, max err R {conv[-1][2]:.3e}, L_int {conv[-1][3]:.3e}"
        + (f"; a/delta = 28, 40: R err {eR[-2]:+.2e} {eR[-1]:+.2e}, L err {eL[-2]:+.2e} {eL[-1]:+.2e}"
           if lev == LEVELS[-1] else ""))
    if lev == LEVELS[-1]:
        fem = vals
write_table("ch05_wire_fem.dat", ["ad", "R", "L"], fem)
write_table("ch05_wire_conv.dat", ["h", "nodes", "eR", "eL"], conv)
write_table("ch05_wire_hdelta.dat", ["level", "hd", "eR", "eL"], hd)
c = np.array(conv)
say("  local orders R: " + " ".join(f"{p:.2f}" for p in np.log2(c[:-1, 2] / c[1:, 2]))
    + "; L_int: " + " ".join(f"{p:.2f}" for p in np.log2(c[:-1, 3] / c[1:, 3])))
h = np.array(hd)
big = h[:, 1] > 0.2
say(f"  error / (h/delta)^2 for h/delta > 0.2: R median {np.median(h[big, 2] / h[big, 1] ** 2):.3f}, "
    f"max {np.max(h[big, 2] / h[big, 1] ** 2):.3f}; L_int median {np.median(h[big, 3] / h[big, 1] ** 2):.3f}, "
    f"max {np.max(h[big, 3] / h[big, 1] ** 2):.3f}")
(DATA / "ch05_numbers.txt").write_text("\n".join(lines) + "\n")
