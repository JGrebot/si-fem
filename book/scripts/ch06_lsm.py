"""Chapter 6, slab-loaded WR42 (eps_1 = 4 for 0 < y < d = b/3, air above): the LSM10 mode.

ch06_lsm_disp.dat     exact beta(f) of LSM10 (largest root of the dispersion function of check 5), with the
                      empty-guide TE10 and the eps-4-filled TE10 for comparison, 10-40 GHz
ch06_lsm_fem.dat      FEM beta at a few frequencies, mesh 44 x 18 (second mesh of check 5), and relative error
ch06_lsm_profile.dat  E_y(a/2, y)/max at 20 GHz: exact (f(y)/eps_i) and FEM (mesh 44 x 18, sampled just off the
                      grid line x = a/2)
Run:  sh tools/remote.sh python book/scripts/ch06_lsm.py
"""
import numpy as np
from scipy.optimize import brentq

from ch06_common import A_WG as a, B_WG as b, C0, write_table
from sifem.portmodes import PortMesh, rect_mesh, solve_modes

e1, e2, d = 4.0, 1.0, b / 3
kx = np.pi / a


def ksin(q, x):
    return np.sqrt(q) * np.sin(np.sqrt(q) * x) if q >= 0 else -np.sqrt(-q) * np.sinh(np.sqrt(-q) * x)


def kcos(q, x):
    return np.cos(np.sqrt(q) * x) if q >= 0 else np.cosh(np.sqrt(-q) * x)


def lsm10(f):
    k0 = 2 * np.pi * f / C0
    F = lambda be: (ksin(k0**2 * e1 - kx**2 - be**2, d) / e1 * kcos(k0**2 * e2 - kx**2 - be**2, b - d)
                    + ksin(k0**2 * e2 - kx**2 - be**2, b - d) / e2 * kcos(k0**2 * e1 - kx**2 - be**2, d))
    if k0**2 * e1 - kx**2 <= 0:
        return np.nan
    bmax = np.sqrt(k0**2 * e1 - kx**2)
    grid = np.linspace(1e-9 * bmax, bmax * (1 - 1e-12), 4001)
    vals = np.array([F(x) for x in grid])
    idx = np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))
    if len(idx) == 0:
        return np.nan
    return max(brentq(F, grid[i], grid[i + 1], xtol=1e-13 * bmax) for i in idx)


rows = []
for f in np.linspace(5e9, 40e9, 141):
    k0 = 2 * np.pi * f / C0
    be = lsm10(f)
    te = np.sqrt(k0**2 - kx**2) if k0 > kx else np.nan
    tf = np.sqrt(4 * k0**2 - kx**2) if 2 * k0 > kx else np.nan
    rows.append([f / 1e9, be, te, tf, k0])
write_table("ch06_lsm_disp.dat", ["f", "lsm", "empty", "filled", "k0"], rows)


def mesh44():
    nodes, tris = rect_mesh(np.linspace(0, a, 45), np.linspace(0, b, 19))
    cy = nodes[tris][:, :, 1].mean(axis=1)
    return PortMesh(nodes, tris, eps_r=np.where(cy < d, e1, e2))


mesh = mesh44()
rows = []
for f in (15e9, 20e9, 25e9, 30e9, 35e9, 40e9):
    m = solve_modes(mesh, f, 1, vline=((a / 2, 0.0), (a / 2, b)))[0]
    ref = lsm10(f)
    rows.append([f / 1e9, m.beta.real, ref, m.beta.real / ref - 1])
    print(f"f = {f/1e9:g} GHz: FEM beta {m.beta.real:.6f}, exact {ref:.6f}, rel {m.beta.real/ref-1:+.2e}", flush=True)
write_table("ch06_lsm_fem.dat", ["f", "fem", "exact", "err"], rows)

f = 20e9
k0 = 2 * np.pi * f / C0
be = lsm10(f)
q1, q2 = k0**2 * e1 - kx**2 - be**2, k0**2 * e2 - kx**2 - be**2
fy = lambda y: np.where(y < d, kcos(q1, y), kcos(q1, d) / kcos(q2, b - d) * np.vectorize(lambda t: kcos(q2, t))(b - y))
ys = np.linspace(1e-9 * b, b * (1 - 1e-9), 601)
ex = fy(ys) / np.where(ys < d, e1, e2)
m = solve_modes(mesh, f, 1, vline=((a / 2, 0.0), (a / 2, b)))[0]
E, _ = m.fields_at(np.c_[np.full(len(ys), a / 2 + 1e-6 * a), ys])
ey = E[:, 1].real
rows = [[y * 1e3, e / np.max(np.abs(ex)), v / np.max(np.abs(ey))] for y, e, v in zip(ys, ex, ey)]
write_table("ch06_lsm_profile.dat", ["y", "exact", "fem"], rows)
print(f"20 GHz: q1 = {q1:.2f}, q2 = {q2:.2f}; jump ratio of exact E_y at d: {e1/e2}; FEM E_y below/above interface "
      f"{np.interp(d*0.999, ys, ey)/np.interp(d*1.001, ys, ey):.4f}")
