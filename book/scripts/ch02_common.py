"""Shared settings for the chapter-1 and chapter-2 data scripts (book/scripts/ch01_*.py, ch02_*.py).

The 50 Ohm FR-4 microstrip of the SI dashboard (examples/si_dashboard.py) and of Chapter 9: substrate h = 0.5 mm,
eps_r = 4.4, tan d = 0.02 at 1 GHz, copper strip t = 35 um (sigma 5.8e7 S/m), width w = 0.91783 mm (the dashboard's
50 Ohm width); C, C0 and external L from the static finite-element solve of rlgc_static on the thick strip (default
grounded box, refine 0.5, as the dashboard). Conductor loss: R(f), L(f) of the eddy-current solver (Chapter 5),
computed by ch02_rlgc.py into figures/data/ch02_rlgc.dat (DC to 25 GHz), extended above 25 GHz by the skin-effect
asymptotics R ~ sqrt(f), omega L_int = R (as the dashboard). The internal impedance z_int = R + j omega (L - L_inf),
L_inf the high-frequency external inductance of the table, is added to j omega L_ext of the static solve. Ports
referenced to 50 Ohm.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ch03_common import DATA, ROOT, write_table  # noqa: E402,F401

sys.path.insert(0, str(ROOT))
from sifem import tline  # noqa: E402

W, HS, EPS, TAND, SIGMA, T_CU = 0.91783e-3, 0.5e-3, 4.4, 0.02, 5.8e7, 35e-6
Z50 = 50.0
F_FLOOR = 1e3          # the line model is evaluated at max(f, 1 kHz): at f = 0, Y = 0 and Zc is infinite


def fr4_static():
    """Static solve of the demo cross-section (C, C0, L, Z0, eps_eff)."""
    from sifem import mesh2d, rlgc_static
    mesh = mesh2d.microstrip(W, HS, t=T_CU, refine=0.5)
    st = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS}, ["strip1"], ["ground", "walls"], 1e9,
                                 tan_d={"substrate": TAND})
    print(f"static solve: C = {st.C[0, 0]:.5e} F/m, C0 = {st.C0[0, 0]:.5e} F/m, L = {st.L[0, 0]:.5e} H/m, "
          f"Z0 = {st.Z0:.3f} Ohm, eps_eff = {st.eps_eff:.4f}")
    return st


_RL = None


def rl_of_f(f):
    """R(f), L(f) of the line: eddy-current table (ch02_rlgc.dat), skin-effect asymptotics above its last frequency."""
    global _RL
    if _RL is None:
        _RL = np.loadtxt(DATA / "ch02_rlgc.dat", skiprows=1)
    ft, Rt, Lt = _RL[:, 0], _RL[:, 1], _RL[:, 2]
    f = np.asarray(f, float)
    R, L = np.interp(f, ft, Rt), np.interp(f, ft, Lt)
    ftop, Rtop, Ltop = ft[-1], Rt[-1], Lt[-1]
    lint_top = Rtop / (2 * np.pi * ftop)
    hi = f > ftop
    R[hi] = Rtop * np.sqrt(f[hi] / ftop)
    L[hi] = Ltop - lint_top * (1 - np.sqrt(ftop / f[hi]))
    return R, L


def l_inf():
    """High-frequency (external) inductance of the eddy-current table."""
    rl_of_f(np.array([1e9]))
    ftop, Rtop, Ltop = _RL[-1, 0], _RL[-1, 1], _RL[-1, 2]
    return Ltop - Rtop / (2 * np.pi * ftop)


def zint(f):
    """Internal impedance R + j omega (L - L_inf) from the eddy-current solver (Ohm/m)."""
    R, L = rl_of_f(f)
    return R + 2j * np.pi * np.asarray(f, float) * (L - l_inf())


def fr4_zy(st, f, dielectric="djordjevic-sarkar", conductor=True):
    fe = np.maximum(np.asarray(f, float), F_FLOOR)
    return tline.microstrip_zy(fe, st, EPS, TAND, dielectric=dielectric, z_int=zint if conductor else None)


def fr4_s(st, f, length, dielectric="djordjevic-sarkar"):
    Z, Y = fr4_zy(st, f, dielectric)
    return tline.line_s(Z, Y, length, Z50)


def db(x):
    return 20 * np.log10(np.abs(x))
