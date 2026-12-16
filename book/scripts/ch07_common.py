"""Shared settings and helpers for the chapter-7 data scripts (book/scripts/ch07_*.py).

Geometries are those of checks/check_06_empty_guide.py, check_08_dielectric_step.py and
check_16_lossy_guide.py: WR42 (a = 10.668 mm, b = 4.318 mm), TE10 ports at both ends with integration
lines along +y at x = a/2 (a/4 for the slab), e^{+j w t}. The book scripts use coarser meshes than the
checks; the text says so wherever their numbers appear.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c as C0, epsilon_0, mu_0

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)

ETA0 = np.sqrt(mu_0 / epsilon_0)
A_WG, B_WG = 10.668e-3, 4.318e-3                     # WR42
KC = np.pi / A_WG


def beta_te10(f, eps=1.0):
    k0 = 2 * np.pi * np.asarray(f, float) / C0
    return np.sqrt((k0**2 * eps - KC**2).astype(complex))


def slab_exact(f, eps2, z1=3e-3, d=3e-3):
    """Exact S11, S21 of the full-width slab in WR42 (check 8), air feeds z1 on each side."""
    w = 2 * np.pi * f
    b1 = complex(beta_te10(f))
    b2 = complex(beta_te10(f, eps2))
    if b2.imag > 0:
        b2 = -b2
    Z1, Z2 = w * mu_0 / b1, w * mu_0 / b2
    t = b2 * d
    A, B, C, D = np.cos(t), 1j * Z2 * np.sin(t), 1j * np.sin(t) / Z2, np.cos(t)
    den = A + B / Z1 + C * Z1 + D
    ph = np.exp(-2j * b1 * z1)
    return (A + B / Z1 - C * Z1 - D) / den * ph, 2 / den * ph


def guide_ports(m, L, xl=A_WG / 2, b=B_WG):
    from sifem.fem3d import Port
    p1 = Port(m.select_plane((0, 0, 0), (0, 0, 1)), vline=((xl, 0, 0), (xl, b, 0)), label="1")
    p2 = Port(m.select_plane((0, 0, L), (0, 0, 1)), vline=((xl, 0, L), (xl, b, L)), label="2")
    return [p1, p2]


def write_table(name, header, rows, fmt="%.10g"):
    """Whitespace table with one header line (pgfplots reads the column names from it)."""
    path = DATA / name
    with open(path, "w") as fh:
        fh.write(" ".join(header) + "\n")
        for r in rows:
            fh.write("\n" if r is None else " ".join(fmt % v for v in r) + "\n")
    print("wrote", path.relative_to(ROOT), f"({len(rows)} rows)", flush=True)
