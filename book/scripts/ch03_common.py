"""Shared settings and helpers for the chapter-3 data scripts (book/scripts/ch03_*.py).

Same geometry and material as checks/check_02_microstrip.py: substrate thickness 0.5 mm, eps_r = 4.4,
tan_d = 0.02 at 1 GHz, zero-thickness strips, grounded box of width = height = 640 h.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c as C0_LIGHT, mu_0

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)

H_SUB, EPS_R, TAN_D, FREQ = 0.5e-3, 4.4, 0.02, 1e9
BOX = 640 * H_SUB
ETA0 = mu_0 * C0_LIGHT


def hammerstad_jensen(u, er):
    """(Z01, eps_eff, Z0) of a zero-thickness microstrip, Hammerstad & Jensen (1980); same as check_02."""
    u = np.asarray(u, float)
    f = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u) ** 0.7528)
    z01 = ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))
    a = 1 + np.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    return z01, ee, z01 / np.sqrt(ee)


def write_table(name, header, rows, fmt="%.10g"):
    """Whitespace table with one header line (pgfplots reads the column names from it)."""
    path = DATA / name
    with open(path, "w") as fh:
        fh.write(" ".join(header) + "\n")
        for r in rows:
            fh.write(" ".join(fmt % v for v in r) + "\n")
    print("wrote", path.relative_to(ROOT), f"({len(rows)} rows)")
