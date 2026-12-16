"""Shared settings and helpers for the chapter-6 data scripts (book/scripts/ch06_*.py).

Same geometries and materials as checks/check_05_port_modes.py: WR42 (a = 10.668 mm, b = 4.318 mm) at 20 GHz,
the PTFE coax a = 0.5 mm, b = 1.75 mm, eps_r = 2.1, and the slab-loaded WR42 (eps_1 = 4 for y < b/3).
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
A_WG, B_WG, F_WG = 10.668e-3, 4.318e-3, 20e9          # WR42
R1, R2, ER_COAX = 0.5e-3, 1.75e-3, 2.1                # PTFE coax


def kc_rect(m, n, a=A_WG, b=B_WG):
    return np.pi * np.hypot(m / a, n / b)


def wr42_mesh(n, a=A_WG, b=B_WG):
    """Structured mesh of check 5: n cells across a, round(n b/a) across b."""
    from sifem.portmodes import rect_mesh
    ny = max(2, round(n * b / a))
    return rect_mesh(np.linspace(0, a, n + 1), np.linspace(0, b, ny + 1))


def write_table(name, header, rows, fmt="%.10g"):
    """Whitespace table with one header line (pgfplots reads the column names from it).

    A row equal to None writes an empty line (segment break for pgfplots)."""
    path = DATA / name
    with open(path, "w") as fh:
        fh.write(" ".join(header) + "\n")
        for r in rows:
            fh.write("\n" if r is None else " ".join(fmt % v for v in r) + "\n")
    print("wrote", path.relative_to(ROOT), f"({len(rows)} rows)", flush=True)
