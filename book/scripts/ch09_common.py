"""Shared settings and helpers for the chapter-9 data scripts (book/scripts/ch09_*.py).

The channel of Chapter 9 is the one of examples/si_dashboard.py: FR-4-like microstrip, h = 0.5 mm, eps_r = 4.4 and
tan d = 0.02 at 1 GHz (Djordjevic-Sarkar), copper t = 35 um, 50 Ohm line 5 cm + 60 Ohm neck-down 6 mm + 50 Ohm line
14.4 cm, 50 Ohm references. The numbers that the dashboard computed (out/si_dashboard.json) and its RLGC table
(out/si_rlgc_microstrip50.csv) are read, not recomputed, by the light scripts (ch09_rlgc.py, ch09_check09.py).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "figures" / "data"
OUT = ROOT / "out"
DATA.mkdir(parents=True, exist_ok=True)

H_SUB, T_CU, SIGMA_CU = 0.5e-3, 35e-6, 5.8e7
EPS_R, TAN_D, F_REF = 4.4, 0.02, 1e9
L1, L_NECK, L_TOTAL = 0.05, 6e-3, 0.20
L2 = L_TOTAL - L1 - L_NECK
Z_REF = 50.0
F_TOP = 25e9
F_FLOOR = 1e3


def write_table(name, header, rows, fmt="%.10g"):
    """Whitespace table with one header line (pgfplots reads the column names from it)."""
    path = DATA / name
    with open(path, "w") as fh:
        fh.write(" ".join(header) + "\n")
        for r in rows:
            fh.write(" ".join(fmt % v for v in r) + "\n")
    print("wrote", path.relative_to(ROOT), f"({len(rows)} rows)")


class Log:
    """Collects printed numbers into a text file (figures/data/<name>), so that every number of the chapter is
    traceable to a script output."""

    def __init__(self, name):
        self.path = DATA / name
        self.lines = []

    def __call__(self, msg):
        print(msg, flush=True)
        self.lines.append(msg)

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n")
        print("wrote", self.path.relative_to(ROOT))


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


def read_rlgc_table(path):
    """(f, R, L) of the eddy-current table of the 50 Ohm line (csv of the dashboard or ch09_rlgc.dat)."""
    if str(path).endswith(".csv"):
        d = np.loadtxt(path, delimiter=",", skiprows=1)
        return d[:, 0], d[:, 1], d[:, 2]
    d = np.loadtxt(path, skiprows=1)
    return d[:, 0] * 1e9, d[:, 1], d[:, 2] * 1e-9
