"""Chapter 6, dispersion of the empty WR42: ch06_disp_exact.dat (closed form) and ch06_disp_fem.dat.

For TE10, TE20, TE01: beta = sqrt(k0^2 - k_c^2) above cut-off, and the attenuation alpha = sqrt(k_c^2 - k0^2) below,
plotted as -alpha (column value = Re beta - alpha). FEM points: mesh n = 40, one mode per solve with the shift placed
at the expected beta^2 minus 2 % of k_c^2; a point too close to cut-off (no mode returned) is written as nan (a shift only steers the solver; the value is the computed eigenvalue).
Run:  sh tools/remote.sh python book/scripts/ch06_dispersion.py
"""
import warnings

import numpy as np

from ch06_common import C0, kc_rect, wr42_mesh, write_table
from sifem.portmodes import PortMesh, solve_modes

MODES = [(1, 0), (2, 0), (0, 1)]
rows = []
for f in np.linspace(1e9, 40e9, 157):
    k0 = 2 * np.pi * f / C0
    vals = []
    for m, n in MODES:
        b2 = k0**2 - kc_rect(m, n)**2
        vals.append(np.sqrt(b2) if b2 > 0 else -np.sqrt(-b2))
    rows.append([f / 1e9, k0, *vals])
write_table("ch06_disp_exact.dat", ["f", "k0", "te10", "te20", "te01"], rows)
mesh = PortMesh(*wr42_mesh(40))
rows = []
for f in np.arange(5e9, 40.1e9, 5e9):
    k0 = 2 * np.pi * f / C0
    vals = []
    for m, n in MODES:
        kc = kc_rect(m, n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ms = solve_modes(mesh, f, 1, beta2=k0**2 - 1.02 * kc**2)
        if not ms:                     # beta^2 ~ 0 (at cut-off): the trivial beta^2 = 0 family hides the mode
            vals.append(np.nan)
            continue
        b2 = (ms[0].beta**2).real
        vals.append(np.sqrt(b2) if b2 > 0 else -np.sqrt(-b2))
    rows.append([f / 1e9, *vals])
    print(f"{f/1e9:g} GHz: " + ", ".join(f"{v:.3f}" for v in vals), flush=True)
write_table("ch06_disp_fem.dat", ["f", "te10", "te20", "te01"], rows)
