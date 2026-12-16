"""Chapter 6, low-frequency breakdown of the mode solver: ch06_lowfreq.dat.

PTFE coax (as check 5), gmsh annulus meshes h = 0.1, 0.05 and 0.025 mm; TEM mode with the default shift at
frequencies 1 kHz ... 20 GHz. The discrete TEM beta equals k0 sqrt(eps_r) exactly in exact arithmetic (portmodes
docstring), so |beta/(k0 sqrt(eps_r)) - 1| measures only the round-off of the shift-invert solve. A missing mode
is written as nan. Also prints a least-squares slope of log(error) against log(f) where the error is above 1e-13.
Run:  sh tools/remote.sh python book/scripts/ch06_lowfreq.py
"""
import warnings

import numpy as np

from ch06_common import R1, R2, ER_COAX, C0, write_table
from sifem.portmodes import PortMesh, annulus_mesh, solve_modes

freqs = 10 ** np.arange(3, 10.31, 0.25)
hs = (0.1e-3, 0.05e-3, 0.025e-3)
errs = {}
for h in hs:
    mesh = PortMesh(*annulus_mesh(R1, R2, h), eps_r=ER_COAX)
    e = []
    for fr in freqs:
        k = 2 * np.pi * fr / C0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ms = solve_modes(mesh, fr, 1)
            e.append(abs(ms[0].beta / (k * np.sqrt(ER_COAX)) - 1) if ms else np.nan)
        except Exception as exc:                       # ARPACK failure counts as "no mode"
            print("   failure at", fr, type(exc).__name__)
            e.append(np.nan)
    errs[h] = np.array(e)
    ok = np.isfinite(errs[h]) & (errs[h] > 1e-13) & (errs[h] < 1e-1)
    sl = np.polyfit(np.log(freqs[ok]), np.log(errs[h][ok]), 1)[0]
    print(f"h = {h*1e3:.3f} mm ({len(mesh.edges)} edges): slope {sl:.2f} over {ok.sum()} points; "
          + " ".join(f"{fr:.0e}:{x:.1e}" for fr, x in zip(freqs, errs[h])), flush=True)
rows = [[fr, *[errs[h][i] for h in hs]] for i, fr in enumerate(freqs)]
write_table("ch06_lowfreq.dat", ["f", "e100", "e050", "e025"], rows)
