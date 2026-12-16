"""Chapter 8: dense frequency curves of the 2D H-plane reference for the combiner.

The model is that of checks/check_17_combiner_2d_reference.py (sifem.hplane2d): exact 2D reduction
E = E_z(x, y) z of the half-height combiner, P3 Lagrange elements on the corner-graded mesh of size
h = 0.5 mm, 10 modes per port, tutorial port numbering, e^{+j w t}. This is the mesh check 17 uses for
its own figure; there the S-parameters differ from the converged reference by less than 1e-4 (the
crossing frequency on this mesh is 4.7 kHz from the converged value, check 17 output).
Two models: PEC walls, and aluminium walls (sigma = 3.8e7 S/m on floor and side walls, PEC lid), the
HFSS tutorial's model.

Writes figures/data/ch08_s2d.dat: f (GHz), then for PEC and Al the dB of S11, S12, S14, S13 and the
phase difference phase(S12) - phase(S14) in degrees.
Run: MEM=3000M sh tools/remote.sh python book/scripts/ch08_ref2d.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sifem import hplane2d as hp  # noqa: E402

DATA = ROOT / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)

out = hp.combiner_outline()
sides = hp.combiner_port_segments(out)
models = {"pec": hp.HPlane(out, sides, 0.5e-3, p=3, nmodes=10),
          "al": hp.HPlane(out, sides, 0.5e-3, p=3, nmodes=10,
                          walls=dict(sigma=hp.SIGMA_AL, height=hp.HEIGHT))}
F = np.linspace(19.5e9, 20.4e9, 91)
cols = {}
for name, pr in models.items():
    S = np.array([pr.solve(f) for f in F])
    db = lambda x: 20 * np.log10(np.abs(x))
    cols[name] = np.column_stack([db(S[:, 0, 0]), db(S[:, 0, 1]), db(S[:, 0, 3]), db(S[:, 0, 2]),
                                  np.degrees(np.angle(S[:, 0, 1] / S[:, 0, 3]))])
    print(f"{name}: ndof {pr.ndof}; |S12|, |S14| at 20 GHz (dB) {cols[name][50, 1]:.4f} "
          f"{cols[name][50, 2]:.4f}", flush=True)
head = "f S11p S12p S14p S13p dphip S11a S12a S14a S13a dphia"
np.savetxt(DATA / "ch08_s2d.dat", np.column_stack([F / 1e9, cols["pec"], cols["al"]]), fmt="%.6f",
           header=head, comments="")
print("wrote figures/data/ch08_s2d.dat")
