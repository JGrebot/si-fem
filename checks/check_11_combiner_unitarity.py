"""Check 11 (PLAN.md): the WR42 waveguide combiner with PEC walls, unitarity and reciprocity of the
4 x 4 S-matrix over the tutorial's band.

Model (``sifem.combiner``): half-height prism (0 <= z <= 85 mil), lid z = 85 mil PEC (mid-height
symmetry plane of the real device: E of TE10 is normal to it), all other non-port faces PEC, air
inside; four TE10 waveports on the faces x = -944 mil (ports 1, 3) and x = 1562 mil (ports 2, 4).
Port numbering of the HFSS tutorial (its screenshots, pages 5-13 to 5-16): 1 at (-944, -920), 3 at
(-944, +920), 2 at (1562, -473), 4 at (1562, +473) mil (the study note's figure swaps the two ends;
see ``sifem.combiner``). Integration lines from z = 0 up to z = 85 mil at the middle of each port
face, the same direction (+z) at every port; S is in label order, S[i-1, j-1] = S_ij.

Why these must hold to round-off: with real eps, mu and lossless propagating port modes, the
bordered FEM system is complex symmetric (reciprocity S = S^T, discrete Lorentz theorem) and its
imaginary part carries exact power conservation (S^H S = I), on every mesh (``sifem.fem3d``
section 6). The check tests the 4-port implementation (port selection on a non-rectangular body,
four port terms, mode normalisation), not the accuracy; accuracy is check 12. The sign of the
phases (e^{+jwt} vs conj S) is invisible here and is tested in check 12 (quadrature sign).

Sub-checks (targets fixed before running):
  11.1  max over the sweep of max|S^H S - I|  < 1e-6   (mesh h = 0.8 mm, 91 points 19.5-20.4 GHz)
  11.2  max over the sweep of max|S - S^T|    < 1e-6
  11.3  passivity sigma_max(S) - 1           <= 1e-6
  11.4  11.1-11.2 on a second mesh (h = 1.13 mm)  < 1e-6

Run: MEM=6000M sh tools/remote.sh python checks/check_11_combiner_unitarity.py
"""
import json
import sys

import numpy as np

from sifem import combiner as cb
from sifem.sparams import reciprocity_error, sigma_max, unitarity_error

RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 11.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"11.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


freqs = np.linspace(*cb.F_BAND, 91)
out = {}
for h in (0.8e-3, 1.131e-3):
    pr = cb.make_problem(h, layers=None)
    print(f"  h={h*1e3:.3f} mm: {pr.mesh.summary()}", flush=True)
    S, st, _ = cb.sweep(pr, freqs)
    u, r, s = unitarity_error(S).max(), reciprocity_error(S).max(), (sigma_max(S) - 1).max()
    print(f"    {len(freqs)} frequencies in {st['t_sweep']:.0f} s; LU {st['nnz_LU']:.2e}; "
          f"peak RSS {st['peak_rss_MB']:.0f} MB", flush=True)
    out[h] = (u, r, s)
    RESULTS[f"h={h}"] = dict(n_edges=pr.mesh.n_edges, unitarity=float(u), reciprocity=float(r),
                             sigma_max_minus_1=float(s), stats={k: float(v) for k, v in st.items()})

u, r, s = out[0.8e-3]
check(1, "max_f max|S^H S - I| (h=0.8 mm, 91 pts)", f"{u:.3e}", 0, u, "<1e-6", u < 1e-6)
check(2, "max_f max|S - S^T| (h=0.8 mm)", f"{r:.3e}", 0, r, "<1e-6", r < 1e-6)
check(3, "max_f sigma_max(S) - 1 (h=0.8 mm)", f"{s:.3e}", 0, max(s, 0.0), "<=1e-6", s <= 1e-6)
u2, r2, _ = out[1.131e-3]
e = max(u2, r2)
check(4, "max(unitarity, reciprocity) (h=1.13 mm)", f"{e:.3e}", 0, e, "<1e-6", e < 1e-6)

with open("out/check_11.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
sys.exit(1 if FAILED else 0)
