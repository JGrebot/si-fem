"""Check 7 (PLAN.md): lossless energy conservation and reciprocity of the 3D FEM S-matrix.

Theory (sifem/fem3d.py, section 6): the discrete system matrix is complex symmetric, so S = S^T on
every mesh (discrete Lorentz reciprocity, also with losses); with real eps, mu and lossless port
modes the imaginary part of x^H A x gives sum |b|^2 = sum |a|^2 exactly, so S^H S = I on every mesh.
Both are identities of the discrete problem: they hold to the round-off of the solve, whatever the
mesh accuracy. They test the port term, the symmetry of the assembly and the solver, not accuracy.

Structures (deliberately asymmetric, so that S11 != S22 and nothing holds by symmetry alone):
  A. WR42 section with an off-centre dielectric block (eps_r = 6) and an off-centre metal post
     (a PEC cylinder cut out of the volume, partial height), 2 ports;
  B. an H-plane T-junction (side arm on the narrow wall x = a, in the plane of H), 3 ports, one
     of them with its normal along x;
  C. structure A with a lossy block (eps_r = 6 (1 - 0.05 j)): S = S^T still, passive
     (sigma_max(S) < 1), no longer unitary.

Sub-checks (target < 1e-6, PLAN.md):
  07.1  A: max_f |S^H S - I|            07.2  A: max_f |S - S^T|
  07.3  A: | |S11|^2 + |S21|^2 - 1 | and | |S22|^2 + |S12|^2 - 1 | (the plan's form)
  07.4  B: max_f |S^H S - I| (3x3)      07.5  B: max_f |S - S^T|
  07.6  C: max_f |S - S^T|              07.7  C: passivity, max(sigma_max - 1) <= 1e-6, and loss
        visible (1 - sigma_min(S^H S) > 1e-3, so the test is not vacuous)
Nontriviality is printed (|S11|, |S22|, |S11 - S22|).

Run: MEM=6000M sh tools/remote.sh python checks/check_07_energy_reciprocity.py
"""
import json
import sys

import numpy as np

from sifem.fem3d import Port, Problem
from sifem.mesh3d import box_guide, generate
from sifem.sparams import reciprocity_error, sigma_max, unitarity_error

RESULTS, FAILED = {}, []
TOL = 1e-6


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 07.{key}  {quantity}  value={value:.3e}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"07.{key}"] = dict(quantity=quantity, value=float(value), reference=reference,
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


a, b = 10.668e-3, 4.318e-3
Lz = 30e-3
h = 0.9e-3
freqs = np.array([18e9, 20e9, 22e9, 24e9])


def guide_ports(m, Lz):
    p1 = Port(m.select_plane((0, 0, 0), (0, 0, 1)), vline=((a / 2, 0, 0), (a / 2, b, 0)), label="1")
    p2 = Port(m.select_plane((0, 0, Lz), (0, 0, 1)), vline=((a / 2, 0, Lz), (a / 2, b, Lz)),
              label="2")
    return [p1, p2]


# ---- A: asymmetric obstacle -------------------------------------------------------------------
post = lambda occ: [(3, occ.addCylinder(0.7 * a, 0, 0.55 * Lz, 0, 0.6 * b, 0, 0.6e-3))]
mA = box_guide(a, b, Lz, h, blocks=[("block", (0.15 * a, 0, 0.4 * Lz), (0.3 * a, b, 2.5e-3))],
               holes=[post])
print("  A:", mA.summary(), flush=True)
prA = Problem(mA, guide_ports(mA, Lz), eps_r={"block": 6.0})
SA, _, last = prA.sweep(freqs)
print(f"  A: |S11| = {np.abs(SA[:, 0, 0]).round(4)}, |S22| = {np.abs(SA[:, 1, 1]).round(4)}, "
      f"max|S11 - S22| = {np.abs(SA[:, 0, 0] - SA[:, 1, 1]).max():.3f}; solve stats {last.stats}",
      flush=True)
e = unitarity_error(SA).max()
check(1, "A (2-port, eps block + PEC post) max|S^H S - I|", e, 0, e, f"<{TOL:g}", e < TOL)
e = reciprocity_error(SA).max()
check(2, "A max|S - S^T|", e, 0, e, f"<{TOL:g}", e < TOL)
e = max(np.abs(np.abs(SA[:, 0, 0])**2 + np.abs(SA[:, 1, 0])**2 - 1).max(),
        np.abs(np.abs(SA[:, 1, 1])**2 + np.abs(SA[:, 0, 1])**2 - 1).max())
check(3, "A max| |S11|^2+|S21|^2-1 |, | |S22|^2+|S12|^2-1 |", e, 0, e, f"<{TOL:g}", e < TOL)
RESULTS["A_S"] = {f"{f/1e9:g}GHz": [str(v) for v in s.ravel()] for f, s in zip(freqs, SA)}

# ---- B: H-plane T junction ----------------------------------------------------------------------
Lb, zc = 15e-3, Lz / 2


def build_tee(gmsh):
    occ = gmsh.model.occ
    main = occ.addBox(0, 0, 0, a, b, Lz)
    arm = occ.addBox(a, 0, zc - a / 2, Lb, b, a)
    out, _ = occ.fuse([(3, main)], [(3, arm)])
    occ.synchronize()
    gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [t for d, t in out if d == 3]),
                               "air")


mB = generate(build_tee, h)
print("  B:", mB.summary(), flush=True)
p3 = Port(mB.select_plane((a + Lb, 0, 0), (1, 0, 0)),
          vline=((a + Lb, 0, zc), (a + Lb, b, zc)), label="3")
prB = Problem(mB, guide_ports(mB, Lz) + [p3])
SB, _, _ = prB.sweep(freqs)
print(f"  B: |S| at 20 GHz =\n{np.abs(SB[1]).round(4)}", flush=True)
e = unitarity_error(SB).max()
check(4, "B (3-port H-plane tee) max|S^H S - I|", e, 0, e, f"<{TOL:g}", e < TOL)
e = reciprocity_error(SB).max()
check(5, "B max|S - S^T|", e, 0, e, f"<{TOL:g}", e < TOL)
RESULTS["B_S_20GHz"] = [str(v) for v in SB[1].ravel()]

# ---- C: lossy block --------------------------------------------------------------------------------
prC = Problem(mA, guide_ports(mA, Lz), eps_r={"block": 6.0 * (1 - 0.05j)})
SC, _, _ = prC.sweep(freqs)
e = reciprocity_error(SC).max()
check(6, "C (lossy block) max|S - S^T|", e, 0, e, f"<{TOL:g}", e < TOL)
viol = (sigma_max(SC) - 1).max()
loss = (1 - np.linalg.eigvalsh(np.conj(np.swapaxes(SC, -1, -2)) @ SC)[:, 0]).min()
print(f"  C: max(sigma_max - 1) = {viol:.3e}, min over f of (1 - lambda_min(S^H S)) = {loss:.3e}",
      flush=True)
check(7, "C passivity max(sigma_max-1) (loss visible: 1-lambda_min(S^H S) > 1e-3)", viol, 0,
      max(viol, 0.0), "<=1e-6 and loss>1e-3", viol <= TOL and loss > 1e-3)

with open("out/check_07.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
sys.exit(1 if FAILED else 0)
