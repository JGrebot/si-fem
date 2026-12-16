r"""Check 20 (PLAN.md): the 20 GHz combiner with second-order Nedelec elements, against the 2D reference.

Model: the HFSS tutorial half model of ``sifem.combiner`` (height 85 mil, PEC lid, tutorial port
numbering, integration lines along +z), solved by ``fem3d.Problem(order=2)``. Reference: the
independent 2D H-plane solution of check 17 (``combiner.REF2D``: PEC crossing 19.8857413 GHz
+- 0.3 kHz at -3.05252 dB, phase(S12) - phase(S14) = +89.856 deg, |S11| minimum 20.00814 GHz;
aluminium 19.8833256 GHz, -3.08854 dB). HFSS (19.94 GHz, -3.09 dB, |S11| minimum 20.04 GHz) is
reported with its own tolerance, as information.

Mesh design (written before the first run). Why the order-1 meshes of check 12 cannot be used:
their corner grading (size h/4 within a radius h of the 270-degree corners) scales with h, so it
only lowers the constant of the corner-singularity error, which stays O(h^{4/3}) for S whatever the
element degree (hplane2d section 5); second-order elements would buy almost nothing there. Here:
  * power-law grading towards every singular corner (interior angle alpha with lambda = 180/alpha
    not an integer and below p + 1 = 3), FIXED radius R = 1.5 mm independent of h, size
    s(r) = h (r/R)^mu with mu = 1 - lambda/(p+1) (7/9 at the 270-degree corners), floored at
    s0 = R (h/R)^{1/(1-mu)} (``combiner.GRADE_P2``; the same size function as the 2D reference
    of check 17 for P2). Equidistribution of the local error then gives the smooth-part rate for
    the whole family: energy error O(h^2), S and the crossing frequency O(h^4); halving h halves
    every element size, including those at the corners (all sizes scale with h);
  * one structured element layer in z (each prism of the extruded in-plane triangulation split
    into 3 tetrahedra). Justification: the exact field is E_z(x, y) z_hat, independent of z
    (combiner section 2), so no z-resolution is needed; the in-plane h is the only parameter.
    (With order 1, flat layers were poor; with order 2 a probe at h = 1.131 mm gave a crossing
    error of +9.0 MHz with 1 layer and +11.6 MHz with the isotropic mesh, and +0.9 MHz with 1
    layer at h = 0.8 mm; sub-check 20.9 repeats the layer comparison as information.)
Levels h = 1.131, 0.8, 0.566, 0.4 mm (ratio sqrt 2). Sweep 19.5-20.4 GHz (10 points) refined by
direct solves at the spline estimates (``combiner.refine_quantities``, 2 rounds).

Sub-checks (targets fixed before the first run; the probe numbers above were seen before):
  20.1  crossing |S12| = |S14|, PEC, finest level: |f - f_ref| < 2 MHz, and |error| decreasing
        over the four levels
  20.2  observed order of the crossing error, least squares over the three finest levels   >= 3
  20.3  level at the crossing, finest: |dB - (-3.05252)| < 0.002 dB, decreasing over the levels
  20.4  quadrature phase(S12) - phase(S14) at the crossing, finest: |dphi - 89.856| < 0.05 deg
  20.5  |S11| minimum, finest: |f - 20.00814 GHz| < 2 MHz
  20.6  lossless: max |S^H S - I| and max |S - S^T| over all PEC solves                  < 1e-12
  20.7  aluminium walls (bottom and sides, sigma 3.8e7 S/m; lid PEC), finest level: crossing
        |f - 19.8833256 GHz| < 2 MHz and level |dB - (-3.08854)| < 0.005 dB
  20.8  Al - PEC shifts on the finest mesh vs the reference shifts (-2.4157 MHz, -0.03602 dB):
        |diff| < 0.3 MHz and < 0.002 dB (the wall-loss physics, mesh error largely cancelled)
  20.9  (information) 1 layer vs 2 layers vs isotropic at h = 1.131 mm; HFSS differences against
        its tolerance (Max Delta S = 0.005 translated to frequency, ``combiner.hfss_tolerance``)

First run (16 Dec): 7 of 8 graded sub-checks pass (20.9 is information); 20.1 FAILS on its "decreasing" clause only. Crossing errors
+8.989, +0.907, -0.041, -0.099 MHz: the error changes sign between 0.8 and 0.566 mm, so the
0.566 mm value is accidentally small, and 99 kHz at 0.4 mm is above it. Diagnosis (probe after the
run, two-frequency crossing estimates): the single z-layer contributes a mesh-dependent error of a
few hundred kHz at these levels, h = 0.8 mm: +0.905 MHz with 1 layer, +1.287 MHz with 2 layers;
h = 0.566 mm: -0.041 MHz with 1 layer, +0.171 MHz with 2 layers. Below ~0.2 MHz the 1-layer sequence
is therefore not monotone; the |S11| minimum shows the same -0.1 MHz offset at the two finest levels.
Targets unchanged.

Run: MEM=6000M sh tools/remote.sh python checks/check_20_combiner_p2.py
"""
import json
import sys

import numpy as np

from sifem import combiner as cb
from sifem.sparams import reciprocity_error, unitarity_error

RESULTS, FAILED = {}, []
REF, REFA = cb.REF2D["pec"], cb.REF2D["al"]


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 20.{key}  {quantity}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"20.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def ls_order(h, err):
    return float(np.polyfit(np.log(h), np.log(np.abs(err)), 1)[0])


dec = lambda e: all(abs(e[i + 1]) < abs(e[i]) for i in range(len(e) - 1))
F10 = np.linspace(*cb.F_BAND, 10)
LEVELS = [1.131e-3, 0.8e-3, 0.566e-3, 0.4e-3]
unit, recip = 0.0, 0.0


def run(h, layers=1, sigma=None, mesh=None):
    if mesh is None:
        mesh = cb.make_mesh(h, layers=layers, grade=cb.GRADE_P2)
    pr = cb.make_problem(h, sigma=sigma, mesh=mesh, order=2)
    S, st, _ = cb.sweep(pr, F10)
    fr, Sr, q, hist = cb.refine_quantities(pr, F10, S, rounds=2)
    return mesh, pr, fr, Sr, q, hist, st


rows, err_f, err_db, err_ph, err_m = [], [], [], [], []
for h in LEVELS:
    mesh, pr, fr, Sr, q, hist, st = run(h)
    unit = max(unit, unitarity_error(Sr).max())
    recip = max(recip, reciprocity_error(Sr).max())
    err_f.append(q["f_cross"] - REF["f_cross"])
    err_db.append(q["dB_cross"] - REF["dB_cross"])
    err_ph.append(q["dphi_cross"] - REF["dphi_cross"])
    err_m.append(q["f_s11min"] - REF["f_s11min"])
    interp = abs(hist[-1]["f_cross"] - hist[-2]["f_cross"])
    rows.append(dict(h=h, n_tets=len(mesh.tets), n_edges=mesh.n_edges, n_dofs=pr.n_dofs,
                     n_unknowns=st["n_unknowns"], nnz_LU=st["nnz_LU"], t_factor=st["t_factor"],
                     peak_rss_MB=st["peak_rss_MB"], q=q, interp_change_Hz=interp))
    print(f"  h={h*1e3:.3f} mm: {len(mesh.tets)} tets, {pr.n_dofs} DOFs, {st['n_unknowns']} unknowns, "
          f"LU {st['nnz_LU']:.2e}, factor {st['t_factor']:.1f} s, RSS {st['peak_rss_MB']:.0f} MB | crossing "
          f"{q['f_cross']/1e9:.7f} GHz ({err_f[-1]/1e6:+.3f} MHz; last refinement moved it {interp/1e3:.1f} kHz), "
          f"{q['dB_cross']:.5f} dB ({err_db[-1]:+.5f}), dphi {q['dphi_cross']:.3f} deg ({err_ph[-1]:+.3f}), "
          f"|S11| min {q['f_s11min']/1e9:.5f} GHz ({err_m[-1]/1e6:+.2f} MHz, {q['s11min_dB']:.2f} dB)", flush=True)
    if h == LEVELS[-1]:
        mesh_fine, q_pec, sp_pec = mesh, q, cb.spline(fr, Sr)
RESULTS["levels"] = rows
o = ls_order(LEVELS[1:], err_f[1:])
print("      crossing errors (MHz): " + ", ".join(f"{e/1e6:+.3f}" for e in err_f) + f"; LS order (3 finest) {o:.2f}",
      flush=True)
check(1, "PEC crossing error (finest), |error| decreasing", f"{q_pec['f_cross']/1e9:.7f} GHz",
      f"{REF['f_cross']/1e9:.7f} GHz", abs(err_f[-1]), "<2e6 Hz and decreasing", abs(err_f[-1]) < 2e6 and dec(err_f))
check(2, "PEC crossing error, observed order (LS, 3 finest)", f"{o:.2f}", 4, abs(o - 4), ">=3", o >= 3)
check(3, "level at the crossing (finest), decreasing", f"{q_pec['dB_cross']:.5f} dB", f"{REF['dB_cross']} dB",
      abs(err_db[-1]), "<0.002 dB and decreasing", abs(err_db[-1]) < 0.002 and dec(err_db))
check(4, "phase(S12)-phase(S14) at the crossing (finest)", f"{q_pec['dphi_cross']:.3f} deg", f"{REF['dphi_cross']} deg",
      abs(err_ph[-1]), "<0.05 deg", abs(err_ph[-1]) < 0.05)
check(5, "|S11| minimum (finest)", f"{q_pec['f_s11min']/1e9:.6f} GHz", f"{REF['f_s11min']/1e9:.5f} GHz",
      abs(err_m[-1]), "<2e6 Hz", abs(err_m[-1]) < 2e6)
check(6, "PEC: max|S^H S - I|, max|S - S^T|", f"{unit:.1e}, {recip:.1e}", 0, max(unit, recip), "<1e-12",
      max(unit, recip) < 1e-12)

# aluminium on the finest mesh
_, _, fa, Sa, qa, _, _ = run(LEVELS[-1], sigma=cb.SIGMA_AL, mesh=mesh_fine)
ea_f, ea_db = qa["f_cross"] - REFA["f_cross"], qa["dB_cross"] - REFA["dB_cross"]
print(f"  aluminium, h={LEVELS[-1]*1e3:.3f} mm: crossing {qa['f_cross']/1e9:.7f} GHz ({ea_f/1e6:+.3f} MHz), "
      f"{qa['dB_cross']:.5f} dB ({ea_db:+.5f}), |S11| min {qa['f_s11min']/1e9:.5f} GHz", flush=True)
check(7, "aluminium crossing (finest); level", f"{qa['f_cross']/1e9:.7f} GHz; {qa['dB_cross']:.5f} dB",
      f"{REFA['f_cross']/1e9:.7f} GHz; {REFA['dB_cross']} dB", abs(ea_f), "<2e6 Hz; <0.005 dB",
      abs(ea_f) < 2e6 and abs(ea_db) < 0.005)
sh_f, sh_db = qa["f_cross"] - q_pec["f_cross"], qa["dB_cross"] - q_pec["dB_cross"]
rf, rdb = REFA["f_cross"] - REF["f_cross"], REFA["dB_cross"] - REF["dB_cross"]
check(8, "Al - PEC shift of the crossing; of the level", f"{sh_f/1e6:+.4f} MHz; {sh_db:+.5f} dB",
      f"{rf/1e6:+.4f} MHz; {rdb:+.5f} dB", abs(sh_f - rf), "<0.3e6 Hz; <0.002 dB",
      abs(sh_f - rf) < 0.3e6 and abs(sh_db - rdb) < 0.002)
RESULTS["aluminium"] = dict(q=qa, shift_Hz=sh_f, shift_dB=sh_db)

# 20.9 information: layers and HFSS
info = {}
for lay in (2, None):
    _, pr9, _, _, q9, _, st9 = run(LEVELS[0], layers=lay)
    info[str(lay)] = dict(f_cross=q9["f_cross"], err=q9["f_cross"] - REF["f_cross"], n_unknowns=st9["n_unknowns"])
    print(f"  info: h={LEVELS[0]*1e3:.3f} mm layers={lay}: crossing error {info[str(lay)]['err']/1e6:+.3f} MHz "
          f"(1 layer: {err_f[0]/1e6:+.3f}), {st9['n_unknowns']} unknowns", flush=True)
tol = cb.hfss_tolerance(cb.spline(fa, Sa), qa["f_cross"], qa["f_s11min"])
dH = qa["f_cross"] - cb.HFSS["f_cross"]
dHm = qa["f_s11min"] - cb.HFSS["f_s11min"]
print(f"  info: aluminium vs HFSS: crossing {dH/1e6:+.1f} MHz (HFSS tolerance +-{tol['df_cross_worst']/1e6:.0f} MHz "
      f"worst case), level {qa['dB_cross'] - cb.HFSS['dB_cross']:+.4f} dB, |S11| minimum {dHm/1e6:+.1f} MHz "
      f"(tolerance +-{tol['df_min']/1e6:.0f} MHz)", flush=True)
info["hfss"] = dict(d_cross_Hz=dH, d_s11min_Hz=dHm, tol=tol)
RESULTS["20.9_info"] = info
with open("out/check_20.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1, default=float)
print(f"check 20: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
