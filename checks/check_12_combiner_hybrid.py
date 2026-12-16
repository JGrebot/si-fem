"""Check 12 (PLAN.md): hybrid behaviour of the 20 GHz WR42 combiner (PEC walls), converged under mesh
refinement, then compared with the HFSS tutorial (study note docs/vendor/notes/hfss_waveguide_combiner).

Model: see ``sifem.combiner`` and check 11 (half-height prism, PEC lid = symmetry plane, PEC walls,
air, four TE10 waveports, integration lines z = 0 -> 85 mil at mid-face, same direction at all ports).

Port numbering: the tutorial's, read from its screenshots (Ansys tutorial, pages 5-13 to 5-16, PDF
pages 56-58, the highlighted port faces located with the drawn X/Y axes against the vertex table):
port 1 at (-944, -920), port 3 at (-944, +920), port 2 at (1562, -473), port 4 at (1562, +473) mil.
1 and 3 at one end, 2 and 4 at the other, 1 and 2 on the same half (y < 0); 2 and 4 inputs, 1 the
combined output, 3 isolated. The study note's TikZ outline has the two ends swapped; a first run of
this check followed the note, found no |S11| minimum in the band, and found the HFSS minimum
(20.04 GHz) on the reflection of the x = -944 mil end instead, which is what led to the screenshots.
S is in label order: S[i-1, j-1] = S_ij.

How the phase of S depends on these choices. Each port mode is normalised to 1 W with the voltage
on its integration line real positive; lines all point +z, so every mode has E_z > 0 on its line.
Flipping one line flips the sign of a row and a column of S. phase(S12) - phase(S14) shares port 1
(its sign cancels) and compares the mirror-image ports 2 and 4 with lines in the same direction: it
is a property of the device. Expected sign, rederived for this numbering (``combiner`` section 3):
2 -> 1 stays on the lower half (through), 4 -> 1 crosses the slot (coupled); with the even/odd
(TE10-like / TE20-like) decomposition in the slot region the coupled wave is -j tan((theta_e -
theta_o)/2) times the through wave, i.e. it lags by a quarter period at the 3 dB point, so
phase(S12) - phase(S14) = +90 deg with e^{+jwt}. conj(S) (e^{-jwt}) would give -90 deg, so this sign
is also the test of the convention.

Convergence study. Isotropic unstructured meshes h = 1.131, 0.8, 0.566, 0.4 mm (ratio sqrt 2), graded
around the vertical edges of the re-entrant corners (``combiner.make_mesh``, parameters GRADE below:
size factor x h within r_in x h, rising to h at r_out x h; radii proportional to h, so the levels form
a self-similar family). Why: at a 270 deg corner E_z ~ r^(2/3), its gradient (H) ~ r^(-1/3); on
uniform meshes this singularity limits the convergence and, with unstructured-mesh noise, made the
level-to-level changes of f_cross non-monotone (-15, -7, -17 MHz) in the first run. The Richardson
ratio r is the nominal sqrt 2 (mean edge lengths are skewed by the graded zones). On the first
three levels the sweep is the tutorial's 91 points (19.5-20.4 GHz, 10 MHz); on the finest, 10 points
(100 MHz) plus 2 rounds of direct solves at the estimated crossing and S11 minimum (spline root /
minimum of the complex cubic spline of S, then re-estimate; the change in the last round is the
interpolation error). The 10-point procedure is validated on the 0.566 mm level against its own
91-point sweep (sub-check 12.12). For every quantity: values per level, changes between levels, the
observed order p from the three finest levels and the Richardson extrapolation
q_ext = q3 + (q3 - q2) / (r^p - 1) (r = ratio of mean edge lengths), with the error bound
|q_ext - q3|; if the two changes differ in sign or p is outside [0.5, 4], the finest value is used
with the bound 2 |q3 - q2| (flagged "not asymptotic"). "Our answer" is q_ext with that bound.

Sub-checks (targets fixed before running; the qualitative bounds of 12.8 and 12.10 were set after a
single coarse-mesh probe at 20 GHz had shown |S11| ~ 0.1, i.e. "small" means below -14 dB):
  12.1  crossing frequency of |S12| and |S14|: |f_ours - 19.94 GHz| / 19.94 GHz < 0.5 %
  12.2  its discretisation error bound < 0.1 % (so the comparison at 0.5 % is meaningful)
  12.3  frequency of the |S11| minimum: within 0.5 % of 20.04 GHz
  12.4  its discretisation error bound < 0.1 %, and the minimum interior to the band on the finest
        mesh (added after the smoke test, where the minimum sat at the band edge and the "bound" was
        a meaningless 0: this makes the check stricter)
  12.3D diagnosis line (not a pass/fail check): the |S22| minimum (reflection at the x = 1562 mil
        end, the inputs), printed for information; with the note's (swapped) numbering this was the
        reflection that had no minimum in the band.
  12.5  |S12| = |S14| at the crossing, in dB, in [-3.09, -3.0103]: above HFSS's lossy-wall value,
        and at most -10 log10(2) (energy: 2|S12|^2 = 1 - |S11|^2 - |S13|^2 for PEC walls)
  12.6  quadrature: phase(S12) - phase(S14) at the crossing positive (sign) and within 5 deg of +90
  12.7  mirror symmetry y -> -y at 20 GHz (finest): max(|S32 - S14|, |S34 - S12|, |S33 - S11|,
        |S44 - S22|) < 1e-2 (the unstructured mesh is not mirror symmetric: discretisation error)
  12.8  structure at 20 GHz (finest): all 8 transmissions |S_ij| (i in {1,3}, j in {2,4}) in
        [0.65, 0.75]; reflections |S_ii| < 0.2; isolation |S13|, |S24| < 0.1
  12.9  energy balance per column at 20 GHz: max_j |sum_i |S_ij|^2 - 1| < 1e-6 (PEC; breakdown printed)
  12.10 superposition at 20 GHz, 1 W into each of ports 2 and 4, a4 = a2 e^{j phi}:
        phi = +90: P1 > 0.97 x 2 W and P3 < 1e-3 x 2 W; phi = -90: the same with 1 and 3 swapped;
        phi = 0: |P1 - P3| / (P1 + P3) < 0.1; phi = 45: P1 > P3 > 0.05 W
  12.11 field map, phi = +90 at 20 GHz on the lid: max |E| in the straight section of arm 3 over the
        overall max |E| < 0.6 % (HFSS: "below 0.6 % of the peak")
  12.12 10-point + refinement procedure vs the 91-point sweep (0.566 mm): |df_cross|, |df_s11min|,
        |df_s22min| < 1 MHz
  12.13 consistency: port amplitudes read from the superposed field equal a + S a (< 1e-9)

Against the independent 2D H-plane reference (check 17, ``combiner.REF2D``; exact reduction of this
z-invariant problem, P2/P3, graded, 10-mode ports, crossing known to +-0.3 kHz). Added on 16 Dec,
before the graded run, after the uniform-mesh run had shown crossing errors of +82.8, +67.6, +60.4,
+43.5 MHz (order ~0.6) and a Richardson bound (34 MHz) that did not contain the reference. The
per-level errors and the observed orders (graded, and the uniform ones for comparison) are printed;
targets fixed now:
  12.14 finest-mesh crossing frequency vs reference: rel. error < 1e-3
  12.15 the reported discretisation bound of f_cross contains the reference: |f_ours - f_ref| <= bound
  12.16 finest-mesh |S11|-minimum frequency vs reference: rel. error < 1e-3
  12.17 finest-mesh level at the crossing vs reference: < 0.01 dB
  12.18 finest-mesh phase(S12) - phase(S14) at the crossing vs reference: < 0.5 deg
  12.19 grading restores the convergence order: observed order of the crossing error between the two
        finest levels >= 1.5

Outputs: out/check_12.json, out/m3b_combiner.s4p (0.566 mm mesh, 91 points, all direct solves),
figures/m3b_geometry.png, figures/m3b_sparams.png, figures/m3b_field.png.

Run: MEM=6000M sh tools/remote.sh python checks/check_12_combiner_hybrid.py
(CHECK12_SMOKE=1 runs the same code on coarser levels, for testing the script only.)
"""
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

from sifem import combiner as cb
from sifem.sparams import read_touchstone, unitarity_error, write_touchstone

RESULTS, FAILED = {}, []
T0 = time.perf_counter()


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 12.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"12.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def richardson(h, q):
    """(q_ext, bound, p, asymptotic) from the three finest levels (h decreasing)."""
    h, q = np.asarray(h[-3:], float), np.asarray(q[-3:], float)
    d1, d2 = q[1] - q[0], q[2] - q[1]
    r = np.sqrt((h[0] / h[1]) * (h[1] / h[2]))
    if d1 * d2 > 0 and abs(d2) > 0:
        p = np.log(abs(d1) / abs(d2)) / np.log(r)
        if 0.5 <= p <= 4:
            qe = q[2] + d2 / (r**p - 1)
            return float(qe), float(abs(qe - q[2])), float(p), True
    else:
        p = np.nan
    return float(q[2]), float(2 * abs(d2)), float(p), False


LEVELS = [1.131e-3, 0.8e-3, 0.566e-3, 0.4e-3]
GRADE = cb.GRADE        # h/4 within h of the 270 deg corners, back to h at 4 h (set after a cost probe)
if os.environ.get("CHECK12_SMOKE"):                    # code-path test only: coarser levels
    LEVELS = [1.6e-3, 1.131e-3, 0.8e-3, 0.566e-3]
F91 = np.linspace(*cb.F_BAND, 91)
F10 = F91[::10]                                        # 19.5, 19.6, ..., 20.4 GHz
F20 = 20e9
assert np.any(np.abs(F10 - F20) < 1)

levels = []
for il, h in enumerate(LEVELS):
    finest = il == len(LEVELS) - 1
    freqs = F10 if finest else F91
    pr = cb.make_problem(h, layers=None, grade=GRADE)
    print(f"level {il}: h={h*1e3:.3f} mm, {pr.mesh.summary()}, mean edge "
          f"{pr.mesh.h_mean()*1e3:.3f} mm", flush=True)
    S, st, sol20 = cb.sweep(pr, freqs, keep_fields_at=F20 if finest else None)
    fr, Sr, q, hist = cb.refine_quantities(pr, freqs, S, rounds=2)
    i20 = int(np.argmin(np.abs(freqs - F20)))
    S20 = S[i20]
    lev = dict(h=h, h_mean=pr.mesh.h_mean(), n_edges=pr.mesh.n_edges, n_freq_sweep=len(freqs),
               n_refine=len(fr) - len(freqs), q=q, hist=hist,
               S12_20=abs(S20[0, 1]), S14_20=abs(S20[0, 3]), S11_20=abs(S20[0, 0]),
               S13_20=abs(S20[0, 2]), dphi_20=float(cb.phase_diff_deg(S20[0, 1], S20[0, 3])),
               stats=st, unitarity=float(unitarity_error(Sr).max()))
    print(f"  sweep {len(freqs)} pts + {lev['n_refine']} refinement solves; "
          f"factor {st['t_factor']:.1f} s/freq, LU {st['nnz_LU']:.2e} ({st['lu_MB']:.0f} MB), "
          f"peak RSS {st['peak_rss_MB']:.0f} MB, total {time.perf_counter()-T0:.0f} s", flush=True)
    print(f"  f_cross {q['f_cross']/1e9:.5f} GHz ({q['dB_cross']:.4f} dB, dphi {q['dphi_cross']:.3f} deg)"
          f"  f_s11min {q['f_s11min']/1e9:.5f} GHz ({q['s11min_dB']:.2f} dB); refinement history "
          f"f_cross " + ", ".join(f"{x['f_cross']/1e9:.6f}" for x in hist)
          + " ; f_s11min " + ", ".join(f"{x['f_s11min']/1e9:.6f}" for x in hist), flush=True)
    lev["n_corner_graded"] = len(cb.reentrant_corners(GRADE["min_angle"])) if GRADE else 0
    if il == 0:
        lid = pr.mesh.select_plane((0, 0, cb.HEIGHT), (0, 0, 1))
        geo_tris, geo_nodes = pr.mesh.bfaces[lid], pr.mesh.nodes[:, :2].copy()
        geo_label = f"h = {h*1e3:.2f} mm, {pr.mesh.n_edges} edges"
    if il == 2:
        q91 = cb.quantities(F91, S)
        q10, _, qref10, _ = None, None, None, None
        _, _, qref10, _ = cb.refine_quantities(pr, F10, S[::10], rounds=2)
        lev["validation"] = dict(q91=q91, q10_refined=qref10)
        S_mid, F_mid = S, F91
        fn = write_touchstone("out/m3b_combiner", F91, S, z0=50.0,
                              comments="si-fem M3b: WR42 combiner (HFSS tutorial geometry), PEC walls, "
                                       f"half model, h = {h*1e3:.3f} mm. Power-wave S on 1 W TE10 modes "
                                       "(modal reference); the 50 Ohm is nominal. Port order 1..4 as "
                                       "in the HFSS tutorial (1, 3 at x = -944 mil; 2, 4 at x = 1562 "
                                       "mil; 1, 2 at y < 0).")
        f2, S2, _ = read_touchstone(fn)
        lev["touchstone_roundtrip"] = float(max(np.abs(S2 - S).max(), np.abs(f2 - F91).max() / 1e10))
        print(f"  wrote {fn}; round trip {lev['touchstone_roundtrip']:.1e}", flush=True)
    if finest:
        fine = dict(freqs=fr, S=Sr, sol=sol20, mesh=pr.mesh, S20=S20)
    levels.append(lev)
    if not finest:
        del pr

# ------------------------------------------------------------------------------------------------
print("\nconvergence (rows: levels; last: observed order, extrapolation, bound)", flush=True)
hm = [L["h"] for L in levels]                          # nominal h (ratio sqrt 2)
names = [("f_cross", 1e-9, "GHz"), ("dB_cross", 1, "dB"), ("dphi_cross", 1, "deg"),
         ("f_s11min", 1e-9, "GHz"), ("s11min_dB", 1, "dB"), ("f_s22min", 1e-9, "GHz"),
         ("s22min_dB", 1, "dB")]
extra = [("S12_20", 1, ""), ("S14_20", 1, ""), ("S11_20", 1, ""), ("S13_20", 1, ""),
         ("dphi_20", 1, "deg")]
conv = {}
for key, sc, unit in names + extra:
    vals = [(L["q"][key] if key in L["q"] else L[key]) for L in levels]
    ok = [np.isfinite(v) for v in vals]
    hv = [h for h, o in zip(hm, ok) if o]
    vv = [v for v, o in zip(vals, ok) if o]
    qe, bound, p, asym = richardson(hv, vv) if len(vv) >= 3 else (vv[-1], np.nan, np.nan, False)
    conv[key] = dict(values=vals, h_mean=hm, changes=[vals[i + 1] - vals[i] for i in range(len(vals) - 1)],
                     order=p, extrapolated=qe, bound=bound, asymptotic=asym)
    print(f"  {key:11s} " + "  ".join(f"{v*sc:.6f}" for v in vals)
          + f"   changes " + " ".join(f"{d*sc:+.2e}" for d in conv[key]["changes"])
          + f"   p={p:.2f}  ext={qe*sc:.6f} +- {bound*sc:.1e} {unit}"
          + ("" if asym else "  (not asymptotic: finest value, bound 2|last change|)"), flush=True)
RESULTS["convergence"] = conv
RESULTS["levels"] = [{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                      for k, v in L.items() if k not in ("stats",)} for L in levels]
for L, R in zip(levels, RESULTS["levels"]):
    R["stats"] = {k: float(v) for k, v in L["stats"].items()}

fx, fx_b = conv["f_cross"]["extrapolated"], conv["f_cross"]["bound"]
fm, fm_b = conv["f_s11min"]["extrapolated"], conv["f_s11min"]["bound"]
dbx = conv["dB_cross"]["extrapolated"]
dph = conv["dphi_cross"]["extrapolated"]
qf = levels[-1]["q"]
print(f"\nour answer: f_cross = {fx/1e9:.4f} +- {fx_b/1e9:.4f} GHz (finest {qf['f_cross']/1e9:.4f}); "
      f"f_s11min = {fm/1e9:.4f} +- {fm_b/1e9:.4f} GHz (finest {qf['f_s11min']/1e9:.4f}); "
      f"dB at crossing {dbx:.4f}; dphi {dph:.3f} deg", flush=True)

sp_fine = cb.spline(fine["freqs"], fine["S"])
tol = cb.hfss_tolerance(sp_fine, qf["f_cross"], qf["f_s11min"])
# the same from the tutorial's own curves: |S12|, |S14| move by -0.060 / +0.061 dB per 100 MHz
g_note = 10 ** (cb.HFSS["dB_cross"] / 20) * np.log(10) / 20 * (0.060 + 0.061) / 100e6
tol_note = dict(one=0.005 / g_note, worst=0.01 / g_note)
print(f"HFSS Max Delta S = 0.005 in frequency: crossing +-{tol_note['one']/1e6:.0f} MHz (one entry), "
      f"+-{tol_note['worst']/1e6:.0f} MHz (both, worst case) from the tutorial's slopes; ours "
      f"|g'| = {abs(tol['g_slope_per_Hz'])*1e8:.2e} per 100 MHz -> +-{tol['df_cross_one']/1e6:.0f} / "
      f"+-{tol['df_cross_worst']/1e6:.0f} MHz; |S11| minimum +-{tol['df_min']/1e6:.0f} MHz "
      f"(|dS11/df| = {tol['S11_slope_per_Hz']*1e8:.3f} per 100 MHz). HFSS values are also read on a "
      f"10 MHz grid (+-5 MHz).", flush=True)
RESULTS["hfss_tolerance"] = dict(ours=tol, from_tutorial_slopes=tol_note)
e = abs(fx - cb.HFSS["f_cross"]) / cb.HFSS["f_cross"]
check(1, "crossing |S12|=|S14| f (GHz, extrapolated)", f"{fx/1e9:.4f}", 19.94, e, "<0.5 % (rel.)",
      e < 5e-3)
check(2, "discretisation bound of f_cross (rel.)", f"{fx_b/1e9:.5f} GHz", 0, fx_b / fx, "<1e-3",
      fx_b / fx < 1e-3)
e = abs(fm - cb.HFSS["f_s11min"]) / cb.HFSS["f_s11min"]
check(3, "|S11| minimum f (GHz, extrapolated)", f"{fm/1e9:.4f}", 20.04, e, "<0.5 % (rel.)",
      e < 5e-3 and qf["s11min_interior"])
check(4, "discretisation bound of f_s11min (rel.; minimum interior?)",
      f"{fm_b/1e9:.5f} GHz (interior: {qf['s11min_interior']})", 0, fm_b / fm,
      "<1e-3 and interior", fm_b / fm < 1e-3 and qf["s11min_interior"])
f2m, f2m_b = conv["f_s22min"]["extrapolated"], conv["f_s22min"]["bound"]
e = abs(f2m - cb.HFSS["f_s11min"]) / cb.HFSS["f_s11min"]
print(f"DIAGNOSIS 12.3D  |S22| minimum f (x = 1562 mil end; GHz, extrapolated)  value={f2m/1e9:.4f} "
      f"+- {f2m_b/1e9:.4f} (finest {qf['f_s22min']/1e9:.4f}, {qf['s22min_dB']:.2f} dB, interior "
      f"{qf['s22min_interior']})  reference=20.04 (HFSS |S11|)  error={e:.3e}  "
      f"(|S11| at the x = -944 mil end: min {qf['s11min_dB']:.2f} dB at {qf['f_s11min']/1e9:.4f} GHz)",
      flush=True)
RESULTS["12.3D"] = dict(f_s22min=f2m, bound=f2m_b, rel_error_vs_hfss_s11min=e, finest=qf["f_s22min"])
ub = -10 * np.log10(2)
check(5, "|S12|=|S14| at the crossing (dB, extrapolated)", f"{dbx:.4f}", "[-3.09, -3.0103]",
      abs(dbx - ub), "in [-3.09, -3.0103]", -3.09 <= dbx <= ub + 1e-9)
check(6, "phase(S12)-phase(S14) at the crossing (deg)", f"{dph:.3f} (finest {qf['dphi_cross']:.3f})",
      "+90", abs(dph - 90), "sign + and |dev| < 5 deg",
      dph > 0 and qf["dphi_cross"] > 0 and abs(dph - 90) < 5)

S20 = fine["S20"]
sym = max(abs(S20[2, 1] - S20[0, 3]), abs(S20[2, 3] - S20[0, 1]), abs(S20[2, 2] - S20[0, 0]),
          abs(S20[3, 3] - S20[1, 1]))
check(7, "mirror symmetry at 20 GHz max|S32-S14|,|S34-S12|,..", f"{sym:.3e}", 0, sym, "<1e-2",
      sym < 1e-2)
T = np.abs(S20[np.ix_([0, 2], [1, 3])])
R = np.abs(np.diag(S20))
I = np.array([abs(S20[0, 2]), abs(S20[1, 3])])
ok = T.min() >= 0.65 and T.max() <= 0.75 and R.max() < 0.2 and I.max() < 0.1
print("  |S| at 20 GHz (finest):\n" + "\n".join("    " + "  ".join(f"{abs(v):.4f}" for v in row)
                                              for row in S20), flush=True)
check(8, "structure at 20 GHz: transmissions min/max, max refl, max isol",
      f"{T.min():.4f}/{T.max():.4f}, {R.max():.4f}, {I.max():.4f}", "[0.65,0.75], <0.2, <0.1",
      max(0.65 - T.min(), T.max() - 0.75, R.max() - 0.2, I.max() - 0.1, 0), "see docstring", ok)
col = (np.abs(S20) ** 2).sum(axis=0)
eb = np.abs(col - 1).max()
for j in range(4):
    p = np.abs(S20[:, j]) ** 2
    print(f"    column {j+1}: " + " + ".join(f"|S{i+1}{j+1}|^2={p[i]:.5f}" for i in range(4))
          + f" = {p.sum():.12f}", flush=True)
check(9, "energy balance per column max|sum_i|S_ij|^2 - 1|", f"{eb:.3e}", 0, eb, "<1e-6", eb < 1e-6)

# superposition (finest, 20 GHz)
sup = {}
for phi in (90, 45, 0, -90):
    P = cb.output_powers(S20, cb.drive(phi))
    sup[phi] = P
    print(f"    phi = {phi:+4d} deg: P1 = {P[0]:.5f} W, P3 = {P[2]:.3e} W, reflected P2 = {P[1]:.2e}, "
          f"P4 = {P[3]:.2e} W (of 2 W in; half model)", flush=True)
ok = (sup[90][0] > 0.97 * 2 and sup[90][2] < 2e-3 and sup[-90][2] > 0.97 * 2 and sup[-90][0] < 2e-3
      and abs(sup[0][0] - sup[0][2]) / (sup[0][0] + sup[0][2]) < 0.1 and sup[45][0] > sup[45][2] > 0.05)
check(10, "superposition +90/-90/0/45: P1(+90), P3(+90), P3(-90), split(0)",
      f"{sup[90][0]:.4f}, {sup[90][2]:.2e}, {sup[-90][2]:.4f}, "
      f"{abs(sup[0][0]-sup[0][2])/(sup[0][0]+sup[0][2]):.3f}", "see docstring", sup[90][2] / 2,
      "see docstring", ok)
RESULTS["superposition_20GHz"] = {str(k): list(map(float, v)) for k, v in sup.items()}
Sx = sp_fine(qf["f_cross"])
Px = cb.output_powers(Sx, cb.drive(90))
print(f"    at the crossing {qf['f_cross']/1e9:.4f} GHz (spline): phi=+90 P1 = {Px[0]:.5f} W, "
      f"P3 = {Px[2]:.3e} W", flush=True)

# field map
sol, mesh = fine["sol"], fine["mesh"]
maps = {}
for phi in (90, -90):
    a = cb.drive(phi)
    x = sol.x @ a
    tris, xy, E = cb.face_field(mesh, x, cb.HEIGHT)
    maps[phi] = (tris, xy, np.sqrt((np.abs(E) ** 2).sum(axis=1)), E)
    if phi == 90:
        c = cb.port_amplitudes(sol, x)
        cons = np.abs(c - (a + S20 @ a)).max()
tris, xy, magE, E = maps[90]
peak = magE.max()
in3 = cb.in_box(xy, 3)
ratio = magE[in3].max() / peak
at3 = np.abs(xy[:, 0] / cb.MIL - cb.PORT_FACES_MIL[3][0]) < 1e-6
ratio_face = magE[at3 & in3].max() / peak
transverse = np.sqrt((np.abs(E[:, :2]) ** 2).sum(axis=1)).max() / peak
print(f"    field on the lid (phi=+90, 20 GHz): peak |E| {peak:.4g} V/m; arm 3 straight section max "
      f"{ratio*100:.3f} % of peak, at the port-3 face {ratio_face*100:.3f} %; "
      f"max tangential |E| on the lid {transverse:.1e} of peak", flush=True)
check(11, "field map: max|E| in arm 3 / peak (phi=+90, 20 GHz)", f"{ratio*100:.3f} %", "<0.6 % (HFSS)",
      ratio, "<6e-3", ratio < 6e-3)
RESULTS["field_map"] = dict(peak=float(peak), ratio_arm3=float(ratio), ratio_port3_face=float(ratio_face),
                            tangential_over_peak=float(transverse))

v = levels[2]["validation"]
d1 = abs(v["q10_refined"]["f_cross"] - v["q91"]["f_cross"])
d2 = abs(v["q10_refined"]["f_s11min"] - v["q91"]["f_s11min"])
d3 = abs(v["q10_refined"]["f_s22min"] - v["q91"]["f_s22min"])
check(12, "10-pt+refine vs 91-pt (0.566 mm): |df_cross|, |df_s11min|, |df_s22min| (Hz)",
      f"{d1:.3g}, {d2:.3g}, {d3:.3g}", 0, max(d1, d2, d3), "<1e6", max(d1, d2, d3) < 1e6)
check(13, "port amplitudes of superposed field vs a + S a", f"{cons:.3e}", 0, cons, "<1e-9",
      cons < 1e-9)

# ------------------------------------------------------------------------------------------------
# against the 2D reference (check 17)
REF = cb.REF2D["pec"]
print("\nerrors against the 2D reference (check 17), per level h = "
      + ", ".join(f"{L['h']*1e3:.3f}" for L in levels) + " mm (graded):", flush=True)
ref_err = {}
for key, sc, unit in [("f_cross", 1e-6, "MHz"), ("dB_cross", 1, "dB"), ("dphi_cross", 1, "deg"),
                      ("f_s11min", 1e-6, "MHz"), ("s11min_dB", 1, "dB")]:
    err = [L["q"][key] - REF[key] for L in levels]
    orders_ = [float(np.log(abs(err[i]) / abs(err[i + 1])) / np.log(levels[i]["h"] / levels[i + 1]["h"]))
               if err[i + 1] != 0 else np.nan for i in range(len(err) - 1)]
    ref_err[key] = dict(errors=err, orders=orders_)
    print(f"  {key:11s} errors " + " ".join(f"{e*sc:+.4g}" for e in err) + f" {unit}; orders "
          + " ".join(f"{o:.2f}" for o in orders_), flush=True)
uo = [float(np.log(cb.UNIFORM_CROSS_ERR[i] / cb.UNIFORM_CROSS_ERR[i + 1]) / np.log(np.sqrt(2)))
      for i in range(3)]
print("  uniform meshes (first run): crossing errors " + " ".join(f"{e/1e6:+.1f}" for e in cb.UNIFORM_CROSS_ERR)
      + " MHz; orders " + " ".join(f"{o:.2f}" for o in uo), flush=True)
RESULTS["vs_reference"] = dict(reference=REF, graded=ref_err, uniform_cross_err=cb.UNIFORM_CROSS_ERR,
                               uniform_orders=uo)
e = abs(qf["f_cross"] - REF["f_cross"])
check(14, "finest f_cross vs 2D reference (GHz)", f"{qf['f_cross']/1e9:.5f}", f"{REF['f_cross']/1e9:.7f}",
      e / REF["f_cross"], f"<1e-3 (rel.); diff {e/1e6:.1f} MHz", e / REF["f_cross"] < 1e-3)
e = abs(fx - REF["f_cross"])
check(15, "reported bound of f_cross contains the reference", f"|diff| {e/1e6:.1f} MHz, bound "
      f"{fx_b/1e6:.1f} MHz", f"{REF['f_cross']/1e9:.7f}", e, "|diff| <= bound", e <= fx_b)
e = abs(qf["f_s11min"] - REF["f_s11min"])
check(16, "finest |S11|-minimum f vs 2D reference (GHz)", f"{qf['f_s11min']/1e9:.5f}",
      f"{REF['f_s11min']/1e9:.5f}", e / REF["f_s11min"], f"<1e-3 (rel.); diff {e/1e6:.1f} MHz",
      e / REF["f_s11min"] < 1e-3)
e = abs(qf["dB_cross"] - REF["dB_cross"])
check(17, "finest level at the crossing vs 2D reference (dB)", f"{qf['dB_cross']:.4f}", REF["dB_cross"], e,
      "<0.01 dB", e < 0.01)
e = abs(qf["dphi_cross"] - REF["dphi_cross"])
check(18, "finest phase(S12)-phase(S14) vs 2D reference (deg)", f"{qf['dphi_cross']:.3f}",
      REF["dphi_cross"], e, "<0.5 deg", e < 0.5)
o = ref_err["f_cross"]["orders"][-1]
check(19, "order of the crossing error, two finest graded levels", f"{o:.2f} (uniform: {uo[-1]:.2f})",
      2, abs(o - 2) if np.isfinite(o) else np.inf, ">=1.5", bool(np.isfinite(o) and o >= 1.5))

# ------------------------------------------------------------------------------------------------
# figures
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
xyo = cb.outline() / cb.MIL
for a_ in ax:
    a_.fill(*np.vstack([xyo, xyo[:1]]).T, color="#dbe7f5", lw=0)
    a_.plot(*np.vstack([xyo, xyo[:1]]).T, "k-", lw=1.2)
    a_.set_aspect("equal")
    a_.set_xlabel("x (mil)")
    a_.set_ylabel("y (mil)")
for lab, (xp, yp) in cb.PORT_FACES_MIL.items():
    ax[0].plot([xp, xp], [yp - 210, yp + 210], "r-", lw=3)
    ax[0].plot(xp, yp, "ko", ms=4)
    ax[0].annotate(f"port {lab}", (xp, yp), xytext=(-12 if xp < 0 else 12, 0),
                   textcoords="offset points", ha="right" if xp < 0 else "left", va="center",
                   fontsize=11)
ax[0].plot([0, 612], [0, 0], "g--", lw=1)
ax[0].annotate("coupling slot", (306, 0), xytext=(306, 230), ha="center", fontsize=9,
               arrowprops=dict(arrowstyle="->", lw=0.8))
ax[0].set_title("Outline (half height 85 mil, PEC lid); red: TE10 ports;\n"
                "dots: integration lines z = 0 -> 85 mil (all +z)", fontsize=10)
ax[0].set_xlim(-1700, 2300)
ax[1].triplot(Triangulation(geo_nodes[:, 0] / cb.MIL, geo_nodes[:, 1] / cb.MIL, geo_tris), lw=0.3,
              color="0.3")
ax[1].set_title(f"Mesh on the lid (coarsest level: {geo_label})", fontsize=10)
fig.tight_layout()
fig.savefig("figures/m3b_geometry.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
fd = np.linspace(*cb.F_BAND, 400)
Sd = sp_fine(fd)
for (i, j), c in zip([(0, 0), (1, 1), (0, 1), (0, 3)], ["C2", "C4", "C0", "C3"]):
    ax[0].plot(fd / 1e9, cb.db(Sd[:, i, j]), "-", color=c, label=f"|S{i+1}{j+1}| (h=0.4 mm)")
    ax[0].plot(F_mid / 1e9, cb.db(S_mid[:, i, j]), ":", color=c, lw=1, label=f"|S{i+1}{j+1}| (h=0.57 mm)")
    ax[0].plot(fine["freqs"] / 1e9, cb.db(fine["S"][:, i, j]), "o", color=c, ms=3)
ax[0].plot(cb.HFSS["f_cross"] / 1e9, cb.HFSS["dB_cross"], "k*", ms=11, label="HFSS crossing (lossy walls)")
ax[0].axvline(cb.HFSS["f_s11min"] / 1e9, color="k", ls="--", lw=0.8, label="HFSS |S11| min")
ax[0].set_xlabel("f (GHz)")
ax[0].set_ylabel("dB")
ax[0].set_ylim(-36, 0)
ax[0].legend(fontsize=7, ncol=2, loc="center left")
ax[0].set_title("Combiner, PEC walls: transmissions into port 1, reflections", fontsize=10)
ax[1].plot(fd / 1e9, cb.phase_diff_deg(Sd[:, 0, 1], Sd[:, 0, 3]), "C0-", label="phase(S12) - phase(S14)")
ax[1].plot(fd / 1e9, -cb.phase_diff_deg(Sd[:, 2, 1], Sd[:, 2, 3]), "C1--",
           label="-(phase(S32) - phase(S34))")
ax[1].axhline(90, color="k", lw=0.6)
ax[1].axvline(qf["f_cross"] / 1e9, color="0.5", ls=":", lw=0.8)
ax[1].set_xlabel("f (GHz)")
ax[1].set_ylabel("deg")
ax[1].legend(fontsize=8)
ax[1].set_title("Quadrature (e^{+jwt}, lines +z at all ports)", fontsize=10)
hmm = np.array(hm) * 1e3
for key, c, ref in [("f_cross", "C0", cb.HFSS["f_cross"]), ("f_s11min", "C2", cb.HFSS["f_s11min"])]:
    vals = np.array(conv[key]["values"]) / 1e9
    ax[2].plot(hmm, vals, "o-", color=c, label={"f_cross": "crossing |S12| = |S14|",
                                                 "f_s11min": "|S11| minimum"}[key])
    ax[2].errorbar([0], [conv[key]["extrapolated"] / 1e9], yerr=[conv[key]["bound"] / 1e9], fmt="s",
                   color=c, capsize=3)
    ax[2].axhline(ref / 1e9, color=c, ls="--", lw=0.8)
    ax[2].axhline(cb.REF2D["pec"][key] / 1e9, color=c, ls="-", lw=1.4, alpha=0.6)
    ax[2].axhspan(ref / 1e9 * 0.995, ref / 1e9 * 1.005, color=c, alpha=0.08)
ax[2].set_xlabel("nominal h (mm), corner-graded meshes; 0 = extrapolated")
ax[2].set_ylabel("GHz")
ax[2].legend(fontsize=8)
ax[2].set_title("Convergence; thick: 2D reference (check 17), dashed: HFSS, band: HFSS +-0.5 %",
                fontsize=9)
fig.tight_layout()
fig.savefig("figures/m3b_sparams.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
for a_, phi in zip(ax, (90, -90)):
    tris, xy, magE, _ = maps[phi]
    tri = Triangulation(xy[:, 0] / cb.MIL, xy[:, 1] / cb.MIL, tris)
    im = a_.tripcolor(tri, magE / maps[90][2].max(), shading="gouraud", cmap="inferno", vmin=0)
    a_.plot(*np.vstack([xyo, xyo[:1]]).T, "w-", lw=0.6)
    for lab, (xp, yp) in cb.PORT_FACES_MIL.items():
        a_.annotate(str(lab), (xp, yp), xytext=(-10 if xp < 0 else 10, 0), textcoords="offset points",
                    ha="center", va="center", fontsize=12)
    a_.set_aspect("equal")
    a_.set_xlim(-1150, 1760)
    a_.set_xlabel("x (mil)")
    a_.set_ylabel("y (mil)")
    P = sup[phi]
    a_.set_title(f"a4 = a2 exp(j {phi:+d} deg): P1 = {P[0]:.3f} W, P3 = {P[2]:.1e} W", fontsize=10)
fig.suptitle("|E| on the symmetry plane (lid z = 85 mil), 20 GHz, 1 W into each of ports 2 and 4 "
             "(half model), finest mesh", fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.8, label="|E| / peak (phi = +90)")
fig.savefig("figures/m3b_field.png", dpi=150, bbox_inches="tight")

RESULTS["answer"] = dict(f_cross=fx, f_cross_bound=fx_b, f_s11min=fm, f_s11min_bound=fm_b, dB_cross=dbx,
                         dphi_cross=dph, finest=qf)
RESULTS["runtime_s"] = time.perf_counter() - T0


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


with open("out/check_12.json", "w") as fh:
    json.dump(_clean(RESULTS), fh, indent=1)
print(f"total {time.perf_counter()-T0:.0f} s", flush=True)
sys.exit(1 if FAILED else 0)
