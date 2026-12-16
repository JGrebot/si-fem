"""Check 13 (PLAN.md): the WR42 combiner with aluminium walls, i.e. the HFSS tutorial's own model, and
the wall loss against the power-loss perturbation estimate.

The HFSS model (tutorial pp. 5-2 to 5-6, 6-3 to 6-5): finite-conductivity boundary, library
aluminium sigma = 3.8e7 S/m, on the bottom and side faces; perfect-E symmetry plane on top (z = 85
mil); four TE10 wave ports (numbering of ``sifem.combiner``: 1, 3 at x = -944 mil, 2, 4 at x = 1562
mil, 1 and 2 at y < 0); 15 adaptive passes with Max Delta S = 0.005; discrete sweep 19.5-20.4 GHz,
step 10 MHz. Ours: the same boundary conditions with ``fem3d.ImpedanceWall`` (Leontovich condition,
Z_s = (1 + j) sqrt(w mu0 / 2 sigma), fem3d section 9) on every face except ports and lid; the
corner-graded mesh family of check 12 (``combiner.GRADE``) instead of adaptivity.

(a) Like-for-like comparison. On each level h = 1.131, 0.8, 0.566 mm the PEC and the aluminium model
are solved on the SAME mesh (10 points at 100 MHz plus direct solves at the spline estimates of the
crossing and the |S11| minimum, the procedure validated in check 12.12), giving per level the
aluminium values and the shift aluminium - PEC. The finest level of check 12 (0.4 mm, 457k edges,
4.4 GB with PEC) does not fit the memory cap with the extra wall unknowns, so two estimates are
reported: the direct aluminium values with their own Richardson bound (3 levels), and the answer
"PEC on the four levels of check 12 (Richardson, same meshes; the 0.4 mm PEC solve is repeated here)
+ shift", the shift being a small perturbation whose change between the two finest levels is taken
as its bound (added to the PEC bound).

(b) PLAN.md check-13 target: the power absorbed by the walls in the lossy solve,
1 - sum_m |S_mq|^2 per excitation q, against the first-order perturbation estimate
(1/2) R_s oint |H_t|^2 dS evaluated with the PEC field on the same mesh (the "power-loss method";
R_s = Re Z_s). The difference is second order in R_s plus the mismatch of the wall-induced field
change, both tiny for aluminium; but H_t from Whitney elements is constant per tetrahedron (O(h)) and
singular at the 270 deg corners (|H| ~ r^(-1/3), integrable), so the discretisation error of the
estimate is what the 10 % target tests. Two meshes (0.8 and 0.566 mm), at 20 GHz, worst excitation.

(c) The HFSS tolerance Max Delta S = 0.005 translated into frequency (``combiner.hfss_tolerance``,
and from the tutorial's slopes -0.060 / +0.061 dB per 100 MHz) is printed next to every HFSS
difference; HFSS's numbers are also read on its 10 MHz grid (+- 5 MHz).

Sub-checks (targets fixed before running):
  13.1  wall loss vs perturbation, 0.8 mm: max_q |P_lossy - P_pert| / P_lossy < 10 %
  13.2  the same, 0.566 mm                                                   < 10 %
  13.3  consistency: Solution.wall_loss = 1 - sum |S_mq|^2 (round-off)       < 1e-9 (absolute, W)
  13.4  lossy S reciprocal (< 1e-6) and passive (sigma_max <= 1 + 1e-9), all solves
  13.5  aluminium crossing frequency vs HFSS 19.94 GHz: < 0.5 %; deviation also given in units of
        the HFSS tolerance
  13.6  aluminium |S11| minimum vs HFSS 20.04 GHz: < 0.5 % (and interior to the band)
  13.7  aluminium |S12| = |S14| at the crossing vs HFSS -3.09 dB: within the HFSS tolerance in dB,
        20 log10(1 + 0.005/0.70) = 0.062 dB
  13.8  wall-loss deficit at the crossing (aluminium - PEC, dB) vs the study note's 0.03 dB estimate
        (a straight-guide formula times the device length): within a factor 2 (0.015-0.06 dB)
Against the independent 2D H-plane reference (check 17, ``combiner.REF2D``: aluminium crossing
19.8833256 GHz, -3.08854 dB, |S11| minimum 20.00592 GHz; PEC 19.8857413 GHz, -3.05252 dB,
20.00814 GHz); per-level errors of the aluminium values, the PEC values and the shift are printed.
Targets fixed on 16 Dec before the full run (after a coarse smoke test only):
  13.9  our aluminium crossing vs reference: rel. < 1e-3
  13.10 our aluminium |S11|-minimum frequency vs reference: rel. < 1e-3
  13.11 our aluminium level at the crossing vs reference: < 0.01 dB
  13.12 the shift aluminium - PEC on the finest level vs the reference shift (-2.416 MHz,
        -0.0360 dB): within 0.3 MHz and 0.003 dB

Run: MEM=6000M sh tools/remote.sh python checks/check_13_combiner_wall_loss.py
"""
import json
import os
import sys
import time

import numpy as np

from sifem import combiner as cb
from sifem.fem3d import surface_impedance, wall_faces
from sifem.sparams import absorbed_power, reciprocity_error, sigma_max

RESULTS, FAILED = {}, []
T0 = time.perf_counter()


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 13.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"13.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def richardson(h, q):
    """As in check 12: (q_ext, bound, p, asymptotic) from the three finest levels."""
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


LEVELS = [1.131e-3, 0.8e-3, 0.566e-3]
if os.environ.get("CHECK13_SMOKE"):
    LEVELS = [2.0e-3, 1.6e-3, 1.131e-3]
F10 = np.linspace(*cb.F_BAND, 10)
F20 = 20e9
KEYS = ["f_cross", "dB_cross", "dphi_cross", "f_s11min", "s11min_dB"]

levels, rec, pas, cons = [], 0.0, 0.0, 0.0
for il, h in enumerate(LEVELS):
    mesh = cb.make_mesh(h, grade=cb.GRADE)
    row = dict(h=h, n_edges=mesh.n_edges)
    for model, sigma in (("pec", None), ("al", cb.SIGMA_AL)):
        pr = cb.make_problem(h, sigma=sigma, mesh=mesh)
        S, st, _ = cb.sweep(pr, F10)
        fr, Sr, q, hist = cb.refine_quantities(pr, F10, S, rounds=2)
        row[model] = dict(q=q, stats={k: float(v) for k, v in st.items()}, n_free=len(pr.free))
        if sigma is not None:
            rec = max(rec, float(reciprocity_error(Sr).max()))
            pas = max(pas, float((sigma_max(Sr) - 1).max()))
        print(f"level {il} h={h*1e3:.3f} mm {model}: {mesh.n_edges} edges, {len(pr.free)} free, LU "
              f"{st['nnz_LU']:.2e}, {st['t_factor']:.1f} s/freq, RSS {st['peak_rss_MB']:.0f} MB; "
              f"f_cross {q['f_cross']/1e9:.5f} GHz ({q['dB_cross']:.4f} dB, dphi "
              f"{q['dphi_cross']:.2f}), |S11| min {q['f_s11min']/1e9:.5f} GHz ({q['s11min_dB']:.2f} dB, "
              f"interior {q['s11min_interior']})", flush=True)
        # (b) wall loss at 20 GHz on the two finest levels
        if il >= 1:
            sol = pr.solve(F20, keep_fields=True)
            if sigma is None:
                walls = wall_faces(mesh, *[p.faces for p in pr.ports], cb.lid_faces(mesh))
                Rs = lambda f: surface_impedance(f, cb.SIGMA_AL).real
                row["P_pert"] = sol.wall_loss_perturbation(walls, Rs)
            else:
                P_abs = absorbed_power(sol.S)
                row["P_lossy"] = P_abs
                cons = max(cons, float(np.abs(sol.wall_loss() - P_abs).max()))
            del sol
        del pr
    for k in KEYS:
        row[f"shift_{k}"] = row["al"]["q"][k] - row["pec"]["q"][k]
    levels.append(row)
    del mesh

# ------------------------------------------------------------------------------------------------
print("\nconvergence (aluminium values, and shift aluminium - PEC)", flush=True)
hs = [L["h"] for L in levels]
conv = {}
for k in KEYS:
    va = [L["al"]["q"][k] for L in levels]
    vs = [L[f"shift_{k}"] for L in levels]
    qa = richardson(hs, va)
    conv[k] = dict(al=va, shift=vs, al_ext=qa, shift_finest=vs[-1], shift_bound=abs(vs[-1] - vs[-2]))
    print(f"  {k:10s} Al " + " ".join(f"{v:.6g}" for v in va) + f"  -> {qa[0]:.6g} +- {qa[1]:.2g} "
          f"(p={qa[2]:.2f}{'' if qa[3] else ', not asymptotic'});  shift " +
          " ".join(f"{v:+.4g}" for v in vs), flush=True)
RESULTS["convergence"] = conv

# PEC on the finest level of check 12 (same deterministic mesh), then PEC answer + shift
if not os.environ.get("CHECK13_SMOKE"):
    h4 = 0.4e-3
    pr = cb.make_problem(h4, grade=cb.GRADE)
    S, st, _ = cb.sweep(pr, F10)
    _, _, q4, _ = cb.refine_quantities(pr, F10, S, rounds=2)
    print(f"PEC level h=0.400 mm: {pr.mesh.n_edges} edges, RSS {st['peak_rss_MB']:.0f} MB; f_cross "
          f"{q4['f_cross']/1e9:.5f}, |S11| min {q4['f_s11min']/1e9:.5f} GHz", flush=True)
    del pr
    pec_h, pec_q = hs + [h4], [[L["pec"]["q"][k] for L in levels] + [q4[k]] for k in KEYS]
else:
    pec_h, pec_q = hs, [[L["pec"]["q"][k] for L in levels] for k in KEYS]
answer = {}
for k, vals in zip(KEYS, pec_q):
    pe = richardson(pec_h, vals)
    answer[k] = dict(value=pe[0] + conv[k]["shift_finest"], bound=pe[1] + conv[k]["shift_bound"],
                     source=f"PEC levels {', '.join(f'{x*1e3:.3g}' for x in pec_h)} mm "
                            f"(p={pe[2]:.2f}{'' if pe[3] else ', not asymptotic'}) + Al-PEC shift",
                     pec=pe[0], pec_bound=pe[1], pec_values=vals,
                     al_direct=conv[k]["al_ext"][0], al_direct_bound=conv[k]["al_ext"][1])
RESULTS["answer"] = answer
for k in KEYS:
    a = answer[k]
    print(f"  answer {k}: {a['value']:.6g} +- {a['bound']:.2g} ({a['source']})", flush=True)

# (c) the HFSS tolerance in frequency, from our finest aluminium spline and from the tutorial's slopes
g_note = 10 ** (cb.HFSS["dB_cross"] / 20) * np.log(10) / 20 * (0.060 + 0.061) / 100e6
tol_note = dict(one=0.005 / g_note, worst=0.01 / g_note)
mesh = cb.make_mesh(LEVELS[-1], grade=cb.GRADE)
pr = cb.make_problem(LEVELS[-1], sigma=cb.SIGMA_AL, mesh=mesh)
fa = sorted({*F10, answer["f_cross"]["value"], answer["f_s11min"]["value"]})
Sa, _, _ = cb.sweep(pr, fa)
sp = cb.spline(fa, Sa)
tol = cb.hfss_tolerance(sp, answer["f_cross"]["value"], answer["f_s11min"]["value"])
RESULTS["hfss_tolerance"] = dict(ours=tol, from_tutorial_slopes=tol_note)
# what our curves look like on HFSS's 10 MHz grid (how HFSS's numbers were read)
grid = np.round(np.arange(19.5e9, 20.4e9 + 1, 10e6), -6)
Sg = sp(grid)
gg = np.abs(Sg[:, 0, 1]) - np.abs(Sg[:, 0, 3])
kx = int(np.flatnonzero(np.sign(gg[:-1]) != np.sign(gg[1:]))[0])
grid_cross = grid[kx] if abs(gg[kx]) < abs(gg[kx + 1]) else grid[kx + 1]
grid_min = grid[int(np.argmin(np.abs(Sg[:, 0, 0])))]
print(f"HFSS Max Delta S = 0.005: crossing +-{tol_note['one']/1e6:.0f} MHz (one entry) / "
      f"+-{tol_note['worst']/1e6:.0f} MHz (worst) from the tutorial's slopes, ours +-"
      f"{tol['df_cross_one']/1e6:.0f} / +-{tol['df_cross_worst']/1e6:.0f} MHz; |S11| minimum +-"
      f"{tol['df_min']/1e6:.0f} MHz. On the 10 MHz grid our aluminium curves give crossing "
      f"{grid_cross/1e9:.2f} GHz and |S11| minimum {grid_min/1e9:.2f} GHz.", flush=True)
RESULTS["grid_readings"] = dict(cross=float(grid_cross), s11min=float(grid_min))

# ------------------------------------------------------------------------------------------------
for key, il in ((1, 1), (2, 2)):
    L = levels[il]
    rel = np.abs(L["P_lossy"] - L["P_pert"]) / L["P_lossy"]
    print(f"    h={L['h']*1e3:.3f} mm, 20 GHz: absorbed (lossy) " + ", ".join(f"{p:.4e}" for p in L["P_lossy"])
          + " W; perturbation " + ", ".join(f"{p:.4e}" for p in L["P_pert"]) + " W", flush=True)
    check(key, f"wall loss lossy vs perturbation (h={L['h']*1e3:.3f} mm), worst excitation",
          f"{rel.max()*100:.2f} %", "perturbation", rel.max(), "<10 %", rel.max() < 0.1)
    RESULTS[f"wall_loss_h{L['h']}"] = dict(lossy=L["P_lossy"].tolist(), pert=L["P_pert"].tolist())
check(3, "Solution.wall_loss vs 1 - sum|S|^2", f"{cons:.2e}", 0, cons, "<1e-9", cons < 1e-9)
check(4, "lossy S: max|S - S^T|, max sigma_max - 1", f"{rec:.1e}, {pas:.1e}", 0, max(rec, pas, 0),
      "<1e-6, <=1e-9", rec < 1e-6 and pas <= 1e-9)

a = answer["f_cross"]
e = abs(a["value"] - cb.HFSS["f_cross"])
check(5, "Al crossing f (GHz)", f"{a['value']/1e9:.4f} +- {a['bound']/1e9:.4f} ({a['source']})", 19.94,
      e / cb.HFSS["f_cross"], f"<0.5 %; diff = {e/1e6:.1f} MHz = {e/tol_note['one']:.2f} x HFSS tol",
      e / cb.HFSS["f_cross"] < 5e-3)
a = answer["f_s11min"]
e = abs(a["value"] - cb.HFSS["f_s11min"])
interior = levels[-1]["al"]["q"]["s11min_interior"]
check(6, "Al |S11| minimum f (GHz)", f"{a['value']/1e9:.4f} +- {a['bound']/1e9:.4f}", 20.04,
      e / cb.HFSS["f_s11min"], f"<0.5 % and interior; diff = {e/1e6:.1f} MHz = "
      f"{e/tol['df_min']:.2f} x HFSS tol", e / cb.HFSS["f_s11min"] < 5e-3 and interior)
a = answer["dB_cross"]
tol_dB = 20 * np.log10(1 + 0.005 / 0.70)
e = abs(a["value"] - cb.HFSS["dB_cross"])
check(7, "Al |S12|=|S14| at the crossing (dB)", f"{a['value']:.4f} +- {a['bound']:.4f}", -3.09, e,
      f"<{tol_dB:.3f} dB (HFSS tol)", e < tol_dB)
d = -conv["dB_cross"]["shift_finest"]
check(8, "wall-loss deficit at the crossing (PEC - Al, dB)", f"{d:.4f}", "0.03 (note's estimate)",
      abs(d - 0.03), "0.015-0.06", 0.015 <= d <= 0.06)

# against the 2D reference (check 17)
RP, RA = cb.REF2D["pec"], cb.REF2D["al"]
print("\nerrors against the 2D reference (check 17), per level h = "
      + ", ".join(f"{L['h']*1e3:.3f}" for L in levels) + " mm (graded):", flush=True)
for key, sc, unit in [("f_cross", 1e-6, "MHz"), ("dB_cross", 1, "dB"), ("f_s11min", 1e-6, "MHz")]:
    ea = [L["al"]["q"][key] - RA[key] for L in levels]
    ep = [L["pec"]["q"][key] - RP[key] for L in levels]
    es = [L[f"shift_{key}"] - (RA[key] - RP[key]) for L in levels]
    print(f"  {key:9s} Al " + " ".join(f"{e*sc:+.4g}" for e in ea) + f" | PEC " +
          " ".join(f"{e*sc:+.4g}" for e in ep) + f" | shift " + " ".join(f"{e*sc:+.3g}" for e in es)
          + f" {unit} (reference shift {(RA[key]-RP[key])*sc:+.4g})", flush=True)
    RESULTS[f"vs_reference_{key}"] = dict(al=ea, pec=ep, shift=es)
for key, k, quantity, tgt, rel in [(9, "f_cross", "Al crossing f", 1e-3, True),
                                   (10, "f_s11min", "Al |S11|-minimum f", 1e-3, True),
                                   (11, "dB_cross", "Al level at the crossing (dB)", 0.01, False)]:
    v = answer[k]["value"]
    e = abs(v - RA[k]) / (RA[k] if rel else 1)
    check(key, f"{quantity}: our answer vs 2D reference", f"{v:.7g} +- {answer[k]['bound']:.2g}",
          f"{RA[k]:.7g}", e, f"<{tgt:g}" + (" (rel.)" if rel else " dB"), e < tgt)
ds_f = abs(conv["f_cross"]["shift_finest"] - (RA["f_cross"] - RP["f_cross"]))
ds_d = abs(conv["dB_cross"]["shift_finest"] - (RA["dB_cross"] - RP["dB_cross"]))
check(12, "Al - PEC shift (finest) vs reference shift: crossing (MHz), level (dB)",
      f"{conv['f_cross']['shift_finest']/1e6:+.3f}, {conv['dB_cross']['shift_finest']:+.4f}",
      f"{(RA['f_cross']-RP['f_cross'])/1e6:+.3f}, {RA['dB_cross']-RP['dB_cross']:+.4f}", ds_f,
      "<0.3 MHz and <0.003 dB", ds_f < 0.3e6 and ds_d < 0.003)

RESULTS["levels"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in L.items()}
                     for L in levels]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


with open("out/check_13.json", "w") as fh:
    json.dump(_clean(RESULTS), fh, indent=1)
print(f"total {time.perf_counter()-T0:.0f} s", flush=True)
sys.exit(1 if FAILED else 0)
