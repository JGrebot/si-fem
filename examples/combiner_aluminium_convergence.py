r"""Convergence of the combiner's 3 dB crossing frequency with ALUMINIUM walls (the HFSS tutorial's model).

Why: the README figure compares our convergence with the HFSS tutorial value (19.94 GHz). HFSS used aluminium walls
(finite conductivity, sigma = 3.8e7 S/m, on the bottom and side faces; perfect-E symmetry plane on top), so every
curve of that figure is computed here with the same walls, and every error is taken against the aluminium 2D
reference of check 17 (19.8833256 GHz, converged to < 1 kHz). One wall model on the graph: the comparison with
HFSS is direct.

Model: ``combiner.make_problem(h, sigma=SIGMA_AL, ...)``: Leontovich surface-impedance walls (fem3d section 9) on
every boundary face except the four ports and the lid z = 85 mil, which stays PEC (mid-height symmetry plane); as
check 13 (order 1) and check 20.7 (order 2).

Sequences (the three of the figure, same meshes as before, h = 1.131, 0.8, 0.566, 0.4 mm):
  p1_uniform  1st-order Nedelec, isotropic uniform meshes (``make_mesh(h)``, the uniform runs behind check 17's
              built-in 3D numbers);
  p1_graded   1st order, corner grading ``combiner.GRADE`` (h/4 within h of the 270-degree corners; check 12);
  p2_graded   2nd order, power-law corner grading ``combiner.GRADE_P2``, one structured z-layer (check 20).
On every mesh both the PEC and the aluminium problems are solved (same mesh), so that the shift aluminium - PEC can
be compared with the reference shift -2.416 MHz (a sanity check of the wall model at every level: the shift is a
small perturbation and most of the mesh error cancels in it).

Procedure per problem (as checks 13 and 20): 10 frequencies 19.5-20.4 GHz, then 2 rounds of direct solves at the
complex-cubic-spline estimates of the crossing abs(S12) = abs(S14) and of the abs(S11) minimum
(``combiner.refine_quantities``, validated in check 12.12). No value is reused from earlier runs: the check-12/13
files on disk are smoke runs, and recomputing everything with one script keeps the procedure identical.

Stages (memory: one level per process, so the LU of one level is freed before the next):
  python examples/combiner_aluminium_convergence.py run SEQ H_MM   one level (PEC then aluminium on one mesh),
                                                                   writes out/combiner_al/SEQ_H.json
  python examples/combiner_aluminium_convergence.py seq SEQ        the four levels of SEQ, each in a subprocess
  python examples/combiner_aluminium_convergence.py collect        merges out/combiner_al/*.json into
                                                                   out/combiner_al_convergence.json, prints the
                                                                   table (light, no solver)
Run (desktop, heavy), one sequence at a time:
  MEM=6000M sh tools/remote.sh python examples/combiner_aluminium_convergence.py seq p2_graded    (peak 3.8 GB)
  MEM=6000M sh tools/remote.sh python examples/combiner_aluminium_convergence.py seq p1_uniform   (peak 4.6 GB)
  MEM=9000M sh tools/remote.sh python examples/combiner_aluminium_convergence.py seq p1_graded    (peak 5.4 GB at
      0.4 mm with aluminium: 415k unknowns, LU 2.55e8; too close to a 6000M cap, see check 13)
  then (light, laptop) python examples/combiner_aluminium_convergence.py collect
Run of 16 Dec 2026: all 12 levels completed; PEC values reproduce checks 12, 13 and 20 on the same meshes.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PART = os.path.join(ROOT, "out", "combiner_al")
OUTFILE = os.path.join(ROOT, "out", "combiner_al_convergence.json")
LEVELS_MM = [1.131, 0.8, 0.566, 0.4]
SEQS = ["p1_uniform", "p1_graded", "p2_graded"]
LABELS = {"p1_uniform": "1st order, uniform", "p1_graded": "1st order, corner-graded",
          "p2_graded": "2nd order, power-law graded"}


def settings(seq):
    from sifem import combiner as cb
    return {"p1_uniform": dict(order=1, grade=None, layers=None),
            "p1_graded": dict(order=1, grade=cb.GRADE, layers=None),
            "p2_graded": dict(order=2, grade=cb.GRADE_P2, layers=1)}[seq]


def run_level(seq, h_mm):
    import gc

    import numpy as np

    from sifem import combiner as cb
    from sifem.sparams import reciprocity_error, sigma_max, unitarity_error
    s = settings(seq)
    h = h_mm * 1e-3
    F10 = np.linspace(*cb.F_BAND, 10)
    t0 = time.perf_counter()
    mesh = cb.make_mesh(h, layers=s["layers"], grade=s["grade"])
    row = dict(seq=seq, h=h, order=s["order"], grade=s["grade"], layers=s["layers"], n_tets=len(mesh.tets),
               n_edges=mesh.n_edges)
    for model, sigma in (("pec", None), ("al", cb.SIGMA_AL)):
        pr = cb.make_problem(h, sigma=sigma, mesh=mesh, order=s["order"])
        S, st, _ = cb.sweep(pr, F10)
        fr, Sr, q, hist = cb.refine_quantities(pr, F10, S, rounds=2)
        if sigma is None:
            sanity = dict(unitarity=float(unitarity_error(Sr).max()))
        else:
            sanity = dict(reciprocity=float(reciprocity_error(Sr).max()),
                          sigma_max_minus_1=float((sigma_max(Sr) - 1).max()))
        row[model] = dict(q={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in q.items()},
                          interp_change_Hz=float(abs(hist[-1]["f_cross"] - hist[-2]["f_cross"])),
                          n_freq=len(fr), n_unknowns=int(st["n_unknowns"]), nnz_LU=float(st["nnz_LU"]),
                          t_factor=float(st["t_factor"]), peak_rss_MB=float(st["peak_rss_MB"]), **sanity)
        print(f"{seq} h={h_mm:.3f} mm {model:3s}: {st['n_unknowns']} unknowns, LU {st['nnz_LU']:.2e}, "
              f"{st['t_factor']:.1f} s/freq, RSS {st['peak_rss_MB']:.0f} MB | crossing {q['f_cross']/1e9:.7f} GHz "
              f"({q['dB_cross']:.5f} dB), |S11| min {q['f_s11min']/1e9:.5f} GHz; last refinement moved the "
              f"crossing {row[model]['interp_change_Hz']/1e3:.1f} kHz; {sanity}", flush=True)
        del pr, S, Sr
        gc.collect()
    row["t_total_s"] = time.perf_counter() - t0
    os.makedirs(PART, exist_ok=True)
    with open(os.path.join(PART, f"{seq}_{h_mm:.3f}.json"), "w") as fh:
        json.dump(row, fh, indent=1)


def run_seq(seq):
    rc = 0
    for h_mm in LEVELS_MM:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "run", seq, f"{h_mm}"])
        print(f"  {seq} h={h_mm} mm: exit {r.returncode}", flush=True)
        rc = rc or r.returncode
    return rc


def collect():
    with open(os.path.join(ROOT, "out", "check_17.json")) as fh:
        c17 = json.load(fh)
    rp, ra = c17["reference_pec"], c17["reference_lossy"]
    ref = {m: {k: r[k]["value"] if isinstance(r[k], dict) else r[k] for k in ("f_cross", "dB_cross", "f_s11min")}
           for m, r in (("pec", rp), ("al", ra))}
    ref_shift = ref["al"]["f_cross"] - ref["pec"]["f_cross"]
    out = dict(reference=ref, reference_shift_Hz=ref_shift, hfss=c17["hfss"], sequences={})
    print(f"aluminium 2D reference: crossing {ref['al']['f_cross']/1e9:.7f} GHz, {ref['al']['dB_cross']:.5f} dB, "
          f"|S11| min {ref['al']['f_s11min']/1e9:.5f} GHz; reference shift Al - PEC {ref_shift/1e6:+.3f} MHz")
    print(f"{'sequence':28s} {'h mm':>6s} {'Al crossing err':>16s} {'level err':>10s} {'S11min err':>11s} "
          f"{'PEC err':>10s} {'Al-PEC shift':>13s} {'unknowns Al':>11s} {'RSS MB':>7s}")
    for seq in SEQS:
        rows = []
        for h_mm in LEVELS_MM:
            p = os.path.join(PART, f"{seq}_{h_mm:.3f}.json")
            if not os.path.exists(p):
                print(f"{LABELS[seq]:28s} {h_mm:6.3f}  (missing)")
                continue
            with open(p) as fh:
                L = json.load(fh)
            qa, qp = L["al"]["q"], L["pec"]["q"]
            r = dict(h_mm=h_mm, f_cross_al=qa["f_cross"], err_al_MHz=(qa["f_cross"] - ref["al"]["f_cross"]) / 1e6,
                     err_dB_al=qa["dB_cross"] - ref["al"]["dB_cross"],
                     err_s11min_al_MHz=(qa["f_s11min"] - ref["al"]["f_s11min"]) / 1e6,
                     f_cross_pec=qp["f_cross"], err_pec_MHz=(qp["f_cross"] - ref["pec"]["f_cross"]) / 1e6,
                     shift_MHz=(qa["f_cross"] - qp["f_cross"]) / 1e6,
                     shift_dB=qa["dB_cross"] - qp["dB_cross"],
                     n_unknowns_al=L["al"]["n_unknowns"], peak_rss_MB_al=L["al"]["peak_rss_MB"],
                     n_unknowns_pec=L["pec"]["n_unknowns"], peak_rss_MB_pec=L["pec"]["peak_rss_MB"],
                     interp_change_kHz_al=L["al"]["interp_change_Hz"] / 1e3, raw=L)
            rows.append(r)
            print(f"{LABELS[seq]:28s} {h_mm:6.3f} {r['err_al_MHz']:+13.4f} MHz {r['err_dB_al']:+10.5f} "
                  f"{r['err_s11min_al_MHz']:+8.3f} MHz {r['err_pec_MHz']:+10.4f} {r['shift_MHz']:+9.3f} MHz "
                  f"{r['n_unknowns_al']:11d} {r['peak_rss_MB_al']:7.0f}")
        out["sequences"][seq] = dict(label=LABELS[seq], levels=rows)
    hf = c17["hfss"]
    out["hfss_err_vs_al_ref_MHz"] = (hf["values"]["f_cross"] - ref["al"]["f_cross"]) / 1e6
    print(f"HFSS tutorial: {hf['values']['f_cross']/1e9:.2f} GHz, error vs the aluminium reference "
          f"{out['hfss_err_vs_al_ref_MHz']:+.1f} MHz (its tolerance +-{hf['df_one_entry']:.1f} MHz one S entry, "
          f"+-{hf['df_both']:.1f} MHz worst case)")
    with open(OUTFILE, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUTFILE)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        run_level(a[1], float(a[2]))
    elif a and a[0] == "seq":
        sys.exit(run_seq(a[1]))
    elif a and a[0] == "collect":
        collect()
    else:
        print(__doc__)
        sys.exit(2)
