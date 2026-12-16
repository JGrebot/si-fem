r"""Check 3: internal impedance of a round copper wire, R(f) and L_int(f), against the exact Bessel solution.

Reference (exact, MQS, e^{+j omega t}; `sifem.eddy.wire_internal_impedance`):

    Z_int = k J0(k a) / (2 pi a sigma J1(k a)),   k = (1 - j)/delta,   delta = sqrt(2/(omega mu0 sigma)),

R = Re Z_int, L_int = Im Z_int / omega; at DC R0 = 1/(sigma pi a^2), L_int = mu0/(8 pi).

Model: wire of radius a = 0.5 mm, sigma = 5.8e7 S/m, in an air disk of radius b = 2a with A = 0 on r = b (an ideal
return current sheet: a lossless coax shield). Current 1 A. The internal impedance is computed from the field
inside the wire only (Poynting's theorem through r = a): R = integral_wire |J|^2/sigma, L_int = integral_wire
nu |grad A|^2. This avoids the log-divergent external inductance of an isolated wire. INFO: the alternative,
Z = u/I minus the analytic j omega mu0/(2 pi) ln(b/a), is printed for comparison.

Mesh: graded towards r = a, size h_surf + grade |r - a|; four levels, h_surf = a/40, a/80, a/160, a/320
(= delta/2 ... delta/16 at a/delta = 20), grade 0.2 ... 0.025 (both halve per level, so every element halves).
Frequencies: a/delta = 0 (DC), 0.25, ..., 20.

Sub-checks (PLAN.md check 3: rel. error < 1e-2 from DC to a/delta = 20; never loosened):
  03.1  max over frequencies of |R/R_ex - 1| at the finest mesh                    < 1e-2
  03.2  max over frequencies of |L_int/L_int,ex - 1| at the finest mesh            < 1e-2
  03.3  observed order of the max R error under refinement (least squares, 4 levels)   2 +- 0.25 (P1 theory: 2)
  03.4  same for L_int                                                                 2 +- 0.25
  03.5  power identity: Z from the voltage drop u/I equals loss + j omega x energy (whole domain)  < 1e-10
  03.6  reference, DC limit: Bessel formula at a/delta = 1e-3 vs R0 and mu0/(8 pi)        < 1e-6
  03.7  reference, high-f limit: Z_int 2 pi a sigma delta / (1 + j) at a/delta = 1e4 is 1  < 1e-3

Run on the desktop:  sh tools/remote.sh python checks/check_03_round_wire.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import mu_0

from sifem import eddy, mesh2d

ROOT = Path(__file__).resolve().parents[1]
A, SIGMA = 0.5e-3, 5.8e7
B = 2 * A
R0, L0 = 1 / (SIGMA * np.pi * A * A), mu_0 / (8 * np.pi)
LEVELS = [1, 0.5, 0.25, 0.125]
AD = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 20])   # a / delta
INK, INK2 = "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def freq_of(ad):
    """Frequency at which a/delta = ad (delta^2 = 1/(pi f mu0 sigma))."""
    return np.asarray(ad, float) ** 2 / (np.pi * mu_0 * SIGMA * A * A)


def exact(f):
    z = eddy.wire_internal_impedance(f, A, SIGMA)
    L = np.where(f > 0, z.imag / (2 * np.pi * np.where(f > 0, f, 1)), L0)
    return z.real, L


def line(k, qty, value, ref, err, target, ok):
    print(f"CHECK 03.{k}  {qty}  value={value:.6g}  reference={ref:.6g}  error={err:.3g}  target={target}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def run_level(ref):
    mesh = mesh2d.round_wire(A, B, h_surf=A / 40 * ref, grade=0.2 * ref)
    solver = eddy.EddySolver(mesh, {"wire": SIGMA})
    f = freq_of(AD)
    R, L, Lsub, ident, res = [], [], [], [], []
    for fi in f:
        z = solver.impedance(fi, ["wire"])
        sol = z["solution"]
        R.append(solver.losses(sol)[0, 0])
        L.append(solver.energy_matrix(sol, ["wire"])[0, 0].real)
        w = 2 * np.pi * fi
        Ztot = z["Z"][0, 0]
        Lsub.append(L0 + 0 * fi if fi == 0 else (Ztot.imag - w * mu_0 / (2 * np.pi) * np.log(B / A)) / w)
        ident.append(abs(Ztot - (z["R_loss"][0] + 1j * w * z["L_energy"][0])) / abs(Ztot))
        res.append(sol.residual)
    Rex, Lex = exact(f)
    eR, eL = np.array(R) / Rex - 1, np.array(L) / Lex - 1
    eLsub = np.array(Lsub) / Lex - 1
    eLsub[0] = (solver.energy_matrix(solver.solve(0.0, [1.0]), None)[0, 0].real
                - mu_0 / (2 * np.pi) * np.log(B / A)) / L0 - 1
    hs = A / 40 * ref
    print(f"level h_surf = a/{A / hs:.0f}: {mesh.n_nodes} nodes, {len(mesh.curves['wire'])} edges on r = a, "
          f"h_surf/delta(a/delta=20) = {hs * 20 / A:.3f}")
    for ad, er, el, es in zip(AD, eR, eL, eLsub):
        print(f"   a/delta={ad:5.2f}  R err {er:+.3e}  L_int err {el:+.3e}   (L_int by subtraction: {es:+.3e})")
    return dict(h_surf=hs, nodes=mesh.n_nodes, R=R, L_int=L, L_int_sub=Lsub, err_R=eR.tolist(), err_L=eL.tolist(),
                err_L_sub=eLsub.tolist(), identity=max(ident), residual=max(res))


def figure(rows):
    f = freq_of(np.linspace(0, 20, 401))
    Rex, Lex = exact(f)
    ad = np.linspace(0, 20, 401)
    fin = rows[-1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ad, Rex / R0, color=SERIES[0], lw=2, label="R / R0, exact (Bessel)")
    ax[0].plot(AD, np.array(fin["R"]) / R0, "o", color=SERIES[0], ms=8, mfc="white", mew=2, label="R / R0, FEM")
    ax[0].plot(ad, Lex / L0, color=SERIES[1], lw=2, label="L_int / (mu0/8pi), exact")
    ax[0].plot(AD, np.array(fin["L_int"]) / L0, "s", color=SERIES[1], ms=8, mfc="white", mew=2,
               label="L_int / (mu0/8pi), FEM")
    hf = ad[ad > 2]
    ax[0].plot(hf, hf / 2, ":", color=INK2, lw=1)
    ax[0].plot(hf, 2 / hf, ":", color=INK2, lw=1)
    ax[0].text(15, 7.9, "a/(2 delta)", color=INK2, fontsize=8)
    ax[0].text(13, 0.4, "2 delta/a", color=INK2, fontsize=8)
    ax[0].set_xlabel("a / delta")
    ax[0].set_ylabel("normalised to the DC value")
    ax[0].set_title("Round copper wire, internal impedance", color=INK, fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_ylim(0, 11)
    for i, r in enumerate(rows):
        lab = f"h_surf = a/{A / r['h_surf']:.0f}"
        ax[1].semilogy(AD[1:], np.abs(r["err_R"])[1:], "-o", color=SERIES[i], ms=4, lw=2, label=lab + ", R")
        ax[1].semilogy(AD[1:], np.abs(r["err_L"])[1:], "--", color=SERIES[i], lw=1.5, label=lab + ", L_int")
    ax[1].axhline(1e-2, color=INK, lw=0.8)
    ax[1].text(0.3, 1.2e-2, "target 1e-2", fontsize=8, color=INK)
    ax[1].set_xlabel("a / delta")
    ax[1].set_ylabel("relative error")
    ax[1].set_title("FEM error vs exact (solid R, dashed L_int)", color=INK, fontsize=10)
    ax[1].legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
    for a_ in ax:
        a_.grid(True, which="both", lw=0.3, color="#dddddd")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "m1_skin_wire.png", dpi=150)


def main():
    rows = [run_level(r) for r in LEVELS]
    fin = rows[-1]
    h = np.array([r["h_surf"] for r in rows])
    mR = np.array([np.max(np.abs(r["err_R"])) for r in rows])
    mL = np.array([np.max(np.abs(r["err_L"])) for r in rows])
    pR = np.polyfit(np.log(h), np.log(mR), 1)[0]
    pL = np.polyfit(np.log(h), np.log(mL), 1)[0]
    print("max errors per level  R:", " ".join(f"{e:.2e}" for e in mR), "  L_int:", " ".join(f"{e:.2e}" for e in mL))
    print("local orders  R:", " ".join(f"{p:.2f}" for p in np.log2(mR[:-1] / mR[1:])),
          "  L_int:", " ".join(f"{p:.2f}" for p in np.log2(mL[:-1] / mL[1:])))
    ok = []
    ok.append(line(1, "max |R/R_ex - 1| (DC to a/delta = 20)", mR[-1], 0, mR[-1], "< 1e-2", mR[-1] < 1e-2))
    ok.append(line(2, "max |L_int/L_ex - 1| (DC to a/delta = 20)", mL[-1], 0, mL[-1], "< 1e-2", mL[-1] < 1e-2))
    ok.append(line(3, "order(max R error)", pR, 2, pR - 2, "2 +- 0.25", abs(pR - 2) <= 0.25))
    ok.append(line(4, "order(max L_int error)", pL, 2, pL - 2, "2 +- 0.25", abs(pL - 2) <= 0.25))
    ident = max(r["identity"] for r in rows)
    ok.append(line(5, "|u/I - (loss + j w energy)|/|Z|", ident, 0, ident, "< 1e-10", ident < 1e-10))
    zdc = eddy.wire_internal_impedance(freq_of(1e-3), A, SIGMA)
    e6 = max(abs(zdc.real / R0 - 1), abs(zdc.imag / (2 * np.pi * freq_of(1e-3)) / L0 - 1))
    ok.append(line(6, "Bessel ref. at a/delta=1e-3 vs (R0, mu0/8pi)", zdc.real, R0, e6, "< 1e-6", e6 < 1e-6))
    fhf = freq_of(1e4)
    zhf = eddy.wire_internal_impedance(fhf, A, SIGMA) * 2 * np.pi * A * SIGMA * eddy.skin_depth(fhf, SIGMA) / (1 + 1j)
    e7 = abs(zhf - 1)
    ok.append(line(7, "Bessel ref. at a/delta=1e4: Z 2pi a sigma delta/(1+j)", abs(zhf), 1, e7, "< 1e-3", e7 < 1e-3))
    esub = np.max(np.abs(fin["err_L_sub"]))
    print(f"INFO  L_int by subtracting mu0/(2pi) ln(b/a) from the total L: max error {esub:.2e} at the finest mesh "
          f"(vs {mL[-1]:.2e} from the in-wire energy); the external term is {np.log(B / A) * 4:.2f} x L_int(DC)")
    print(f"INFO  max relative residual of the linear solves {max(r['residual'] for r in rows):.1e}")
    figure(rows)
    out = dict(a=A, b=B, sigma=SIGMA, a_over_delta=AD.tolist(), freq=freq_of(AD).tolist(), levels=rows,
               max_err_R=mR.tolist(), max_err_L=mL.tolist(), order_R=pR, order_L=pL, passed=all(ok))
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out" / "check_03.json").write_text(json.dumps(out, indent=1, default=float))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
