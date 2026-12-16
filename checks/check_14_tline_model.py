"""Check 14: the transmission-line model (sifem/tline.py) against closed forms and exact identities.

Sub-checks (targets fixed before the first run; every quantity is computed in double precision from formulas that
are exact for the model, so the identities are tested at round-off, 1e-12, except 14.8, an asymptotic expansion):
  14.1  lossless line, ports referenced to its own (real) Zc: max |S21 - exp(-j beta l)| and max |S11|      < 1e-12
  14.2  quarter-wave transformer (Zc = sqrt(50*100), port refs 50 / 100 Ohm): S11 against the closed form
        Zin = Zc (R2 + j Zc tan bl)/(Zc + j R2 tan bl), S11 = (Zin - R1)/(Zin + R1), over 0.1-20 GHz          < 1e-12
  14.3  three routes to S for a lossy mismatched line agree: modal `line_s`, `abcd_to_s(abcd)`, scikit-rf a2s   < 1e-12
        (and line_s vs abcd_to_s for a lossy coupled pair, 4 ports)
  14.4  lossless, mismatched: unitarity max |S^H S - I| and reciprocity max |S - S^T|, 2-port and coupled 4-port < 1e-12
  14.5  cascade (star product) of lengths l1 and l2 equals one line of l1 + l2 (lossy, mismatched; 2- and 4-port)  < 1e-12
  14.6  symmetric coupled lossy pair: mixed-mode Sdd, Scc of the matrix line equal the S of the scalar odd/even lines
        (refs 50 Ohm per conductor), Sdc = Scd = 0, and Zc matrix = T diag(Z_e, Z_o) T^-1                       < 1e-12
  14.7  reference-plane shift: shifting both planes of a line of length l (referenced to its own Zc) by +l/2
        gives S21 = 1, S11 = 0                                                                                 < 1e-12
  14.8  low-loss limit: alpha_exact vs R/(2 Z0) + G Z0/2. Derived (tline.low_loss_alpha docstring): relative error
        = (a - b)^2 / 8 + O(a^4), a = R/(wL), b = G/(wC). Targets: the error at the largest loss matches (a-b)^2/8
        within 1 %, and when R and G are scaled by 1/10 the error falls with observed order 2 +- 0.02.

Run: MEM=2000M sh tools/remote.sh python checks/check_14_tline_model.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import skrf

from sifem import tline
from sifem.sparams import reciprocity_error, unitarity_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FAILED = {}, []
TOL = 1e-12


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 14.{key}  {quantity}  value={value:.3e}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS.setdefault(f"14.{key}", []).append(dict(quantity=quantity, value=float(value), reference=str(reference), error=float(error),
                                target=str(target), status=status))
    if not ok:
        FAILED.append(key)


f = np.linspace(0.1e9, 20e9, 241)
w = 2 * np.pi * f
length = 0.1

# Single line: L, C give Zc = 61.24 Ohm, v = 2.04e8 m/s (mismatched to 50 Ohm on purpose).
L1, C1 = 300e-9, 80e-12
Zc1 = np.sqrt(L1 / C1)
R1, G1 = 5.0, 2e-3                       # lossy variant (Ohm/m, S/m)
# Symmetric coupled pair (per-unit-length matrices; mutual terms of realistic size).
Lp = np.array([[300e-9, 60e-9], [60e-9, 300e-9]])
Cp = np.array([[90e-12, -12e-12], [-12e-12, 90e-12]])
Rp = np.array([[6.0, 1.0], [1.0, 6.0]])
Gp = np.array([[3e-3, -0.5e-3], [-0.5e-3, 3e-3]])

# 14.1 matched lossless line
Z, Y = tline.zy_from_rlgc(f, 0.0, L1, 0.0, C1)
S = tline.line_s(Z, Y, length, Zc1)
beta = w * np.sqrt(L1 * C1)
e21 = np.abs(S[:, 1, 0] - np.exp(-1j * beta * length)).max()
e11 = np.abs(S[:, 0, 0]).max()
check(1, "max|S21-exp(-j beta l)|", e21, "0", e21, TOL, e21 < TOL)
check(1, "max|S11| matched", e11, "0", e11, TOL, e11 < TOL)

# 14.2 quarter-wave transformer
Zq = np.sqrt(50.0 * 100.0)
Lq, Cq = Zq * 3.3356e-9, 3.3356e-9 / Zq          # v = 1/3.3356e-9 ~ c
f0 = 1.0 / (4 * length * np.sqrt(Lq * Cq))       # quarter wave at f0
Z, Y = tline.zy_from_rlgc(f, 0.0, Lq, 0.0, Cq)
Sq = tline.line_s(Z, Y, length, np.array([50.0, 100.0]))
bl = w * np.sqrt(Lq * Cq) * length
t = np.tan(bl)
Zin = Zq * (100.0 + 1j * Zq * t) / (Zq + 1j * 100.0 * t)
S11_ref = (Zin - 50.0) / (Zin + 50.0)
eq = np.abs(Sq[:, 0, 0] - S11_ref).max()
check(2, "quarter-wave max|S11-closed form|", eq, "Zin formula", eq, TOL, eq < TOL)
Zf0, Yf0 = tline.zy_from_rlgc([f0], 0.0, Lq, 0.0, Cq)
s11_f0 = abs(tline.line_s(Zf0, Yf0, length, np.array([50.0, 100.0]))[0, 0, 0])
check(2, f"quarter-wave |S11| at f0={f0 / 1e9:.4f}GHz", s11_f0, "0", s11_f0, TOL, s11_f0 < TOL)

# 14.3 three routes
Z, Y = tline.zy_from_rlgc(f, R1, L1, G1, C1)
S_modal = tline.line_s(Z, Y, length, 50.0)
M = tline.abcd(Z, Y, length)
S_abcd = tline.abcd_to_s(M, 50.0)
S_skrf = skrf.network.a2s(M, 50.0)
e_ma = np.abs(S_modal - S_abcd).max()
e_ms = np.abs(S_modal - S_skrf).max()
check(3, "2-port line_s vs abcd_to_s", e_ma, "0", e_ma, TOL, e_ma < TOL)
check(3, "2-port line_s vs scikit-rf a2s", e_ms, "0", e_ms, TOL, e_ms < TOL)
Z4, Y4 = tline.zy_from_rlgc(f, Rp, Lp, Gp, Cp)
e4 = np.abs(tline.line_s(Z4, Y4, length, 50.0) - tline.abcd_to_s(tline.abcd(Z4, Y4, length), 50.0)).max()
check(3, "4-port line_s vs abcd_to_s", e4, "0", e4, TOL, e4 < TOL)

# 14.4 lossless unitarity and reciprocity
Z, Y = tline.zy_from_rlgc(f, 0.0, L1, 0.0, C1)
S2 = tline.line_s(Z, Y, length, 50.0)
Z4l, Y4l = tline.zy_from_rlgc(f, 0.0, Lp, 0.0, Cp)
S4 = tline.line_s(Z4l, Y4l, length, 50.0)
for name, SS in (("2-port", S2), ("4-port", S4)):
    u, r = unitarity_error(SS).max(), reciprocity_error(SS).max()
    check(4, f"{name} max|S^H S - I|", u, "0", u, TOL, u < TOL)
    check(4, f"{name} max|S - S^T|", r, "0", r, TOL, r < TOL)
nontriv = np.abs(S2[:, 0, 0]).max()
print(f"         (non-trivial: max |S11| of the mismatched 2-port = {nontriv:.3f}, max |S31| of the pair = "
      f"{np.abs(S4[:, 3, 0]).max():.3f})")

# 14.5 cascade
l1, l2 = 0.037, 0.081
for name, (Zx, Yx) in (("2-port", (tline.zy_from_rlgc(f, R1, L1, G1, C1))), ("4-port", (Z4, Y4))):
    Sc = tline.cascade(tline.line_s(Zx, Yx, l1, 50.0), tline.line_s(Zx, Yx, l2, 50.0))
    e = np.abs(Sc - tline.line_s(Zx, Yx, l1 + l2, 50.0)).max()
    check(5, f"{name} cascade(l1,l2) vs line(l1+l2)", e, "0", e, TOL, e < TOL)

# 14.6 even/odd decomposition of the symmetric pair
Smm = tline.to_mixed_mode(tline.line_s(Z4, Y4, length, 50.0))
Sdd, Sdc, Scd, Scc = Smm[:, :2, :2], Smm[:, :2, 2:], Smm[:, 2:, :2], Smm[:, 2:, 2:]
Ze, Ye = tline.zy_from_rlgc(f, Rp[0, 0] + Rp[0, 1], Lp[0, 0] + Lp[0, 1], Gp[0, 0] + Gp[0, 1], Cp[0, 0] + Cp[0, 1])
Zo, Yo = tline.zy_from_rlgc(f, Rp[0, 0] - Rp[0, 1], Lp[0, 0] - Lp[0, 1], Gp[0, 0] - Gp[0, 1], Cp[0, 0] - Cp[0, 1])
Se, So = tline.line_s(Ze, Ye, length, 50.0), tline.line_s(Zo, Yo, length, 50.0)
e_dd, e_cc = np.abs(Sdd - So).max(), np.abs(Scc - Se).max()
e_x = max(np.abs(Sdc).max(), np.abs(Scd).max())
check(6, "max|Sdd - S(odd line)|", e_dd, "0", e_dd, TOL, e_dd < TOL)
check(6, "max|Scc - S(even line)|", e_cc, "0", e_cc, TOL, e_cc < TOL)
check(6, "max|Sdc|,|Scd| (mode conversion)", e_x, "0", e_x, TOL, e_x < TOL)
_, Zc4 = tline.gamma_zc(Z4, Y4)
_, Zce = tline.gamma_zc(Ze, Ye)
_, Zco = tline.gamma_zc(Zo, Yo)
T = np.array([[1.0, 1.0], [1.0, -1.0]])
Zc_ref = np.einsum("ij,fj,jk->fik", T, np.stack([Zce[:, 0, 0], Zco[:, 0, 0]], 1), np.linalg.inv(T))
e_zc = (np.abs(Zc4 - Zc_ref).max(axis=(1, 2)) / np.abs(Zc_ref).max(axis=(1, 2))).max()
check(6, "Zc matrix vs T diag(Ze,Zo) T^-1 (rel)", e_zc, "0", e_zc, TOL, e_zc < TOL)
print(f"         (non-trivial: |Ze| = {abs(Zce[0, 0, 0]):.2f}, |Zo| = {abs(Zco[0, 0, 0]):.2f} Ohm at 0.1 GHz)")

# 14.7 reference-plane shift
Z, Y = tline.zy_from_rlgc(f, 0.0, L1, 0.0, C1)
S = tline.line_s(Z, Y, length, Zc1)
g, _ = tline.gamma_zc(Z, Y)
Ss = tline.shift_reference(S, np.repeat(g, 2, axis=1), np.array([length / 2, length / 2]))
e_sh = max(np.abs(Ss[:, 1, 0] - 1).max(), np.abs(Ss[:, 0, 0]).max())
check(7, "de-embedded line: max(|S21-1|,|S11|)", e_sh, "0", e_sh, TOL, e_sh < TOL)

# 14.8 low-loss limit
f8 = 1e9
w8 = 2 * np.pi * f8
a0, b0 = 0.01, 0.003
scales = np.array([1.0, 0.1, 0.01])
rel, pred = [], []
for s in scales:
    R, G = s * a0 * w8 * L1, s * b0 * w8 * C1
    Z, Y = tline.zy_from_rlgc([f8], R, L1, G, C1)
    g, _ = tline.gamma_zc(Z, Y)
    alpha = g[0, 0].real
    rel.append(abs(tline.low_loss_alpha(R, L1, G, C1) - alpha) / alpha)
    pred.append((s * (a0 - b0)) ** 2 / 8)
rel, pred = np.array(rel), np.array(pred)
ratio_err = abs(rel[0] / pred[0] - 1)
check(8, "alpha rel. error / ((a-b)^2/8) - 1 (a=0.01,b=0.003)", ratio_err, f"pred {pred[0]:.3e}, got {rel[0]:.3e}",
      ratio_err, 0.01, ratio_err < 0.01)
orders = np.log10(rel[:-1] / rel[1:]) / np.log10(scales[:-1] / scales[1:])
for k, p in enumerate(orders):
    check(8, f"observed order (loss x{scales[k]:g} -> x{scales[k + 1]:g})", p, "2", abs(p - 2), 0.02,
          abs(p - 2) < 0.02)

# Figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(f / 1e9, np.abs(Sq[:, 0, 0]), "C0", lw=2.5, alpha=0.5, label="tline.line_s")
ax[0].plot(f / 1e9, np.abs(S11_ref), "k--", lw=1, label="closed form (Zin)")
ax[0].axvline(f0 / 1e9, color="0.6", lw=0.8)
ax[0].set(xlabel="f (GHz)", ylabel="|S11|", title=f"Quarter-wave transformer 50 -> 100 Ohm (f0 = {f0 / 1e9:.2f} GHz)")
ax[0].legend()
ax[1].plot(f / 1e9, 20 * np.log10(np.abs(So[:, 1, 0])), label="odd line (scalar)")
ax[1].plot(f / 1e9, 20 * np.log10(np.abs(Sdd[:, 1, 0])), "k--", lw=1, label="Sdd21 from 4-port")
ax[1].plot(f / 1e9, 20 * np.log10(np.abs(Se[:, 1, 0])), label="even line (scalar)")
ax[1].plot(f / 1e9, 20 * np.log10(np.abs(Scc[:, 1, 0])), "k:", lw=1, label="Scc21 from 4-port")
ax[1].set(xlabel="f (GHz)", ylabel="dB", title="Coupled lossy pair: mixed mode = even/odd lines")
ax[1].legend(fontsize=8)
ax[2].loglog(scales, rel, "o-", label="|alpha_approx - alpha| / alpha")
ax[2].loglog(scales, pred, "k--", label="(a - b)^2 / 8")
ax[2].set(xlabel="loss scale s (R, G multiplied by s)", ylabel="relative error",
          title="Low-loss formula R/2Z0 + G Z0/2")
ax[2].legend()
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "m4_tline_check.png", dpi=150)

(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "out" / "check_14.json").write_text(json.dumps(RESULTS, indent=1))
n_lines = sum(len(v) for v in RESULTS.values())
print(f"check 14: all {n_lines} lines PASS" if not FAILED else f"check 14: FAILED sub-checks {sorted(set(FAILED))}")
sys.exit(1 if FAILED else 0)
