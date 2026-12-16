"""Chapter 9: why the TDR of the neck-down reads 57.9 Ohm, why the classical far-end crosstalk formula fails, and the
size of skew-induced mode conversion. Runs on the desktop (it repeats the dashboard's static 2D solves):

    MEM=3000M sh tools/remote.sh python book/scripts/ch09_channel.py

The channel is rebuilt exactly as in examples/si_dashboard.py (same widths, same static solves at refine 0.5, same
line models, same grids), except that the eddy-current table R(f), L(f) of the 50 Ohm line is read from
figures/data/ch09_rlgc.dat (written by ch09_rlgc.py from the dashboard's own table) instead of being recomputed.
The first line of the printout reproduces the dashboard's TDR value, as a check of the rebuild.

Studies:
 1. TDR of the neck-down (60 Ohm, 6 mm) in four variants: the dashboard channel (neck-down after 5 cm of lossy
    line); the neck-down at the input (no lossy lead); the lossless channel; and the peak of the lossless TDR as a
    function of the launched 20-80 % rise time. The 20-80 % rise time of the edge after a 10 cm round trip on the lossy
    50 Ohm line (step response of S21 of 10 cm) gives the "effective" edge that reaches the neck-down.
 2. Far-end crosstalk of two 50 Ohm traces at s = h and s = 3h, 10 cm: dashboard (lossy, 50 Ohm ports); the same
    pair without loss; the classical weak-coupling formula; and the exact even/odd result for a matched lossless
    pair, (1/2)[u(t - T_e) - u(t - T_o)].
 3. Mode conversion by a 2 mm leg-length mismatch: |Scd21| against the estimate |S_odd| |sin(beta_iso dl / 2)|.
 4. Symmetry of the computed C matrix of the w = s = h pair (|C11/C22 - 1|), which bounds Scd21 without skew.

Outputs: figures/data/ch09_tdr.dat, ch09_tdr_peak.dat, ch09_fext.dat, ch09_channel_numbers.txt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.constants import c as C_LIGHT  # noqa: E402

from ch09_common import (DATA, EPS_R, F_FLOOR, F_REF, F_TOP, H_SUB, L1, L2, L_NECK, L_TOTAL, T_CU, TAN_D, Z_REF,  # noqa: E402
                         Log, db, read_rlgc_table, write_table)
from sifem import mesh2d, rlgc_static, si_metrics as sm, tline  # noqa: E402

log = Log("ch09_channel_numbers.txt")
W50, WNECK = 0.9178317376772659e-3, 0.6564799419330145e-3      # out/si_dashboard.json (secant on the static Z0)
L_PAIR, SKEW, TR = 0.10, 2e-3, 30e-12
MAT = {"air": 1.0, "substrate": EPS_R}


def static_single(w):
    mesh = mesh2d.microstrip(w, H_SUB, t=T_CU, refine=0.5)
    return rlgc_static.rlgc_static(mesh, MAT, ["strip1"], ["ground", "walls"], F_REF, tan_d={"substrate": TAN_D})


def static_pair(w, s):
    mesh = mesh2d.coupled_microstrip(w, s, H_SUB, t=T_CU, refine=0.5)
    return rlgc_static.rlgc_static(mesh, MAT, ["strip1", "strip2"], ["ground", "walls"], F_REF,
                                   tan_d={"substrate": TAN_D})


ST50, STNECK, STISO = static_single(W50), static_single(WNECK), static_single(H_SUB)
log(f"statics: 50 Ohm Z0 = {ST50.Z0:.3f}, eps_eff = {ST50.eps_eff:.4f}; neck-down Z0 = {STNECK.Z0:.3f}, "
    f"eps_eff = {STNECK.eps_eff:.4f}; w = h strip Z0 = {STISO.Z0:.2f}, eps_eff = {STISO.eps_eff:.4f}")

# eddy-current table of the 50 Ohm line, and the dashboard's extension above 25 GHz
F_TAB, R_TAB, L_TAB = read_rlgc_table(DATA / "ch09_rlgc.dat")
R_TOP, L_TOP = np.interp(F_TOP, F_TAB, R_TAB), np.interp(F_TOP, F_TAB, L_TAB)
LINT_TOP = R_TOP / (2 * np.pi * F_TOP)
L_INF = L_TOP - LINT_TOP


def rl_of_f(f):
    f = np.asarray(f, float)
    R, L = np.interp(f, F_TAB, R_TAB), np.interp(f, F_TAB, L_TAB)
    hi = f > F_TOP
    R[hi] = R_TOP * np.sqrt(f[hi] / F_TOP)
    L[hi] = L_TOP - LINT_TOP * (1 - np.sqrt(F_TOP / f[hi]))
    return R, L


def z_int50(f):
    R, L = rl_of_f(f)
    return R + 2j * np.pi * np.asarray(f, float) * (L - L_INF)


def zy(f, st, w, lossy=True):
    fe = np.maximum(f, F_FLOOR)
    if not lossy:
        n = np.atleast_2d(st.C).shape[0]
        w_ = 2 * np.pi * fe[:, None, None]
        return (1j * w_ * np.atleast_2d(st.L) * np.ones((len(fe), n, n)),
                1j * w_ * np.atleast_2d(st.C) * np.ones((len(fe), n, n)))
    if w == W50 and np.atleast_2d(st.C).shape[0] == 1:
        R, L = rl_of_f(fe)
        _, Y = tline.microstrip_zy(fe, st, EPS_R, TAN_D)
        return (R + 2j * np.pi * fe * L)[:, None, None], Y
    return tline.microstrip_zy(fe, st, EPS_R, TAN_D, z_int=lambda ff: z_int50(ff) * (W50 / w))


def channel_s(f, first=L1, lossy=True):
    Z, Y = zy(f, ST50, W50, lossy)
    Zn, Yn = zy(f, STNECK, WNECK, lossy)
    neck = tline.line_s(Zn, Yn, L_NECK, Z_REF)
    S = neck if first == 0 else tline.cascade(tline.line_s(Z, Y, first, Z_REF), neck)
    return tline.cascade(S, tline.line_s(Z, Y, L_TOTAL - first - L_NECK, Z_REF))


# --------------------------------------------------------------------------------------------- 1. TDR
DF, FMAX = 20e6, 80e9
FT = np.arange(int(round(FMAX / DF)) + 1) * DF
Z5, Y5 = zy(np.array([5e9]), ST50, W50)
V50 = 2 * np.pi * 5e9 / tline.gamma_zc(Z5, Y5)[0][0, 0].imag
Zn5, Yn5 = zy(np.array([5e9]), STNECK, WNECK)
VNECK = 2 * np.pi * 5e9 / tline.gamma_zc(Zn5, Yn5)[0][0, 0].imag
T_RT = 2 * L_NECK / VNECK
log(f"v(5 GHz): 50 Ohm line {V50 / C_LIGHT:.4f} c, neck-down {VNECK / C_LIGHT:.4f} c; round trip in the neck-down "
    f"{T_RT * 1e12:.1f} ps; 2 l1 / v = {2 * L1 / V50 * 1e12:.1f} ps")


def tdr_peak(S, t0, tr=TR, os_=2):
    r = sm.tdr(S[:, 0, 0], DF, tr, Z_REF, oversample=os_)
    t, Z = r["t"], r["Z"]
    sel = (t > t0 - 0.1e-9) & (t < t0 + T_RT + 0.15e-9)
    k = np.argmax(Z[sel])
    return t, Z, Z[sel][k], t[sel][k]


cases = {}
for name, first, lossy in (("loss5", L1, True), ("loss0", 0.0, True), ("lossless", L1, False)):
    S = channel_s(FT, first, lossy)
    t0 = 2 * first / V50
    t, Z, zpk, tpk = tdr_peak(S, t0)
    cases[name] = (t - tpk, Z)
    log(f"TDR peak, {name}: {zpk:.3f} Ohm at {tpk * 1e12:.1f} ps")
log("(the first line must reproduce the dashboard's 57.904 Ohm)")
tgrid = np.arange(-150e-12, 200.1e-12, 2.5e-12)
rows = [(tt * 1e12, *[np.interp(tt, cases[k][0], cases[k][1]) for k in ("loss5", "loss0", "lossless")]) for tt in tgrid]
write_table("ch09_tdr.dat", ["t", "loss5", "loss0", "lossless"], rows, fmt="%.6g")

# effective edge after 10 cm of lossy 50 Ohm line (the round trip to the neck-down and back)
Z, Y = zy(FT, ST50, W50)
S10 = tline.line_s(Z, Y, 2 * L1, Z_REF)
sig = sm.edge_sigma(TR)
t, s = sm.step_with_edge(S10[:, 1, 0], DF, sig, int(np.ceil(8 * sig * 2 * FMAX)), oversample=8)
hi = s[(t > 2 * L1 / V50 + 0.3e-9) & (t < 2 * L1 / V50 + 0.4e-9)].mean()
tr_eff = sm.rise_time_measured(t, s, 0.0, hi, "20-80", t_start=0.2e-9)
tr_eff1090 = sm.rise_time_measured(t, s, 0.0, hi, "10-90", t_start=0.2e-9)
log(f"edge after 10 cm of lossy line: 20-80 % rise time {tr_eff * 1e12:.1f} ps (launched 30.0), 10-90 % "
    f"{tr_eff1090 * 1e12:.1f} ps; level after 0.3 ns {hi:.4f}")
S_ll = channel_s(FT, L1, lossy=False)
pk = []
for tr in np.concatenate([np.arange(5, 30, 5), np.arange(30, 201, 10)]) * 1e-12:
    _, _, zpk, _ = tdr_peak(S_ll, 2 * L1 / V50, tr)
    pk.append((tr * 1e12, zpk))
write_table("ch09_tdr_peak.dat", ["tr", "peak"], pk, fmt="%.6g")
pk = np.array(pk)
log(f"lossless peak at the effective rise time {tr_eff * 1e12:.1f} ps: {np.interp(tr_eff * 1e12, pk[:, 0], pk[:, 1]):.2f} Ohm; "
    f"peak at 30 ps {np.interp(30, pk[:, 0], pk[:, 1]):.3f}; rise time for 57.9 Ohm: "
    f"{np.interp(-57.904, -pk[:, 1], pk[:, 0]):.1f} ps")

# --------------------------------------------------------------------------------------------- 2. FEXT
n_pre = int(np.ceil(8 * sig * 2 * FMAX))
fext_rows = None
for lab, sp in (("s=h", H_SUB), ("s=3h", 3 * H_SUB)):
    st = static_pair(W50, sp)
    xt = sm.classical_crosstalk(st.L, st.C, L_PAIR)
    L_, C_ = st.L, st.C
    Te = L_PAIR * np.sqrt((L_[0, 0] + L_[0, 1]) * (C_[0, 0] + C_[0, 1]))
    To = L_PAIR * np.sqrt((L_[0, 0] - L_[0, 1]) * (C_[0, 0] - C_[0, 1]))
    out = {}
    for name, lossy in (("lossy", True), ("lossless", False)):
        Zp, Yp = zy(FT, st, W50, lossy)
        t, vn, vf = sm.crosstalk_time(tline.line_s(Zp, Yp, L_PAIR, Z_REF), DF, sig, n_pre)
        out[name] = (t, vn, vf)
    t = out["lossy"][0]
    _, cff = sm.next_fext_closed_form_time(t, xt, L_PAIR, sig)
    eo = 0.5 * (sm.edge_waveform(t - Te, sig) - sm.edge_waveform(t - To, sig))
    pkv = lambda v: v[np.argmax(np.abs(v))]   # noqa: E731
    ze, zo = st.Z_even_odd
    log(f"{lab}: k_L = {xt['kL']:.4f}, k_C = {xt['kC']:.4f}, Z_e = {ze:.2f}, Z_o = {zo:.2f} Ohm, T_D = {xt['T_D'] * 1e12:.1f} ps, "
        f"T_e = {Te * 1e12:.1f}, T_o = {To * 1e12:.1f}, T_o - T_e = {(To - Te) * 1e12:.1f} ps (sigma {sig * 1e12:.1f} ps)")
    log(f"   NEXT peak lossy {pkv(out['lossy'][1]) * 1e3:+.2f} mV/V, K_b = {xt['K_b'] * 1e3:.2f}; FEXT peak: lossy "
        f"{pkv(out['lossy'][2]) * 1e3:+.1f}, lossless {pkv(out['lossless'][2]) * 1e3:+.1f}, even/odd matched "
        f"{pkv(eo) * 1e3:+.1f}, classical {pkv(cff) * 1e3:+.1f} mV/V")
    if lab == "s=h":
        sel = (t > 0.3e-9) & (t < 0.9e-9)
        fext_rows = [(t[k] * 1e9, out["lossy"][2][k] * 1e3, out["lossless"][2][k] * 1e3, cff[k] * 1e3, eo[k] * 1e3)
                     for k in np.nonzero(sel)[0][::2]]
write_table("ch09_fext.dat", ["t", "lossy", "lossless", "classical", "evenodd"], fext_rows, fmt="%.6g")

# --------------------------------------------------------------------------------------------- 3-4. pair, skew
STPAIR = static_pair(H_SUB, H_SUB)
log(f"pair w = s = h: |C11/C22 - 1| = {abs(STPAIR.C[0, 0] / STPAIR.C[1, 1] - 1):.1e}, |L11/L22 - 1| = "
    f"{abs(STPAIR.L[0, 0] / STPAIR.L[1, 1] - 1):.1e}, |C12/C21 - 1| = {abs(STPAIR.C[0, 1] / STPAIR.C[1, 0] - 1):.1e}")
FP = np.array([8e9, 16e9])
Zp, Yp = zy(FP, STPAIR, H_SUB)
S = tline.line_s(Zp, Yp, L_PAIR, Z_REF)
Zi, Yi = zy(FP, STISO, H_SUB)
Ss = tline.cascade(S, sm.uncoupled_pair(sm.through(len(FP)), tline.line_s(Zi, Yi, SKEW, Z_REF)))
mm, mms = sm.mixed_mode(S), sm.mixed_mode(Ss)
beta_iso = tline.gamma_zc(Zi, Yi)[0][:, 0].imag
for k, fq in enumerate(FP):
    est = abs(mm["Sdd21"][k]) * abs(np.sin(beta_iso[k] * SKEW / 2))
    log(f"{fq / 1e9:g} GHz: Sdd21 {db(mm['Sdd21'][k]):.2f} dB; with skew Scd21 {db(mms['Scd21'][k]):.2f} dB, "
        f"Sdd21 {db(mms['Sdd21'][k]):.2f} dB; estimate |Sdd21| |sin(beta dl/2)| = {db(est):.2f} dB "
        f"(beta dl/2 = {beta_iso[k] * SKEW / 2:.3f} rad); no skew |Scd21| = {abs(mm['Scd21'][k]):.1e}")
log(f"skew as a time: dl / v_iso = {SKEW * beta_iso[0] / (2 * np.pi * FP[0]) * 1e12:.1f} ps")
log.save()
