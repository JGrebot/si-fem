r"""SI design dashboard: the figures a PCB signal-integrity engineer uses to judge a channel, computed end to end with
the project's own verified solvers.

Run on the desktop:  MEM=3000M sh tools/remote.sh python examples/si_dashboard.py
Output: figures/si_dashboard.png (composite), figures/si_*.png (one per panel), out/si_dashboard.json (numbers),
out/si_rlgc_microstrip50.npz/.csv (the RLGC(f) table of the line).

Conventions: e^{+j omega t}, SI units, S-parameters as power waves on 50 Ohm single-ended references (100 Ohm
differential, 25 Ohm common mode). Polar NRZ, swing 1 V (+-0.5 V), no equalisation.

What is computed, step by step, and why each modelling choice
=============================================================

1. Cross-section and its 50 Ohm width (rlgc_static, checks 1-2).
   FR-4-like microstrip: substrate h = 0.5 mm, eps_r = 4.4 and tan d = 0.02 given at 1 GHz, copper strip
   t = 35 um (sigma = 5.8e7 S/m). The strip width w is found by the secant method so that the quasi-static
   Z0 = 1/(c sqrt(C C0)) of the thick strip is 50 Ohm (P1 Laplace FEM, graded mesh, grounded box 60 h x 60 h; the box
   changes Z0 by well under 0.1 %, check 2). The same is done for a 60 Ohm "neck-down" width (a trace narrowed to
   pass between BGA pads or vias, a classic TDR feature). C, C0 (air-filled), external L = mu0 eps0 C0^-1 and
   G(1 GHz) come from this solve.

2. Conductor loss from the eddy-current solver (eddy, checks 3-4). This REPLACES the placeholder R_dc sqrt(1 + j f/f_d)
   of the earlier channel demo (`channel.demo_fr4_microstrip`), which ignored the ground-plane loss and edge crowding.
   The 2D eddy-current equation is solved on the thick strip over a 35 um copper ground plane of width 25 mm (mesh
   `mesh2d.strip_over_ground`, the check-4 grid at refine 0.5, h_skin = delta(20 GHz)/4; check 4 measured
   0.4 % between this level and the next at 20 GHz), +1 A on the strip and -1 A on the ground, from DC to 25 GHz.
   It gives R(f) (Joule loss, strip and ground, current crowding at the edges) and L(f) (external plus internal
   inductance, the latter falling like 1/sqrt(f)). Above 25 GHz (needed only for the time-domain grids, where the
   signal spectrum is already tiny) the skin-effect asymptotics extend the table: R = R(f_top) sqrt(f / f_top) and
   omega L_int = R, i.e. L = L(f_top) - L_int(f_top)(1 - sqrt(f_top / f)). Surface roughness is not modelled (it would
   add loss above a few GHz).
   The 50 Ohm line uses Z = R(f) + j omega L(f) straight from the table. The neck-down and the coupled pair, for which
   no separate eddy solve is run, use their static external L plus the internal impedance of the 50 Ohm line scaled
   by the width ratio, z_int(f) (w_50 / w): z_int = R + j omega (L - L_inf), L_inf the high-frequency external
   inductance of the table. An approximation (most of the loss is in the strip and scales like 1/w; proximity
   between the two strips of the pair is ignored), stated as such.

3. Dielectric: causal Djordjevic-Sarkar model (tline section 7) fitted to eps_r = 4.4, tan d = 0.02 at 1 GHz, so that
   the impulse response is causal (a constant tan d is not, check 15 notes). Y(f) = j omega [C0 + (C - C0)
   (eps(f) - 1)/(eps_r - 1)] (the static filling factor). Quasi-TEM: the dispersion of eps_eff measured by check 9
   (+7.6 % at 20 GHz for this substrate) is NOT in this line model.

4. The channel (line model, tline: telegrapher equations, check 14): 50 Ohm line 5 cm, 60 Ohm neck-down 6 mm, 50 Ohm
   line 14.4 cm (20 cm in total), cascaded with the star product, 50 Ohm source and load. The neck-down makes the TDR
   informative; it hardly changes the loss.

5. Full-wave block (3D FEM, fem3d / microstrip3d, checks 9-10), shown only in panel 1: the 20 mm 3D-FEM microstrip
   of check 9 (out/m4_microstrip_3d.s2p, copied to figures/data/si_m4_microstrip_3d.dat: PEC strip w = 0.91 mm,
   constant tan d, shielded box, 1-20 GHz) replaces the first 20 mm of the channel. The rest of the chain is line
   model. Its S-parameters exist only from 1 to 20 GHz, so it is not used in the time-domain panels (an eye needs
   the response from DC to several times the Nyquist frequency). Differences against the all-line chain: the 3D
   block has no copper loss (PEC) and a different (boxed) cross-section, and it includes the dispersion.

6. Time domain (channel, check 15; si_metrics, check 21).
   - TDR: step response of S11 with a Gaussian edge of 30 ps (20-80 %), converted to impedance Z = 50 (1+rho)/(1-rho);
     distance axis d = v t / 2 with v the 5 GHz phase velocity of the 50 Ohm line. First-order reading: exact up to
     the first discontinuity, then affected by loss (slow upward creep, check 21.5) and by what lies before.
   - Pulse response: one 1 V symbol (Gaussian edges, 10-90 % rise 0.3 UI) at 16 and 32 Gb/s; main cursor = the
     sample at the pulse peak; pre-/post-cursors = samples one UI apart before/after it (the inter-symbol
     interference that equalisers cancel).
   - Eyes: PRBS15 (one period, 32767 bits), 32 samples per UI, folded around the best sampling phase. Eye height and
     width are the worst case over the simulated bits (no noise, no jitter, no BER extrapolation). The dashed curve
     is the peak-distortion worst case over ALL bit patterns (channel section 7). An ILLUSTRATIVE hexagon mask (width
     0.4 UI, flat top 0.2 UI, height 100 mV, chosen here, not taken from a standard) is tested on every sample, and
     its margin is the largest scale factor that still passes.
   - Illustrative insertion-loss budgets (not a standard): 10 dB at the 8 GHz Nyquist frequency of 16 Gb/s and 15 dB
     at the 16 GHz Nyquist frequency of 32 Gb/s; return loss better than 10 dB up to 16 GHz.

7. Crosstalk and differential quantities, coupled length 10 cm, static 2 x 2 C, C0, L from rlgc_static, the same
   dielectric model, conductor loss as in step 2. Crosstalk (panels 6-7) is computed between two 50 Ohm traces
   (w = w_50) at spacing s = h and s = 3h, so that the 50 Ohm ports are matched to each isolated trace and the
   victim waveforms are not polluted by termination reflections. The differential quantities (panel 8) use the
   pair w = s = h = 0.5 mm (Z_diff ~ 115 Ohm). NEXT = S21 (victim near end, aggressor driven at port 1), FEXT = S41 (victim far end), both with all four ports on
   50 Ohm; crosstalk voltages for a 30 ps (20-80 %) step of 1 V incident on the aggressor. s = 3h is the usual
   single-ended routing rule: the comparison shows what spacing buys. The classical weak-coupling estimates
   K_b = (k_L + k_C)/4 and K_f l dV/dt (check 21) are printed for comparison only: at s = h the coupling is not weak,
   and the FEXT formula ignores the loss, which slows the edge along the line (it overestimates the far-end peak).
   Mixed mode: Sdd21, Sdd11 and Scd21. A symmetric pair has Scd21 = 0 exactly; a 2 mm length mismatch on one leg
   (modelled as 2 mm of isolated w = h strip after the pair, the other leg a zero-length through) creates the
   mode conversion that skew causes in a real layout.

8. Sanity checks printed: passivity (largest singular value of S <= 1), reciprocity (S = S^T), causality (energy
   fraction of the channel impulse response before t = 0, with the Djordjevic-Sarkar dielectric).
"""
import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C_LIGHT

from sifem import channel, eddy, mesh2d, rlgc_static, si_metrics as sm, sparams, tline

ROOT = Path(__file__).resolve().parents[1]
FIG, OUT = ROOT / "figures", ROOT / "out"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
matplotlib.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10.5,
                            "xtick.labelsize": 11, "ytick.labelsize": 11})

# ---------------------------------------------------------------------------------------------------------------------
# Every number of the model
# ---------------------------------------------------------------------------------------------------------------------
H_SUB, T_CU, SIGMA_CU = 0.5e-3, 35e-6, 5.8e7     # substrate thickness, copper thickness (strip and ground), S/m
EPS_R, TAN_D, F_REF = 4.4, 0.02, 1e9             # FR-4-like, given at 1 GHz (Djordjevic-Sarkar fit)
Z_TARGET, Z_NECK = 50.0, 60.0                    # line and neck-down impedances (Ohm)
L1, L_NECK, L_TOTAL = 0.05, 6e-3, 0.20           # first line, neck-down, total length (m)
L2 = L_TOTAL - L1 - L_NECK
Z_REF = 50.0
L_PAIR, SKEW = 0.10, 2e-3                        # coupled length and leg-length mismatch (m)
STATIC_REFINE = 0.5                              # mesh2d refine of the static solves
EDDY_BOX, EDDY_REFINE = 100 * H_SUB, 0.5         # check-4 eddy-current domain and level
F_TOP = 25e9                                     # top of the eddy-current table and of the frequency plots
RATES = (16e9, 32e9)
NS = 32                                          # samples per UI
TR_TX = 0.3                                      # transmitter 10-90 % rise time, in UI
TR_TDR = 30e-12                                  # TDR / crosstalk step, 20-80 %
IL_BUDGET = {16e9: 10.0, 32e9: 15.0}             # ILLUSTRATIVE dB at Nyquist
RL_LIMIT = (-10.0, 16e9)                         # ILLUSTRATIVE: |S11| < -10 dB up to 16 GHz
MASK = dict(width_ui=0.4, flat_ui=0.2, height=0.10)   # ILLUSTRATIVE eye mask
F_FLOOR = 1e3                                    # line models are evaluated at max(f, 1 kHz): Zc is infinite at DC

# colours (validated categorical palette of the dataviz reference, fixed per entity)
C16, C32 = "#257de0", "#f47230"                  # 16 Gb/s, 32 Gb/s
C_IL, C_RL = "#00b894", "#6a4ce2"                # insertion loss (S21, Sdd21), return loss (S11, Sdd11)
C_NEXT, C_FEXT, C_SCD = "#008a17", "#f2a600", "#ee7fac"
INK, INK2 = "#191919", "#666666"
RATE_COL = {16e9: C16, 32e9: C32}
SUMMARY = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


# ---------------------------------------------------------------------------------------------------------------------
# 1. Static cross-sections
# ---------------------------------------------------------------------------------------------------------------------
def static_single(w):
    mesh = mesh2d.microstrip(w, H_SUB, t=T_CU, refine=STATIC_REFINE)
    return rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"], F_REF,
                                   tan_d={"substrate": TAN_D})


def width_for(z_target, w0, w1):
    """Secant iteration on the static Z0(w) of the thick strip."""
    z0, z1 = static_single(w0).Z0, static_single(w1).Z0
    for _ in range(10):
        w2 = w1 - (z1 - z_target) * (w1 - w0) / (z1 - z0)
        w0, z0, w1 = w1, z1, w2
        st = static_single(w1)
        z1 = st.Z0
        if abs(z1 - z_target) < 5e-3:
            break
    return w1, st


log("static solves (secant on the width)")
W50, ST50 = width_for(Z_TARGET, 0.85e-3, 0.95e-3)
WNECK, STNECK = width_for(Z_NECK, 0.55e-3, 0.65e-3)
log(f"50 Ohm line: w = {W50 * 1e3:.4f} mm, Z0 = {ST50.Z0:.3f} Ohm, eps_eff = {ST50.eps_eff:.4f}, "
    f"C = {ST50.C[0, 0] * 1e12:.3f} pF/m, L_ext = {ST50.L[0, 0] * 1e9:.3f} nH/m, G(1 GHz) = {ST50.G[0, 0] * 1e3:.3f} mS/m")
log(f"neck-down: w = {WNECK * 1e3:.4f} mm, Z0 = {STNECK.Z0:.3f} Ohm, eps_eff = {STNECK.eps_eff:.4f}")
mesh_pair = mesh2d.coupled_microstrip(H_SUB, H_SUB, H_SUB, t=T_CU, refine=STATIC_REFINE)
STPAIR = rlgc_static.rlgc_static(mesh_pair, {"air": 1.0, "substrate": EPS_R}, ["strip1", "strip2"],
                                 ["ground", "walls"], F_REF, tan_d={"substrate": TAN_D})
STX = {}
for lab, sp in (("s = h", H_SUB), ("s = 3h", 3 * H_SUB)):         # two 50 Ohm traces, for crosstalk
    mx = mesh2d.coupled_microstrip(W50, sp, H_SUB, t=T_CU, refine=STATIC_REFINE)
    STX[lab] = rlgc_static.rlgc_static(mx, {"air": 1.0, "substrate": EPS_R}, ["strip1", "strip2"],
                                       ["ground", "walls"], F_REF, tan_d={"substrate": TAN_D})
STISO = static_single(H_SUB)
ZE, ZO = STPAIR.Z_even_odd
log(f"pair w = s = h: Z_even = {ZE:.2f}, Z_odd = {ZO:.2f}, Z_diff = 2 Z_odd = {2 * ZO:.2f} Ohm; isolated w = h strip "
    f"Z0 = {STISO.Z0:.2f} Ohm")
SUMMARY.update(w50_mm=W50 * 1e3, Z0_50=ST50.Z0, eps_eff_50=ST50.eps_eff, w_neck_mm=WNECK * 1e3, Z0_neck=STNECK.Z0,
               Z_even=ZE, Z_odd=ZO, Z_diff=2 * ZO, Z0_iso_pair_strip=STISO.Z0)

# ---------------------------------------------------------------------------------------------------------------------
# 2. Eddy-current R(f), L(f) of the 50 Ohm line
# ---------------------------------------------------------------------------------------------------------------------
log("eddy-current sweep")
emesh = mesh2d.strip_over_ground(W50, H_SUB, T_CU, T_CU, (EDDY_BOX, EDDY_BOX), h_skin=eddy.skin_depth(20e9, SIGMA_CU) / 2,
                                 w_gnd=EDDY_BOX / 2, grade=0.3, refine=EDDY_REFINE)
solver = eddy.EddySolver(emesh, {"strip1": SIGMA_CU, "ground_plane": SIGMA_CU})
F_TAB = np.unique(np.concatenate([[0.0], np.geomspace(1e3, 1e9, 19), np.arange(1, 26) * 1e9]))
sw = eddy.rl_sweep(solver, F_TAB, ["strip1"], "ground_plane")
TABLE = eddy.rlgc_table(F_TAB, sw["R"], sw["L"], ST50.C, ST50.G, F_REF)
eddy.save_rlgc(OUT / "si_rlgc_microstrip50", TABLE)
R_TAB, L_TAB = sw["R"][:, 0, 0], sw["L"][:, 0, 0]
R_TOP, L_TOP = R_TAB[-1], L_TAB[-1]
LINT_TOP = R_TOP / (2 * np.pi * F_TOP)
L_INF = L_TOP - LINT_TOP
log(f"eddy mesh {emesh.n_nodes} nodes; R = {R_TAB[0]:.3f} (DC), "
    + ", ".join(f"{R_TAB[F_TAB == fq][0]:.2f} ({fq / 1e9:g} GHz)" for fq in (1e9, 1e10, 25e9))
    + f" Ohm/m; L(25 GHz) = {L_TOP * 1e9:.3f} nH/m, L_inf = {L_INF * 1e9:.3f} nH/m vs static L_ext "
      f"{ST50.L[0, 0] * 1e9:.3f} nH/m ({L_INF / ST50.L[0, 0] - 1:+.2e}); strip share of the loss at 25 GHz "
      f"{sw['loss'][-1, 0, 0] / R_TOP * 100:.1f} %")
SUMMARY.update(eddy_nodes=emesh.n_nodes, R_dc=R_TAB[0], R_1GHz=R_TAB[F_TAB == 1e9][0], R_10GHz=R_TAB[F_TAB == 1e10][0],
               R_25GHz=R_TOP, L_inf_nH=L_INF * 1e9, L_ext_static_nH=ST50.L[0, 0] * 1e9)


def rl_of_f(f):
    """R(f), L(f) of the 50 Ohm line: table, then skin-effect asymptotics above F_TOP (module docstring, step 2)."""
    f = np.asarray(f, float)
    R, L = np.interp(f, F_TAB, R_TAB), np.interp(f, F_TAB, L_TAB)
    hi = f > F_TOP
    R[hi] = R_TOP * np.sqrt(f[hi] / F_TOP)
    L[hi] = L_TOP - LINT_TOP * (1 - np.sqrt(F_TOP / f[hi]))
    return R, L


def z_int50(f):
    """Internal impedance of the 50 Ohm line, R + j omega (L - L_inf) (Ohm/m)."""
    R, L = rl_of_f(f)
    return R + 2j * np.pi * np.asarray(f, float) * (L - L_INF)


# ---------------------------------------------------------------------------------------------------------------------
# 3-4. Line models and the channel
# ---------------------------------------------------------------------------------------------------------------------
def zy50(f):
    fe = np.maximum(f, F_FLOOR)
    R, L = rl_of_f(fe)
    Z = (R + 2j * np.pi * fe * L)[:, None, None]
    _, Y = tline.microstrip_zy(fe, ST50, EPS_R, TAN_D)
    return Z, Y


def zy_scaled(f, st, w):
    fe = np.maximum(f, F_FLOOR)
    return tline.microstrip_zy(fe, st, EPS_R, TAN_D, z_int=lambda ff: z_int50(ff) * (W50 / w))


def channel_s(f, first=L1):
    """S (F, 2, 2) of line(first) + neck-down + line(L2) on 50 Ohm."""
    Z, Y = zy50(f)
    Zn, Yn = zy_scaled(f, STNECK, WNECK)
    S = tline.cascade(tline.line_s(Z, Y, first, Z_REF), tline.line_s(Zn, Yn, L_NECK, Z_REF))
    return tline.cascade(S, tline.line_s(Z, Y, L2, Z_REF))


def pair_s(f, skew=0.0, st=None, w=H_SUB):
    Zp, Yp = zy_scaled(f, STPAIR if st is None else st, w)
    S = tline.line_s(Zp, Yp, L_PAIR, Z_REF)
    if skew > 0:
        Zi, Yi = zy_scaled(f, STISO, H_SUB)
        S = tline.cascade(S, sm.uncoupled_pair(sm.through(len(f)), tline.line_s(Zi, Yi, skew, Z_REF)))
    return S


log("frequency-domain responses")
FP = np.linspace(0, F_TOP, 2501)
SP = channel_s(FP)
Z5, Y5 = zy50(np.array([5e9]))
gam5, zc5 = tline.gamma_zc(Z5, Y5)
V_PHASE = 2 * np.pi * 5e9 / gam5[0, 0].imag
zc1 = tline.gamma_zc(*zy50(np.array([1e9])))[1][0, 0, 0]
log(f"line model at 1 GHz: Zc = {zc1.real:.2f} {zc1.imag:+.2f}j Ohm; v(5 GHz) = {V_PHASE / C_LIGHT:.4f} c; "
    f"alpha(5 GHz) = {gam5[0, 0].real * 8.686:.2f} dB/m")
for rate in RATES:
    fn = rate / 2
    k = np.argmin(abs(FP - fn))
    SUMMARY[f"IL_dB_at_{fn / 1e9:g}GHz"] = float(-db(SP[k, 1, 0]))
    SUMMARY[f"RL_dB_at_{fn / 1e9:g}GHz"] = float(-db(SP[k, 0, 0]))
    log(f"{rate / 1e9:g} Gb/s: IL at Nyquist {fn / 1e9:g} GHz = {-db(SP[k, 1, 0]):.2f} dB (illustrative budget "
        f"{IL_BUDGET[rate]:g} dB), |S11| = {db(SP[k, 0, 0]):.1f} dB")
worst_rl = db(SP[(FP > 0) & (FP <= RL_LIMIT[1]), 0, 0]).max()
SUMMARY["worst_S11_dB_to_16GHz"] = float(worst_rl)

# 3D-FEM block in the chain (1-20 GHz)
d3 = np.loadtxt(FIG / "data" / "si_m4_microstrip_3d.dat")
F3 = d3[:, 0]
S3 = np.empty((len(F3), 2, 2), complex)
S3[:, 0, 0], S3[:, 1, 0], S3[:, 0, 1], S3[:, 1, 1] = (d3[:, 1] + 1j * d3[:, 2], d3[:, 3] + 1j * d3[:, 4],
                                                      d3[:, 5] + 1j * d3[:, 6], d3[:, 7] + 1j * d3[:, 8])
S_chain3 = tline.cascade(S3, channel_s(F3, first=L1 - 0.02))
S_line3 = channel_s(F3)
dIL3 = db(S_chain3[:, 1, 0]) - db(S_line3[:, 1, 0])
log(f"3D block in the chain: |S21| (chain with 3D) - |S21| (all line model) = {dIL3[F3 == 8e9][0]:+.3f} dB at 8 GHz, "
    f"{dIL3[F3 == 16e9][0]:+.3f} dB at 16 GHz (3D block: PEC strip, constant tan d, dispersion included)")
SUMMARY.update(dIL_3D_8GHz=float(dIL3[F3 == 8e9][0]), dIL_3D_16GHz=float(dIL3[F3 == 16e9][0]))

# ---------------------------------------------------------------------------------------------------------------------
# 6. TDR
# ---------------------------------------------------------------------------------------------------------------------
log("TDR")
DF_T, FMAX_T = 20e6, 80e9
FT = np.arange(int(round(FMAX_T / DF_T)) + 1) * DF_T
ST_ = channel_s(FT)
TDR = sm.tdr(ST_[:, 0, 0], DF_T, TR_TDR, Z_REF, oversample=2)
t_tdr, z_tdr = TDR["t"], TDR["Z"]
T_NECK = 2 * L1 / V_PHASE
T_END = 2 * L_TOTAL / V_PHASE
win = lambda a, b: (t_tdr >= a) & (t_tdr <= b)                         # noqa: E731
z_lead = z_tdr[win(0.1e-9, 0.4e-9)].mean()
z_neck = z_tdr[win(T_NECK - 0.05e-9, T_NECK + 2 * L_NECK / V_PHASE + 0.05e-9)].max()
z_before_end = z_tdr[win(T_END - 0.15e-9, T_END - 0.1e-9)].mean()
t_neck_meas = sm.crossing_time(t_tdr, z_tdr, (z_lead + z_neck) / 2, t_start=0.3e-9, rising=True)
log(f"TDR: lead {z_lead:.2f} Ohm, neck-down peak {z_neck:.2f} Ohm (static Z0 {STNECK.Z0:.2f}) at "
    f"{t_neck_meas * 1e12:.1f} ps (2 l1 / v = {T_NECK * 1e12:.1f} ps), just before the far end {z_before_end:.2f} Ohm")
SUMMARY.update(TDR_lead=z_lead, TDR_neck_peak=z_neck, TDR_neck_time_ps=t_neck_meas * 1e12, TDR_before_end=z_before_end)

# ---------------------------------------------------------------------------------------------------------------------
# 6. Pulse responses and eyes
# ---------------------------------------------------------------------------------------------------------------------
BITS = channel.prbs(15)
EYES = {}
for rate in RATES:
    log(f"eye {rate / 1e9:g} Gb/s")
    ui = 1 / rate
    f, dt, N = channel.bit_grid(rate, NS, 20e-9)
    nwin = int(np.ceil(N / NS))
    bits_run = np.concatenate([BITS[-nwin:], BITS, BITS[:nwin]])
    H = channel_s(f)[:, 1, 0]
    r = channel.simulate_eye(H, rate, TR_TX * ui, bits_run, NS, 4 * NS)
    m0 = r["m0"]
    cursors = {k: float(r["p"][m0 + k * NS]) for k in range(-2, 7)}
    tt = (np.arange(r["traces"].shape[1]) - NS) / NS
    mask = sm.hexagon_mask(**MASK)
    nv = sm.mask_violations(tt, r["traces"], mask)
    mg = sm.mask_margin(tt, r["traces"], mask)
    m, pm = r["metrics"], r["pda_metrics"]
    EYES[rate] = dict(r=r, tt=tt, cursors=cursors, nv=nv, mg=mg, ui=ui, f=f, dt=dt, N=N, H=H)
    log(f"{rate / 1e9:g} Gb/s: main cursor {cursors[0]:.4f} V at t = {r['t_p'][m0] * 1e9:.4f} ns; pre-cursor "
        f"{cursors[-1]:+.4f}, post-cursors {cursors[1]:+.4f}, {cursors[2]:+.4f}, {cursors[3]:+.4f}; eye height "
        f"{m['height'] * 1e3:.1f} mV, width {m['width'] / ui:.3f} UI; PDA {pm['height'] * 1e3:.1f} mV, "
        f"{pm['width'] / ui:.3f} UI; illustrative mask: {nv} violations, margin {mg:.2f}")
    SUMMARY[f"eye_{rate / 1e9:g}G"] = dict(height_mV=m["height"] * 1e3, width_UI=m["width"] / ui,
                                           pda_height_mV=pm["height"] * 1e3, pda_width_UI=pm["width"] / ui,
                                           mask_violations=nv, mask_margin=mg, main_cursor=cursors[0],
                                           main_cursor_time_ns=float(r["t_p"][m0] * 1e9),
                                           cursors={str(k): v for k, v in cursors.items()})

# ---------------------------------------------------------------------------------------------------------------------
# 7. Crosstalk and mixed mode
# ---------------------------------------------------------------------------------------------------------------------
log("coupled pair")
SPP = pair_s(FP)
SPS = pair_s(FP, SKEW)
MM, MMS = sm.mixed_mode(SPP), sm.mixed_mode(SPS)
sig = sm.edge_sigma(TR_TDR)
n_pre_x = int(np.ceil(8 * sig * 2 * FMAX_T))
XT = {}
for lab, st_ in STX.items():
    Sf = pair_s(FP, st=st_, w=W50)
    xt = sm.classical_crosstalk(st_.L, st_.C, L_PAIR)
    t_x, vn, vf = sm.crosstalk_time(pair_s(FT, st=st_, w=W50), DF_T, sig, n_pre_x)
    cfn, cff = sm.next_fext_closed_form_time(t_x, xt, L_PAIR, sig)
    npk, fpk, cpk = (vn[np.argmax(np.abs(vn))], vf[np.argmax(np.abs(vf))], cff[np.argmax(np.abs(cff))])
    ze_, zo_ = st_.Z_even_odd
    XT[lab] = dict(xt=xt, vn=vn, vf=vf, next_pk=npk, fext_pk=fpk, S=Sf)
    log(f"50 Ohm traces, {lab}: Z_even {ze_:.1f}, Z_odd {zo_:.1f} Ohm, k_L = {xt['kL']:.4f}, k_C = {xt['kC']:.4f}; NEXT peak {npk * 1e3:+.2f} mV/V (classical "
        f"K_b = {xt['K_b'] * 1e3:.2f} mV/V); FEXT peak {fpk * 1e3:+.2f} mV/V (classical {cpk * 1e3:+.2f} mV/V); "
        + ", ".join(f"{fq / 1e9:g} GHz: NEXT {db(Sf[np.argmin(abs(FP - fq)), 1, 0]):.1f} dB, FEXT "
                    f"{db(Sf[np.argmin(abs(FP - fq)), 3, 0]):.1f} dB" for fq in (8e9, 16e9)))
    SUMMARY[f"crosstalk_{lab.replace(' ', '')}"] = dict(
        kL=xt["kL"], kC=xt["kC"], K_b=xt["K_b"], NEXT_peak_mV=npk * 1e3, FEXT_peak_mV=fpk * 1e3,
        FEXT_classical_peak_mV=cpk * 1e3,
        **{f"{n}_dB_{fq / 1e9:g}GHz": float(db(Sf[np.argmin(abs(FP - fq)), i, 0]))
           for fq in (8e9, 16e9) for n, i in (("NEXT", 1), ("FEXT", 3))})
xt = XT["s = h"]["xt"]
next_pk, fext_pk = XT["s = h"]["next_pk"], XT["s = h"]["fext_pk"]
for fq in (8e9, 16e9):
    k = np.argmin(abs(FP - fq))
    log(f"  differential pair w = s = h, {fq / 1e9:g} GHz: Sdd21 "
        f"{db(MM['Sdd21'][k]):.2f} dB, Sdd11 {db(MM['Sdd11'][k]):.1f} dB, Scd21 (no skew) {db(MM['Scd21'][k]):.0f} dB, "
        f"Scd21 ({SKEW * 1e3:g} mm skew) {db(MMS['Scd21'][k]):.1f} dB")
    SUMMARY[f"pair_{fq / 1e9:g}GHz"] = dict(Sdd21_dB=float(db(MM["Sdd21"][k])), Sdd11_dB=float(db(MM["Sdd11"][k])),
                                            Scd21_skew_dB=float(db(MMS["Scd21"][k])),
                                            Scd21_noskew_abs=float(abs(MM["Scd21"][k])))

# ---------------------------------------------------------------------------------------------------------------------
# 8. Sanity checks
# ---------------------------------------------------------------------------------------------------------------------
pas = max(sparams.passivity_violation(SP).max(), sparams.passivity_violation(SPP).max(), *[sparams.passivity_violation(d["S"]).max() for d in XT.values()],
          sparams.passivity_violation(SPS).max(), sparams.passivity_violation(S_chain3).max())
rec = max(sparams.reciprocity_error(SP).max(), sparams.reciprocity_error(SPP).max(),
          sparams.reciprocity_error(SPS).max())
e32 = EYES[32e9]
n_pre_c = e32["N"] // 4
h = channel.impulse_response(e32["H"], n_pre_c)
tc = (np.arange(e32["N"]) - n_pre_c) * e32["dt"]
pre_energy = float(np.sum(h[tc < 0] ** 2) / np.sum(h ** 2))
log(f"SANITY passivity: max(sigma_max - 1, 0) = {pas:.1e} (channel, pair, skewed pair, 3D chain); reciprocity "
    f"max |S - S^T| = {rec:.1e}; causality: impulse-response energy before t = 0 = {pre_energy:.1e} of the total")
SUMMARY.update(passivity_violation=float(pas), reciprocity_error=float(rec), precursor_energy=pre_energy)


# ---------------------------------------------------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------------------------------------------------
FS = [1.0]                                       # font scale: 1 for the composite, SINGLE_FS for the single panels
SINGLE_FS = 1.3                                  # single-panel PNGs are shown at reduced width in the README grid


def fs(size):
    """Explicit font sizes (and title pads) in points, scaled by FS[0]."""
    return size * FS[0]


def head(ax, title, note, extra=0):
    ax.set_title(title, fontweight="bold", pad=fs(24 + extra))
    ax.annotate(note, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, fs(5 + extra)), textcoords="offset points",
                ha="center", va="bottom", fontsize=fs(10.5), color=INK2, style="italic")
    ax.grid(alpha=0.3)


def panel_loss(ax):
    ax.plot(FP / 1e9, db(SP[:, 1, 0]), color=C_IL, lw=2.2, label="|S21| insertion loss (line model)")
    ax.plot(FP / 1e9, db(SP[:, 0, 0]), color=C_RL, lw=1.6, label="|S11| return loss")
    ax.plot(F3 / 1e9, db(S_chain3[:, 1, 0]), "o", ms=5, mfc="none", color=INK,
            label="|S21|, first 2 cm by 3D FEM (PEC)")
    for rate in RATES:
        fn = rate / 2
        ax.plot(FP / 1e9, sm.il_budget(FP, rate, IL_BUDGET[rate]), ls="--", lw=1.4, color=RATE_COL[rate],
                label=f"illustrative IL limit {rate / 1e9:g} Gb/s ({IL_BUDGET[rate]:g} dB at {fn / 1e9:g} GHz), "
                      f"not a standard")
        ax.axvline(fn / 1e9, color=RATE_COL[rate], lw=1, alpha=0.6)
        k = np.argmin(abs(FP - fn))
        ax.plot(fn / 1e9, db(SP[k, 1, 0]), "o", ms=8, color=RATE_COL[rate])
        ax.annotate(f"{db(SP[k, 1, 0]):.1f} dB\nat Nyquist {fn / 1e9:g} GHz", (fn / 1e9, db(SP[k, 1, 0])),
                    xytext=(6, 8), textcoords="offset points", fontsize=fs(10.5), color=INK)
    ax.plot(FP / 1e9, sm.limit_line(FP, [(0, RL_LIMIT[0]), (RL_LIMIT[1], RL_LIMIT[0])]), ls=":", lw=1.6,
            color=C_RL, label="illustrative RL limit (-10 dB to 16 GHz)")
    ax.set(xlim=(0, F_TOP / 1e9), ylim=(-62, 2), xlabel="frequency (GHz)", ylabel="dB")
    ax.legend(loc="lower left", fontsize=fs(9))
    head(ax, f"1  Insertion and return loss, {L_TOTAL * 100:g} cm FR-4 microstrip",
         "IL at the Nyquist frequency against the budget; |S11| below the limit")


def panel_tdr(ax):
    ax.plot(t_tdr * 1e9, z_tdr, color=C_IL, lw=2.2)
    ax.axhline(Z_REF, color=INK2, lw=1, ls="--")
    ax.annotate(f"line {z_lead:.1f} Ohm", (0.25, z_lead), xytext=(0, -22), textcoords="offset points", fontsize=fs(10.5))
    ax.annotate(f"neck-down {L_NECK * 1e3:g} mm: peak {z_neck:.1f} Ohm\n(true {STNECK.Z0:.1f}: section shorter\n"
                f"than the edge after 5 cm of loss)",
                (t_neck_meas * 1e9 + 0.04, z_neck), xytext=(12, -4), textcoords="offset points", fontsize=fs(10.5))
    ax.annotate(f"{z_before_end:.1f} Ohm late in time\n(low-frequency Zc)", (T_END * 1e9 - 0.12, z_before_end), xytext=(-150, 18),
                textcoords="offset points", fontsize=fs(10.5), arrowprops=dict(arrowstyle="-", color=INK2))
    ax.annotate("50 Ohm load", (T_END * 1e9 + 0.05, Z_REF), xytext=(4, -20), textcoords="offset points",
                fontsize=fs(10.5))
    ax.set(xlim=(-0.05, T_END * 1e9 + 0.4), ylim=(44, 64), xlabel="round-trip time (ns)",
           ylabel="TDR impedance (Ohm)")
    top = ax.secondary_xaxis("top", functions=(lambda t: t * 1e-9 * V_PHASE / 2 * 100,
                                               lambda d: d / 100 * 2 / V_PHASE * 1e9))
    top.set_xlabel("distance (cm)", fontsize=fs(11))
    head(ax, "2  TDR impedance profile, step 30 ps (20-80 %)",
         "impedance along the trace: discontinuities and their location", extra=36)


def panel_pulse(ax):
    for rate in RATES:
        e = EYES[rate]
        r, ui = e["r"], e["ui"]
        tm = r["t_p"][r["m0"]]
        ax.plot((r["t_p"] - tm) / ui, r["p"], color=RATE_COL[rate], lw=2,
                label=f"{rate / 1e9:g} Gb/s: main cursor {e['cursors'][0]:.3f} V at {tm * 1e9:.3f} ns")
        ks = np.arange(-2, 7)
        ax.plot(ks, [e["cursors"][k] for k in ks], "o", ms=7, color=RATE_COL[rate], mec="white", mew=1.5)
    e = EYES[32e9]
    ax.annotate(f"pre-cursor {e['cursors'][-1] * 1e3:+.0f} mV", (-1, e["cursors"][-1]), xytext=(-60, 30),
                textcoords="offset points", fontsize=fs(10.5), arrowprops=dict(arrowstyle="-", color=INK2))
    ax.annotate(f"post-cursors {e['cursors'][1] * 1e3:+.0f}, {e['cursors'][2] * 1e3:+.0f} mV (32 Gb/s)",
                (1, e["cursors"][1]), xytext=(25, 40), textcoords="offset points", fontsize=fs(10.5),
                arrowprops=dict(arrowstyle="-", color=INK2))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xlim=(-3, 8), xlabel="time from the main cursor (UI)", ylabel="pulse response (V per 1 V symbol)")
    ax.legend(loc="upper right", fontsize=fs(10))
    head(ax, "3  Pulse response, dots one UI apart (cursors)",
         "main cursor = signal; pre/post cursors = ISI to equalise")


def panel_eye(ax, rate):
    e = EYES[rate]
    r, tt, ui = e["r"], e["tt"], e["ui"]
    tr = r["traces"]
    yb = np.linspace(-0.6, 0.6, 241)
    hist = np.zeros((len(yb) - 1, tr.shape[1]))
    for j in range(tr.shape[1]):
        hist[:, j] = np.histogram(tr[:, j], bins=yb)[0]
    cmap = "Blues" if rate == 16e9 else "Oranges"
    ax.imshow(np.log10(1 + hist), origin="lower", aspect="auto", cmap=cmap,
              extent=(tt[0] - 0.5 / NS, tt[-1] + 0.5 / NS, yb[0], yb[-1]))
    ax.plot(tt, r["pda"] / 2, color=INK, ls="--", lw=1.3, label="peak-distortion worst case")
    ax.plot(tt, -r["pda"] / 2, color=INK, ls="--", lw=1.3)
    poly = sm.hexagon_mask(**MASK)
    poly = np.vstack([poly, poly[:1]])
    ax.fill(poly[:, 0], poly[:, 1], color="#ee7fac", alpha=0.45, label="illustrative mask (not a standard)")
    ax.plot(poly[:, 0], poly[:, 1], color="#c2185b", lw=1.5)
    m, pm = r["metrics"], r["pda_metrics"]
    ax.text(0.02, 0.97, f"eye height {m['height'] * 1e3:.0f} mV, width {m['width'] / ui:.2f} UI\n"
                        f"worst case (PDA) {pm['height'] * 1e3:.0f} mV, {pm['width'] / ui:.2f} UI\n"
                        f"mask: {e['nv']} hits, margin x{e['mg']:.2f}",
            transform=ax.transAxes, va="top", fontsize=fs(10.5),
            bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.9))
    ax.set(xlim=(-1, 1), ylim=(-0.6, 0.6), xlabel="time from the sampling instant (UI)", ylabel="received voltage (V)")
    ax.legend(loc="lower right", fontsize=fs(9.5))
    head(ax, f"{4 if rate == 16e9 else 5}  Eye, {rate / 1e9:g} Gb/s PRBS15, no equalisation",
         "eye height/width = margin for noise and jitter")


def panel_xt_freq(ax):
    for lab, ls in (("s = h", "-"), ("s = 3h", "--")):
        Sx = XT[lab]["S"]
        ax.plot(FP / 1e9, db(Sx[:, 1, 0]), color=C_NEXT, lw=2 if ls == "-" else 1.6, ls=ls,
                label=f"NEXT |S21|, {lab}")
        ax.plot(FP / 1e9, db(Sx[:, 3, 0]), color=C_FEXT, lw=2 if ls == "-" else 1.6, ls=ls,
                label=f"FEXT |S41|, {lab}")
    for rate in RATES:
        ax.axvline(rate / 2e9, color=RATE_COL[rate], lw=1, alpha=0.6)
    ax.set(xlim=(0, F_TOP / 1e9), ylim=(-80, 0), xlabel="frequency (GHz)", ylabel="dB")
    ax.legend(loc="lower right", fontsize=fs(10), ncol=2)
    head(ax, f"6  Crosstalk vs frequency, two 50 Ohm traces, {L_PAIR * 100:g} cm",
         "spacing s = h vs s = 3h; FEXT grows with frequency and length")


def panel_xt_time(ax):
    for lab, ls in (("s = h", "-"), ("s = 3h", "--")):
        d = XT[lab]
        lw = 2 if ls == "-" else 1.6
        ax.plot(t_x * 1e9, d["vn"] * 1e3, color=C_NEXT, lw=lw, ls=ls,
                label=f"near end (NEXT), {lab}: peak {d['next_pk'] * 1e3:+.0f} mV")
        ax.plot(t_x * 1e9, d["vf"] * 1e3, color=C_FEXT, lw=lw, ls=ls,
                label=f"far end (FEXT), {lab}: peak {d['fext_pk'] * 1e3:+.0f} mV")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xlim=(-0.2, 2 * xt["T_D"] * 1e9 + 1.0), xlabel="time (ns)", ylabel="victim voltage (mV per 1 V step)")
    ax.legend(loc="lower right", fontsize=fs(10))
    head(ax, "7  Crosstalk voltage, 1 V step (30 ps), 50 Ohm traces",
         "noise budget: mV of crosstalk per V of aggressor swing")


def panel_mixed(ax):
    ax.plot(FP / 1e9, db(MM["Sdd21"]), color=C_IL, lw=2.2, label="Sdd21 differential insertion loss")
    ax.plot(FP / 1e9, db(MM["Sdd11"]), color=C_RL, lw=1.6, label="Sdd11 differential return loss (100 Ohm)")
    ax.plot(FP / 1e9, db(MMS["Scd21"]), color=C_SCD, lw=2, label=f"Scd21 mode conversion, {SKEW * 1e3:g} mm skew")
    ax.text(0.98, 0.04, f"no skew: |Scd21| <= {np.abs(MM['Scd21']).max():.0e} (symmetric pair)",
            transform=ax.transAxes, ha="right", fontsize=fs(10.5), color=INK2)
    for rate in RATES:
        ax.axvline(rate / 2e9, color=RATE_COL[rate], lw=1, alpha=0.6)
    ax.set(xlim=(0, F_TOP / 1e9), ylim=(-75, 2), xlabel="frequency (GHz)", ylabel="dB")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=fs(10))
    head(ax, f"8  Differential pair (Z_diff = {2 * ZO:.0f} Ohm), {L_PAIR * 100:g} cm",
         "differential loss; skew converts signal to common-mode noise")


def panel_summary(ax):
    ax.axis("off")
    e16, e32_ = SUMMARY["eye_16G"], SUMMARY["eye_32G"]
    rows = [
        ("Line (rlgc_static + eddy)", f"w = {W50 * 1e3:.3f} mm, Z0 = {ST50.Z0:.2f} Ohm, eps_eff {ST50.eps_eff:.2f}"),
        ("R(f), eddy-current solve", f"{R_TAB[0]:.2f} / {SUMMARY['R_1GHz']:.1f} / {R_TOP:.1f} Ohm/m (DC/1/25 GHz)"),
        ("IL at Nyquist", f"{SUMMARY['IL_dB_at_8GHz']:.1f} dB (8 GHz), {SUMMARY['IL_dB_at_16GHz']:.1f} dB (16 GHz)"),
        ("worst |S11| to 16 GHz", f"{worst_rl:.1f} dB"),
        ("TDR", f"line {z_lead:.1f}, neck {z_neck:.1f}, end {z_before_end:.1f} Ohm"),
        ("Eye 16 Gb/s", f"{e16['height_mV']:.0f} mV x {e16['width_UI']:.2f} UI (PDA {e16['pda_height_mV']:.0f} mV)"),
        ("Eye 32 Gb/s", f"{e32_['height_mV']:.0f} mV x {e32_['width_UI']:.2f} UI (PDA {e32_['pda_height_mV']:.0f} mV)"),
        ("Crosstalk, 10 cm, s = h / 3h", f"NEXT {next_pk * 1e3:+.0f} / {XT['s = 3h']['next_pk'] * 1e3:+.0f}, FEXT "
                                       f"{fext_pk * 1e3:+.0f} / {XT['s = 3h']['fext_pk'] * 1e3:+.0f} mV/V"),
        ("Pair", f"Z_diff {2 * ZO:.1f} Ohm, Sdd21 {SUMMARY['pair_16GHz']['Sdd21_dB']:.1f} dB at 16 GHz"),
        ("Passivity / reciprocity", f"{pas:.0e} / {rec:.0e}"),
        ("Causality (energy t < 0)", f"{pre_energy:.0e}"),
    ]
    y = 0.96
    for k, v in rows:
        ax.text(0.0, y, k, fontsize=fs(11.5), fontweight="bold", transform=ax.transAxes, va="top")
        ax.text(0.0, y - 0.045, v, fontsize=fs(11.5), transform=ax.transAxes, va="top", color=INK)
        y -= 0.088
    ax.set_title("9  Numbers and sanity checks", fontweight="bold", pad=24)
    ax.annotate("line model: rlgc_static C, G + eddy R, L; tline; channel. 3D FEM: panel 1 dots only",
                xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="center",
                va="bottom", fontsize=fs(10), color=INK2, style="italic")


PANELS = [("si_insertion_return_loss", panel_loss), ("si_tdr", panel_tdr), ("si_pulse_response", panel_pulse),
          ("si_eye_16G", lambda ax: panel_eye(ax, 16e9)), ("si_eye_32G", lambda ax: panel_eye(ax, 32e9)),
          ("si_crosstalk_freq", panel_xt_freq), ("si_crosstalk_time", panel_xt_time),
          ("si_mixed_mode", panel_mixed), ("si_summary", panel_summary)]

log("figures")
fig, axs = plt.subplots(3, 3, figsize=(21, 18.5))
for ax, (_, fn) in zip(axs.ravel(), PANELS):
    fn(ax)
fig.suptitle(f"SI design dashboard: {L_TOTAL * 100:g} cm FR-4 microstrip channel (50 Ohm, 60 Ohm neck-down) and a "
             f"coupled pair, computed with si-fem's verified solvers", fontsize=16, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=3.0, w_pad=2.0)
fig.savefig(FIG / "si_dashboard.png", dpi=110)
plt.close(fig)
# Single panels: all fonts x SINGLE_FS so that they stay readable when shown at half width (README grid); the long
# legend of panel 1 goes below the axes, where it hides no curve.
FS[0] = SINGLE_FS
RC_SINGLE = {k: matplotlib.rcParams[k] * SINGLE_FS for k in
             ("font.size", "axes.titlesize", "axes.labelsize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize")}
with matplotlib.rc_context(RC_SINGLE):
    for name, fn in PANELS:
        if name == "si_summary":
            continue
        tall = name == "si_insertion_return_loss"
        fig, ax = plt.subplots(figsize=(8.5, 8.6 if tall else 6.6))
        fn(ax)
        if tall:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=fs(9.5), frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=130)
        plt.close(fig)

(OUT / "si_dashboard.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
log("done: figures/si_dashboard.png, figures/si_*.png, out/si_dashboard.json")
