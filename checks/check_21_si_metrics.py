r"""Check 21: SI metrics of the design dashboard (sifem/si_metrics.py): TDR, eye mask, NEXT/FEXT.

Every reference is a closed form (derived in the si_metrics docstring); lossless lines are built with `tline`
(verified by check 14) from explicit L, C, so that the reference values are known exactly. Targets fixed before the
first run, with the expected error stated:

  21.1  TDR of a matched lossless line (Zc = Z_ref = 50 Ohm, 10 cm, far end matched): Z_tdr(t) = 50 Ohm for all t.
        rho is zero up to round-off of S11 (~1e-16)                              max |Z_tdr - 50| < 1e-9 Ohm
  21.2  impedance step: 50 Ohm lead (5 cm, matched to the reference) ending in a load Z2 = 75 and 40 Ohm (the
        input of an infinitely long Z2 line). Plateau after the reflected edge: rho = (Z2 - 50)/(Z2 + 50) and
        Z_tdr = Z2. Band-limitation error E(f_max) ~ e^-62, so only round-off   rel. error of Z_tdr < 1e-6
  21.3  delay: lead 50 Ohm (l1 = 5 cm) + section 75 Ohm (l2 = 3 cm) + matched 50 Ohm termination, v = c/2. The 50 %
        point of the first reflected edge is at 2 l1/v; the falling edge (level Gamma -> Gamma^3) at 2(l1 + l2)/v,
        so their separation is 2 l2/v (= 400 ps). Interpolation error ~ (dt/sigma)^3 sigma << 0.1 ps
                                                                                   abs. error < 0.1 ps each
  21.4  rise time: matched lossless lead ending in a short; the measured 20-80 % rise of the reflected edge
        (0 -> -1) equals the stated 30 ps; same with a 10-90 % definition       rel. error < 1e-3
        First run: FAIL, 30.29 ps (9.6e-3) and 30.66 ps (2.2e-2). Diagnosis: the crossings were read by linear
        interpolation on dt = 5 ps = 0.28 sigma; away from the inflection point that error is second order,
        (dt^2/8)(t_p/sigma^2) per crossing = 0.15 ps (20/80 %) and 0.23 ps (10/90 %), the size observed; the
        estimate above (third order) holds only at the 50 % point (21.3). Fix: the waveform is evaluated 8x more
        densely by zero-padding the band-limited spectrum (`oversample=8`, exact trigonometric interpolation;
        expected error / 64). Target unchanged.
  21.5  lossy-line creep (the dashboard's TDR rises slowly along the line): semi-infinite line with small R and G
        (R = 5 Ohm/m, G = 1 mS/m, Z0 = sqrt(L/C) = 50 Ohm), source matched to Z0. First-order theory:
        rho(t) = (R/L - G/C) t / 4; the next term is relative (R/L + ...) t / 4 ~ 0.4 % at t = 1 ns.
        Least-squares slope of rho over t in [0.2, 1] ns                         rel. error < 1 %
  21.6  point-in-polygon of the mask test: centre, edge midpoints, vertices, points just outside/inside
        (strict interior)                                                         exact count
  21.7  ideal channel (pure delay), 16 Gb/s, PRBS7, Gaussian edges t_r(10-90) = 0.3 UI, illustrative hexagon mask
        (width 0.6 UI, flat 0.2 UI, height 0.6 V, swing 1 V): zero violations; margin s in (1, 0.5/0.3]
        (the rails at +-0.5 V bound the vertical scale)                          0 violations, 1 < s <= 1.667
  21.8  closed eye: RC low-pass with tau = 2 UI, same mask                         violations > 0, margin < 1
  21.9  NEXT in time: weakly coupled symmetric lossless pair (k_L = 0.02, k_C = 0.01, Z0 = 50 Ohm, v = c/2,
        l = 10 cm, all ports on Z0), Gaussian step 30 ps (20-80) on the aggressor. Reference
        K_b [u(t) - u(t - 2 T_D)], K_b = (k_L + k_C)/4. Formula first order in k: relative error O(k)
                                                                    max |v_near - ref| / K_b < 5 %
  21.10 FEXT in time: reference K_f l du/dt(t - T_D), K_f = -(k_L - k_C)/(2 v). Error O(k) plus the even/odd
        velocity split, relative (Delta T / sigma)^2 / 24 ~ 0.6 %         max |v_far - ref| / max |ref| < 5 %
  21.11 NEXT and FEXT in frequency, 0-10 GHz: K_b (1 - e^{-2 j w T_D}) and K_f l j w e^{-j w T_D} against S21 and
        S41 (complex). The velocity split adds (w Delta T)^2 / 24 <~ 0.7 % at 10 GHz
                                                  max |S21 - NEXT| / (2 K_b), max |S41 - FEXT| / max|FEXT| < 5 %
  21.12 first-order behaviour: with k_L, k_C halved, each of the four relative errors above is at most 0.6 x its
        value at the full coupling (an O(k) error halves)                         ratio <= 0.6
        Observed (first run): ratio 0.25, i.e. relative errors O(k^2), better than the bound. Reason: changing the
        sign of (k_L, k_C) swaps the even and odd modes (Z_o(k) = Z_e(-k), v_o(k) = v_e(-k)), and NEXT and FEXT
        are differences of the two modes' responses, hence odd functions of k: no k^2 term, the first neglected
        term is k^3, relative k^2.

Run: MEM=3000M sh tools/remote.sh python checks/check_21_si_metrics.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C_LIGHT

from sifem import channel, si_metrics as sm, tline

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 21.{key}  {quantity}  value={value:.6g}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS.setdefault(f"21.{key}", []).append(dict(quantity=quantity, value=float(value), reference=str(reference),
                                                    error=float(error), target=str(target), status=status))
    if not ok:
        FAILED.append(f"21.{key}")


def lossless(f, Z0, v, length, z_ref=50.0):
    """S (F, 2, 2) of a lossless line of impedance Z0 and velocity v; f = 0 evaluated at 1 Hz (S -> through)."""
    fe = np.maximum(f, 1.0)
    L, C = Z0 / v, 1 / (Z0 * v)
    Z, Y = tline.zy_from_rlgc(fe, 0.0, L, 0.0, C)
    return tline.line_s(Z, Y, length, z_ref)


def terminate(S, gamma_load):
    """Input reflection of a 2-port whose port 2 is loaded by reflection gamma_load (on the same reference)."""
    return S[:, 0, 0] + S[:, 0, 1] * S[:, 1, 0] * gamma_load / (1 - S[:, 1, 1] * gamma_load)


Z_REF, V = 50.0, C_LIGHT / 2
TR = 30e-12                                       # 20-80 % rise time
F_MAX, DF = 100e9, 50e6
f = np.arange(int(round(F_MAX / DF)) + 1) * DF
figdat = {}

# 21.1 matched line
S = lossless(f, 50.0, V, 0.10)
r = sm.tdr(S[:, 0, 0], DF, TR, Z_REF)
err = np.max(np.abs(r["Z"] - 50.0))
check(1, "TDR matched line max |Z - 50| (Ohm)", err, 0, err, "< 1e-9", err < 1e-9)

# 21.2 impedance step into a load Z2
l1 = 0.05
T1 = 2 * l1 / V
S_lead = lossless(f, 50.0, V, l1)
for Z2 in (75.0, 40.0):
    G2 = (Z2 - Z_REF) / (Z2 + Z_REF)
    r = sm.tdr(terminate(S_lead, G2), DF, TR, Z_REF)
    plateau = (r["t"] > T1 + 10 * r["sigma"]) & (r["t"] < T1 + 2e-9)
    zp = r["Z"][plateau]
    e = np.max(np.abs(zp - Z2)) / Z2
    check(2, f"TDR plateau behind a step to Z2 = {Z2:g} Ohm (rho ref {G2:.5f}; Ohm)", zp.mean(), Z2, e, "< 1e-6",
          e < 1e-6)
    figdat[f"step{Z2:g}"] = (r["t"], r["Z"])

# 21.3 delay of a section
l2 = 0.03
S_sec = lossless(f, 75.0, V, l2)
S_chain = tline.cascade(S_lead, S_sec)
G = (75.0 - 50.0) / 125.0
r = sm.tdr(S_chain[:, 0, 0], DF, TR, Z_REF)
t1 = sm.crossing_time(r["t"], r["rho"], G / 2, rising=True)
t2 = sm.crossing_time(r["t"], r["rho"], (G + G ** 3) / 2, t_start=t1 + 0.1e-9, rising=False)
check(3, "TDR first edge 50 % time (ps)", t1 * 1e12, f"{2 * l1 / V * 1e12:.4f}", abs(t1 - 2 * l1 / V) * 1e12,
      "< 0.1 ps", abs(t1 - 2 * l1 / V) < 1e-13)
check(3, "TDR section round trip t2 - t1 (ps)", (t2 - t1) * 1e12, f"{2 * l2 / V * 1e12:.4f}",
      abs(t2 - t1 - 2 * l2 / V) * 1e12, "< 0.1 ps", abs(t2 - t1 - 2 * l2 / V) < 1e-13)
figdat["section"] = (r["t"], r["Z"])

# 21.4 rise time on a short
for definition in ("20-80", "10-90"):
    r = sm.tdr(terminate(S_lead, -1.0), DF, TR, Z_REF, definition=definition, oversample=8)
    tr = sm.rise_time_measured(r["t"], r["rho"], 0.0, -1.0, definition)
    e = abs(tr - TR) / TR
    check(4, f"TDR measured {definition} rise time on a short (ps)", tr * 1e12, f"{TR * 1e12:g}", e, "< 1e-3",
          e < 1e-3)

# 21.5 lossy-line creep
Rl, Gl, Z0l = 5.0, 1e-3, 50.0
Ll, Cl = Z0l / V, 1 / (Z0l * V)
df5, fmax5 = 250e3, 60e9
f5 = np.arange(int(round(fmax5 / df5)) + 1) * df5
w5 = 2 * np.pi * np.maximum(f5, 1e-3)
Zc = np.sqrt((Rl + 1j * w5 * Ll) / (Gl + 1j * w5 * Cl))
S11 = (Zc - Z0l) / (Zc + Z0l)
S11[0] = (np.sqrt(Rl / Gl) - Z0l) / (np.sqrt(Rl / Gl) + Z0l)
r = sm.tdr(S11, df5, TR, Z0l)
win = (r["t"] >= 0.2e-9) & (r["t"] <= 1e-9)
slope = np.polyfit(r["t"][win], r["rho"][win], 1)[0]
ref = (Rl / Ll - Gl / Cl) / 4
check(5, "TDR creep d rho/dt of a lossy line (1/s)", slope, f"{ref:.6g}", abs(slope / ref - 1), "< 1e-2",
      abs(slope / ref - 1) < 1e-2)
figdat["creep"] = (r["t"], r["rho"], ref)

# 21.6 point in polygon
P = sm.hexagon_mask(0.6, 0.2, 0.6)
pts = np.array([[0, 0], [0.05, 0.1], [-0.29, 0.0], [0.19, 0.15],   # strictly inside: 4
                [0.3, 0.0], [0.1, 0.3], [0.0, -0.3],                  # vertex, vertex, edge midpoint (not strictly)
                [0.21, 0.15], [0.31, 0.0], [0.0, 0.3001]])            # just outside a slanted edge, tip, top edge
cnt = sm.mask_violations(pts[:, 0], pts[:, 1][None, :], P)            # one "trace" through the 10 points
check(6, "mask strict-interior count of 10 test points", cnt, 4, abs(cnt - 4), "exact", cnt == 4)

# 21.7 / 21.8 eye mask on an ideal and a closed channel
rate, ns = 16e9, 32
ui = 1 / rate
fe, dte, Ne = channel.bit_grid(rate, ns, 40 * ui)
bits = channel.prbs(7, 3 * 127)
n_pre = 4 * ns
mask = sm.hexagon_mask(0.6, 0.2, 0.6)
eyes = {}
for name, H in (("ideal", np.exp(-2j * np.pi * fe * 7.3 * ui)), ("RC tau = 2 UI", 1 / (1 + 2j * np.pi * fe * 2 * ui))):
    res = channel.simulate_eye(H, rate, 0.3 * ui, bits, ns, n_pre)
    tt = (np.arange(res["traces"].shape[1]) - ns) / ns
    nv = sm.mask_violations(tt, res["traces"], mask)
    mg = sm.mask_margin(tt, res["traces"], mask)
    eyes[name] = (tt, res["traces"], nv, mg)
    if name == "ideal":
        check(7, "ideal channel: mask violations", nv, 0, nv, "0", nv == 0)
        check(7, "ideal channel: mask margin scale", mg, "(1, 1.667]", 0.0, "1 < s <= 1.667",
              1 < mg <= 0.5 / 0.3 + 1e-9)
    else:
        check(8, "closed eye (RC 2 UI): mask violations", nv, "> 0", 0.0, "> 0", nv > 0)
        check(8, "closed eye (RC 2 UI): mask margin scale", mg, "< 1", 0.0, "< 1", mg < 1)


# 21.9-21.12 crosstalk
def pair_errors(kL, kC, length=0.10, plot=False):
    Z0, v = 50.0, V
    L11, C11 = Z0 / v, 1 / (Z0 * v)
    L = np.array([[L11, kL * L11], [kL * L11, L11]])
    C = np.array([[C11, -kC * C11], [-kC * C11, C11]])
    fe_ = np.maximum(f, 1.0)
    Z, Y = tline.zy_from_rlgc(fe_, 0.0, L, 0.0, C)
    S4 = tline.line_s(Z, Y, length, Z0)
    xt = sm.classical_crosstalk(L, C, length)
    sig = sm.edge_sigma(TR)
    n_pre_ = int(np.ceil(10 * sig * 2 * F_MAX))
    t, vn, vf = sm.crosstalk_time(S4, DF, sig, n_pre_)
    rn, rf = sm.next_fext_closed_form_time(t, xt, length, sig)
    e_n = np.max(np.abs(vn - rn)) / xt["K_b"]
    e_f = np.max(np.abs(vf - rf)) / np.max(np.abs(rf))
    band = f <= 10e9
    Nf, Ff = sm.next_fext_closed_form_freq(f[band], xt, length)
    e_nf = np.max(np.abs(S4[band, 1, 0] - Nf)) / (2 * xt["K_b"])
    e_ff = np.max(np.abs(S4[band, 3, 0] - Ff)) / np.max(np.abs(Ff))
    out = dict(e_n=e_n, e_f=e_f, e_nf=e_nf, e_ff=e_ff, xt=xt)
    if plot:
        out.update(t=t, vn=vn, vf=vf, rn=rn, rf=rf, f=f[band], S21=S4[band, 1, 0], S41=S4[band, 3, 0], Nf=Nf, Ff=Ff)
    return out


full = pair_errors(0.02, 0.01, plot=True)
half = pair_errors(0.01, 0.005)
xt = full["xt"]
print(f"         pair: K_b = {xt['K_b']:.5f}, K_f l = {xt['K_f'] * 0.10 * 1e12:.4f} ps, T_D = {xt['T_D'] * 1e12:.3f} ps")
check(9, "NEXT(t) max rel. error (k_L 0.02, k_C 0.01)", full["e_n"], 0, full["e_n"], "< 5e-2", full["e_n"] < 0.05)
check(10, "FEXT(t) max rel. error", full["e_f"], 0, full["e_f"], "< 5e-2", full["e_f"] < 0.05)
check(11, "NEXT(f) max rel. error 0-10 GHz", full["e_nf"], 0, full["e_nf"], "< 5e-2", full["e_nf"] < 0.05)
check(11, "FEXT(f) max rel. error 0-10 GHz", full["e_ff"], 0, full["e_ff"], "< 5e-2", full["e_ff"] < 0.05)
for k, name in (("e_n", "NEXT(t)"), ("e_f", "FEXT(t)"), ("e_nf", "NEXT(f)"), ("e_ff", "FEXT(f)")):
    ratio = half[k] / full[k]
    check(12, f"{name} error ratio, k halved ({half[k]:.3e} / {full[k]:.3e})", ratio, "<= 0.6", 0.0, "<= 0.6",
          ratio <= 0.6)

# figure
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
a = ax[0, 0]
for key, lab, col in (("step75", "50 Ohm lead -> 75 Ohm", "#257de0"), ("step40", "50 Ohm lead -> 40 Ohm", "#f47230"),
                      ("section", "75 Ohm section, 3 cm", "#00b894")):
    t, Z = figdat[key]
    a.plot(t * 1e12, Z, color=col, lw=2, label=lab)
a.set(xlim=(0, 1400), xlabel="round-trip time (ps)", ylabel="TDR impedance (Ohm)",
      title="21.2-21.3 TDR of impedance steps (t_r 30 ps)")
a.legend()
a = ax[0, 1]
t, rho, ref = figdat["creep"]
a.plot(t * 1e9, rho, color="#257de0", lw=2, label="TDR of a lossy line")
a.plot(t * 1e9, ref * t, color="#191919", ls="--", lw=1.5, label="(R/L - G/C) t / 4")
a.set(xlim=(0, 3), ylim=(-0.002, 0.03), xlabel="t (ns)", ylabel="rho", title="21.5 lossy-line creep")
a.legend()
for j, name in enumerate(("ideal", "RC tau = 2 UI")):
    a = ax[0, 2] if j == 0 else ax[1, 0]
    tt, tr_, nv, mg = eyes[name]
    a.plot(tt, tr_[:300].T, color="#257de0", alpha=0.08, lw=0.8)
    poly = np.vstack([mask, mask[:1]])
    a.fill(poly[:, 0], poly[:, 1], color="#f47230", alpha=0.35)
    a.plot(poly[:, 0], poly[:, 1], color="#f47230", lw=2)
    a.set(xlabel="t - t_sample (UI)", ylabel="V", title=f"21.{7 + j} {name}: {nv} violations, margin {mg:.2f}")
a = ax[1, 1]
a.plot(full["t"] * 1e9, full["vn"] * 1e3, color="#00b894", lw=2, label="NEXT, tline 4-port")
a.plot(full["t"] * 1e9, full["rn"] * 1e3, color="#191919", ls="--", lw=1.2, label="K_b [u(t) - u(t - 2T_D)]")
a.plot(full["t"] * 1e9, full["vf"] * 1e3, color="#f2a600", lw=2, label="FEXT, tline 4-port")
a.plot(full["t"] * 1e9, full["rf"] * 1e3, color="#666666", ls="--", lw=1.2, label="K_f l du/dt(t - T_D)")
a.set(xlim=(-0.2, 1.8), xlabel="t (ns)", ylabel="victim voltage (mV per V)", title="21.9-21.10 crosstalk in time")
a.legend(fontsize=9)
a = ax[1, 2]
a.plot(full["f"] / 1e9, np.abs(full["S21"]), color="#00b894", lw=2, label="|S21| (NEXT)")
a.plot(full["f"] / 1e9, np.abs(full["Nf"]), color="#191919", ls="--", lw=1.2, label="closed form")
a.plot(full["f"] / 1e9, np.abs(full["S41"]), color="#f2a600", lw=2, label="|S41| (FEXT)")
a.plot(full["f"] / 1e9, np.abs(full["Ff"]), color="#666666", ls="--", lw=1.2, label="closed form")
a.set(xlabel="f (GHz)", ylabel="|S|", title="21.11 crosstalk in frequency")
a.legend(fontsize=9)
for a in ax.ravel():
    a.grid(alpha=0.3)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "si_check21.png", dpi=130)
plt.close(fig)

(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "out" / "check_21.json").write_text(json.dumps(RESULTS, indent=1))
print(f"check 21: {'FAIL ' + ', '.join(FAILED) if FAILED else 'all PASS'}")
sys.exit(1 if FAILED else 0)
