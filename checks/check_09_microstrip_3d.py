"""Check 9 (PLAN.md): microstrip line, 3D FEM against the transmission-line models.

Object (``sifem.microstrip3d``, docstring sections 1-2): FR-4-like microstrip in a closed PEC box,
eps_r = 4.4, tan d = 0.02 (constant), h = 0.5 mm, zero-thickness PEC strip w = 0.91 mm, box a = 5 mm x
b = 2.5 mm, length l = 20 mm, 1-20 GHz in 1 GHz steps (20 points).

Models compared (same box, same materials, PEC conductors, so R = 0 in the line models):
  (A) 3D FEM, half model (PMC at x = 0), extruded graded mesh, three levels (LEVELS in microstrip3d);
  (B) static line model: rlgc_static C, G, L (Richardson over refine 1, 0.5, 0.25) + telegrapher;
  (C) full-wave line model: beta(f), Z_pi(f) of the 2D quasi-TEM mode (portmodes, Richardson over
      refine 1, 0.5) + telegrapher.
S-parameters on 50 Ohm through the Z_pi definition (V_m = Z_pi I_m, I_m the strip current), for the 3D
ports and for (C); (B) has one Z0. Errors are maxima over the 20 frequencies; S11 errors over S11 and S22.

Sub-checks (targets fixed before the first run of this script; L2 = finest level):
  09.1  max | |S21|_dB(A, L2) - |S21|_dB(B) |                       < 0.1 dB   (PLAN target)
  09.2  max | |S21|_dB(A, L2) - |S21|_dB(C) |                       < 0.02 dB
  09.3  max |S21(A, L2) - S21(C)| (complex, 50 Ohm)                 < 2e-2
  09.4  max |S11(A) - S11(C)| (complex, 50 Ohm)                     < 1e-2 at L2, decreasing over levels
  09.5  max |arg(S21(A, L2) / S21(C))|                              < 1 degree
  09.6  port mode on the 3D port mesh vs the 2D reference: max |Z_pi/Z_pi,ref - 1| < 1e-2 at L2 and
        decreasing over levels; max |beta/beta_ref - 1| < 1e-3 at L2
  09.7  3D propagation vs its own port mode (modal reference): max |S21 - exp(-j beta_port l)| < 1e-2 at
        L2 and decreasing over levels (z-discretisation pollution)
  09.8  modal |S11| of the uniform line (spurious port reflection)  < 5e-3 at L2
  09.9  two independent 2D solvers at 1 GHz (dispersion ~1e-4 there): |beta_C/beta_B - 1| and
        |Z_pi,C/Zc,B - 1|                                           < 1e-3 each
  09.10 box: the second mode of the lossless cross-section is evanescent at 20 GHz (beta^2/k0^2 < 0)
INFO lines: static vs full-wave model (the quasi-TEM dispersion, O(kappa^2)), impedance definitions
(Z_pv instead of Z_pi), box effect on Z0, copper loss from the eddy table (not in the 3D model), observed
orders, passivity/reciprocity per level, eye diagrams (3D channel vs line models).
Outputs: out/check_09.json, out/m4_microstrip_3d.s2p (L2, 50 Ohm), figures/m4_3d_*.png.

Run: MEM=6000M sh tools/remote.sh python checks/check_09_microstrip_3d.py
     (quick smoke test of the script: add --quick: level 0 only, 3 frequencies; not a check result)
"""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C0

from sifem import channel, portmodes, tline
from sifem import microstrip3d as ms
from sifem.sparams import reciprocity_error, sigma_max, write_touchstone, read_touchstone

ROOT = Path(__file__).resolve().parents[1]
QUICK = "--quick" in sys.argv
RESULTS, FAILED = {}, []
FREQS = np.array([1e9, 10e9, 20e9]) if QUICK else np.arange(1, 21) * 1e9
LEVEL_IDS = [0] if QUICK else [0, 1, 2]
F_REF = 1e9
g = ms.Geometry()
L = g.length


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 09.{key}  {quantity}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"09.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def info(text):
    print(f"INFO  {text}", flush=True)


def decreasing(e):
    return all(e[i + 1] < e[i] for i in range(len(e) - 1))


t_start = time.time()
print(f"Geometry: w = {g.w*1e3} mm, h = {g.h_sub*1e3} mm, eps_r = {g.eps_r}, tan d = {g.tan_d}, "
      f"box {g.a*1e3} x {g.b*1e3} mm, l = {L*1e3} mm; {len(FREQS)} frequencies", flush=True)

# ---------------------------------------------------------------------------------------------
# (B) static line model
stat = []
for ref in (1.0, 0.5, 0.25):
    st, mesh = ms.static_rlgc(g, ref, F_REF)
    stat.append(np.array([st.C[0, 0], st.G[0, 0], st.L[0, 0], st.C0[0, 0]]))
    print(f"  static refine {ref}: {mesh.n_nodes} nodes, Z0 = {st.Z0:.5f} Ohm, eps_eff = {st.eps_eff:.6f}",
          flush=True)
stat = np.array(stat)
order_st = np.log2(np.abs((stat[1] - stat[0]) / (stat[2] - stat[1])))
C_s, G_s, L_s, C0_s = ms.richardson(stat[1], stat[2])[0]
Z0_s = np.sqrt(L_s / C_s)
eps0_s = C_s / C0_s
info(f"static (Richardson): C = {C_s:.6e} F/m, G(1 GHz) = {G_s:.6e} S/m, L = {L_s:.6e} H/m, "
     f"Z0 = {Z0_s:.4f} Ohm, eps_eff = {eps0_s:.5f}; observed orders (C, G, L) = "
     + ", ".join(f"{o:.2f}" for o in order_st[:3]))
st_open, _ = ms.static_rlgc(ms.Geometry(a=60 * g.h_sub, b=60 * g.h_sub), 0.5, F_REF)
info(f"box effect: Z0 in the 5 x 2.5 mm box {Z0_s:.3f} Ohm vs {st_open.Z0:.3f} Ohm in a 30 x 30 mm box "
     f"({(Z0_s / st_open.Z0 - 1) * 100:+.2f} %); eps_eff {eps0_s:.4f} vs {st_open.eps_eff:.4f}")
ZB, YB = ms.static_zy(FREQS, C_s, G_s, L_s, F_REF)
gam_B, Zc_B = tline.gamma_zc(ZB, YB)
gam_B, Zc_B = gam_B[:, 0], Zc_B[:, 0, 0]
S_B = tline.line_s(ZB, YB, L, 50.0)

# ---------------------------------------------------------------------------------------------
# (C) full-wave line model
fw = {}
for ref in (1.0, 0.5):
    t = time.time()
    fw[ref], _ = ms.fullwave_line(g, FREQS, refine=ref)
    print(f"  full-wave 2D refine {ref}: {fw[ref]['n_nodes']} nodes ({time.time() - t:.0f} s)", flush=True)
ref_C = {}
for k in ("beta", "Z_pi", "Z_pv_x0", "Z_pv_xw4"):
    ref_C[k], ref_C[k + "_corr"] = ms.richardson(fw[1.0][k], fw[0.5][k])
beta_C, Zpi_C = ref_C["beta"], ref_C["Z_pi"]
info(f"2D reference uncertainty (Richardson correction, max over f): beta {np.abs(ref_C['beta_corr'] / beta_C).max():.1e}, "
     f"Z_pi {np.abs(ref_C['Z_pi_corr'] / Zpi_C).max():.1e} (relative)")
S_C = tline.line_s(*ms.fullwave_zy(1j * beta_C, Zpi_C), L, 50.0)
S_Cpv = tline.line_s(*ms.fullwave_zy(1j * beta_C, ref_C["Z_pv_xw4"]), L, 50.0)

# 09.9: two independent 2D solvers at 1 GHz
k1 = int(np.argmin(np.abs(FREQS - 1e9)))
eb = abs(beta_C[k1] / (-1j * gam_B[k1]) - 1)
ez = abs(Zpi_C[k1] / Zc_B[k1] - 1)
check(9, "1 GHz: |beta_C/beta_B - 1|, |Z_pi,C/Zc_B - 1| (two 2D solvers)", f"{eb:.2e}, {ez:.2e}",
      0, max(eb, ez), "<1e-3 each", eb < 1e-3 and ez < 1e-3)

# 09.10: box mode
pm_l, _ = ms.port_mesh_2d(g.lossless(), refine=1.0)
k0 = 2 * np.pi * 20e9 / C0
modes = portmodes.solve_modes(pm_l, 20e9, n_modes=3, beta2=(1.001 * k0 * np.sqrt(g.eps_r)) ** 2)
b2 = [float((m.beta ** 2 / k0 ** 2).real) for m in modes]
info(f"lossless cross-section at 20 GHz: beta^2/k0^2 = {', '.join(f'{x:.4f}' for x in b2)}")
check(10, "second mode beta^2/k0^2 at 20 GHz (box mode)", f"{b2[1]:.4f}", "<0", b2[1], "<0", b2[1] < 0)

# INFO: dispersion (B) vs (C)
w = 2 * np.pi * FREQS
eps_eff_C = (beta_C ** 2).real / (w / C0) ** 2
kap2 = (w / C0 * g.h_sub) ** 2 * (g.eps_r - 1)
disp = eps_eff_C / eps0_s - 1
info("quasi-TEM dispersion: f [GHz], eps_eff(f)/eps_eff(0) - 1, divided by kappa^2 = (k0 h)^2 (eps_r - 1), "
     "Z_pi/Z0 - 1, Z_pv(x=0)/Z0 - 1:")
for k in sorted({0, len(FREQS) // 4, len(FREQS) // 2, len(FREQS) - 1}):
    info(f"   {FREQS[k] / 1e9:5.1f}  {disp[k]:+.4e}  {disp[k] / kap2[k]:.4f}  "
         f"{abs(Zpi_C[k]) / Z0_s - 1:+.4e}  {abs(ref_C['Z_pv_x0'][k]) / Z0_s - 1:+.4e}")
dB_BC = np.abs(ms.to_db(S_B[:, 1, 0]) - ms.to_db(S_C[:, 1, 0]))
info(f"static vs full-wave line model: max | |S21|_dB diff | = {dB_BC.max():.4f} dB, max |dS21| = "
     f"{np.abs(S_B[:, 1, 0] - S_C[:, 1, 0]).max():.3e}, max |dS11| = {np.abs(S_B[:, 0, 0] - S_C[:, 0, 0]).max():.3e}, "
     f"phase at {FREQS[-1] / 1e9:g} GHz {np.degrees(np.angle(S_B[-1, 1, 0] / S_C[-1, 1, 0])):+.2f} deg")
info(f"alpha at {FREQS[-1] / 1e9:g} GHz: static {gam_B[-1].real:.4f} Np/m, full-wave {-beta_C[-1].imag:.4f} Np/m")

# INFO: copper loss estimate (not in the 3D model)
Rf = np.interp(FREQS, ms.R_EDDY_F, ms.R_EDDY)
ZBc, YBc = ms.static_zy(FREQS, C_s, G_s, L_s, F_REF, R=Rf, L_int=Rf / w)
S_Bc = tline.line_s(ZBc, YBc, L, 50.0)
dcu = ms.to_db(S_Bc[:, 1, 0]) - ms.to_db(S_B[:, 1, 0])
info("copper (eddy table of check 4, w = 1 mm, t = 35 um) would add to |S21| (dB) at "
     + ", ".join(f"{FREQS[k] / 1e9:g} GHz: {dcu[k]:+.4f}" for k in sorted({0, len(FREQS) // 2, len(FREQS) - 1}))
     + f"; dielectric loss alone {ms.to_db(S_B[-1, 1, 0]):.3f} dB at {FREQS[-1] / 1e9:g} GHz")

# ---------------------------------------------------------------------------------------------
# (A) 3D FEM, levels
lev = []
for li in LEVEL_IDS:
    print(f"  3D level {li}: {ms.LEVELS[li]}", flush=True)
    t = time.time()
    r = ms.sweep_3d(g, li, FREQS)
    S = r["S"]
    S50 = ms.modal_to_ref(S, r["Z_pi"], r["I"])
    S50pv = ms.modal_to_ref(S, r["Z_pv"], r["I"])
    e = dict(level=li, N2=int(r["N2"]), n_edges=int(r["n_edges"]), summary=r["summary"],
             nnz_LU=max(s["nnz_LU"] for s in r["stats"]), t_factor=float(np.mean([s["t_factor"] for s in r["stats"]])),
             residual=max(s["residual"] for s in r["stats"]))
    e["db_B"] = float(np.abs(ms.to_db(S50[:, 1, 0]) - ms.to_db(S_B[:, 1, 0])).max())
    e["db_C"] = float(np.abs(ms.to_db(S50[:, 1, 0]) - ms.to_db(S_C[:, 1, 0])).max())
    e["s21_C"] = float(np.abs(S50[:, 1, 0] - S_C[:, 1, 0]).max())
    e["s11_C"] = float(max(np.abs(S50[:, 0, 0] - S_C[:, 0, 0]).max(), np.abs(S50[:, 1, 1] - S_C[:, 1, 1]).max()))
    e["phase_C_deg"] = float(np.degrees(np.abs(np.angle(S50[:, 1, 0] / S_C[:, 1, 0]))).max())
    e["s21_B"] = float(np.abs(S50[:, 1, 0] - S_B[:, 1, 0]).max())
    e["zc_port"] = float(np.abs(r["Z_pi"] / Zpi_C[:, None] - 1).max())
    e["beta_port"] = float(np.abs(r["beta"] / beta_C[:, None] - 1).max())
    e["prop"] = float(np.abs(S[:, 1, 0] - np.exp(-1j * r["beta"][:, 0] * L)).max())
    e["modal_s11"] = float(np.abs(S[:, [0, 1], [0, 1]]).max())
    e["ports_identical"] = float(np.abs(r["Z_pi"][:, 0] - r["Z_pi"][:, 1]).max())
    e["recip"] = float(reciprocity_error(S50).max())
    e["sigma_max"] = float(sigma_max(S50).max())
    e["pv_vs_pi_db"] = float(np.abs(ms.to_db(S50pv[:, 1, 0]) - ms.to_db(S50[:, 1, 0])).max())
    e["pv_vs_pi_s11"] = float(np.abs(S50pv[:, 0, 0] - S50[:, 0, 0]).max())
    e["pv_db_Cpv"] = float(np.abs(ms.to_db(S50pv[:, 1, 0]) - ms.to_db(S_Cpv[:, 1, 0])).max())
    print(f"  level {li}: N2 = {e['N2']}, {e['n_edges']} edges, LU {e['nnz_LU']:.3e}, factor {e['t_factor']:.1f} s/f, "
          f"total {time.time() - t:.0f} s", flush=True)
    print(f"    dB vs B {e['db_B']:.4f}, dB vs C {e['db_C']:.4f}, |dS21| vs C {e['s21_C']:.3e}, |dS11| vs C "
          f"{e['s11_C']:.3e}, phase {e['phase_C_deg']:.3f} deg, Zc port {e['zc_port']:.3e}, beta port "
          f"{e['beta_port']:.3e}, propagation {e['prop']:.3e}, modal |S11| {e['modal_s11']:.3e}", flush=True)
    lev.append(e)
    lev[-1]["_S50"], lev[-1]["_S"], lev[-1]["_S50pv"] = S50, S, S50pv
    lev[-1]["_Zpi"], lev[-1]["_beta"] = r["Z_pi"], r["beta"]
    del r

fin = lev[-1]
S50 = fin["_S50"]
hs = [ms.LEVELS[e["level"]]["h_strip"] for e in lev]


def orders(err):
    return [float(np.log(err[i] / err[i + 1]) / np.log(hs[i] / hs[i + 1])) for i in range(len(err) - 1)]


for key in ("s11_C", "zc_port", "prop", "s21_C"):
    info(f"{key}: " + ", ".join(f"{e[key]:.3e}" for e in lev) + "; observed orders vs h_strip: "
         + ", ".join(f"{o:.2f}" for o in orders([e[key] for e in lev])))
info("dB error vs C per level: " + ", ".join(f"{e['db_C']:.4f}" for e in lev)
     + "; vs B: " + ", ".join(f"{e['db_B']:.4f}" for e in lev))
info("passivity/reciprocity per level (S_50): sigma_max " + ", ".join(f"{e['sigma_max']:.6f}" for e in lev)
     + "; |S - S^T| " + ", ".join(f"{e['recip']:.1e}" for e in lev)
     + "; |Z_pi port 1 - port 2| " + ", ".join(f"{e['ports_identical']:.1e}" for e in lev))
info(f"impedance definition (L{fin['level']}): 3D with Z_pv (x = w/4) instead of Z_pi changes |S21| by up to "
     f"{fin['pv_vs_pi_db']:.4f} dB and S11 by {fin['pv_vs_pi_s11']:.3e}; 3D(Z_pv) vs line model C(Z_pv): "
     f"{fin['pv_db_Cpv']:.4f} dB")

check(1, f"max ||S21|_dB(3D L{fin['level']}) - |S21|_dB(static RLGC line)|", f"{fin['db_B']:.4f} dB", "line model B",
      fin["db_B"], "<0.1 dB", fin["db_B"] < 0.1)
check(2, f"max ||S21|_dB(3D L{fin['level']}) - |S21|_dB(full-wave line)|", f"{fin['db_C']:.4f} dB", "line model C",
      fin["db_C"], "<0.02 dB", fin["db_C"] < 0.02)
check(3, "max |S21(3D) - S21(C)| complex, 50 Ohm", f"{fin['s21_C']:.3e}", "line model C", fin["s21_C"],
      "<2e-2", fin["s21_C"] < 2e-2)
e11 = [e["s11_C"] for e in lev]
check(4, "max |S11(3D) - S11(C)| complex, 50 Ohm (finest; decreasing)", f"{fin['s11_C']:.3e}", "line model C",
      fin["s11_C"], "<1e-2 and decreasing", fin["s11_C"] < 1e-2 and decreasing(e11))
check(5, "max |arg(S21(3D)/S21(C))| (deg)", f"{fin['phase_C_deg']:.4f}", 0, fin["phase_C_deg"], "<1 deg",
      fin["phase_C_deg"] < 1)
ezc = [e["zc_port"] for e in lev]
ok6 = fin["zc_port"] < 1e-2 and decreasing(ezc) and fin["beta_port"] < 1e-3
check(6, "port mode on the 3D mesh: max |Z_pi/Z_ref - 1| (decreasing), max |beta/beta_ref - 1|",
      f"{fin['zc_port']:.3e}, {fin['beta_port']:.3e}", "2D reference", max(fin["zc_port"], fin["beta_port"]),
      "<1e-2 and decreasing; <1e-3", ok6)
epr = [e["prop"] for e in lev]
check(7, "max |S21 - exp(-j beta_port l)| modal (finest; decreasing)", f"{fin['prop']:.3e}", "own port mode",
      fin["prop"], "<1e-2 and decreasing", fin["prop"] < 1e-2 and decreasing(epr))
check(8, "max modal |S11|, |S22| (uniform line)", f"{fin['modal_s11']:.3e}", 0, fin["modal_s11"], "<5e-3",
      fin["modal_s11"] < 5e-3)

# ---------------------------------------------------------------------------------------------
# Touchstone (finest, 50 Ohm)
fn = write_touchstone(ROOT / "out" / "m4_microstrip_3d", FREQS, S50, z0=50.0,
                      comments=f"si-fem 3D FEM microstrip, l = {L*1e3:g} mm, level {fin['level']}, "
                               "50 Ohm power waves (Z_pi port definition)")
f2, S2, _ = read_touchstone(fn)
info(f"Touchstone {Path(fn).name}: round trip max |dS| = {np.abs(S2 - S50).max():.1e}")

# ---------------------------------------------------------------------------------------------
# eye diagrams: 3D channel vs line models, same band-limited data path
rate, ns = 10e9, 32
ui = 1 / rate
fe, dt, N = channel.bit_grid(rate, ns, 6e-9)
bits = np.tile(channel.prbs(9), 4)
eyes = {}
for name, S_ in (("3D FEM", S50), ("full-wave line", S_C), ("static RLGC line", S_B)):
    H = channel.resample(FREQS, S_[:, 1, 0], fe, taper=0.1)
    eyes[name] = channel.simulate_eye(H, rate, 0.4 * ui, bits, ns, n_pre=4 * ns)
    mtr = eyes[name]["metrics"]
    info(f"eye {rate / 1e9:g} Gb/s through {name}: height {mtr['height']:.4f} V (swing 1 V), width "
         f"{mtr['width'] / ui:.3f} UI")

# ---------------------------------------------------------------------------------------------
# figures
fd = FREQS / 1e9
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
ax[0, 0].plot(fd, ms.to_db(S_C[:, 1, 0]), "k-", label="full-wave line model (C)")
ax[0, 0].plot(fd, ms.to_db(S_B[:, 1, 0]), "k--", label="static RLGC line model (B)")
for e, mk in zip(lev, "^so"):
    ax[0, 0].plot(fd, ms.to_db(e["_S50"][:, 1, 0]), mk, mfc="none", label=f"3D FEM level {e['level']}")
ax[0, 0].set(xlabel="f (GHz)", ylabel="|S21| (dB)", title="Insertion loss, 50 Ohm (PEC conductors)")
ax[0, 0].legend(fontsize=8)
ax[0, 1].plot(fd, ms.to_db(S_C[:, 0, 0]), "k-", label="C")
ax[0, 1].plot(fd, ms.to_db(S_B[:, 0, 0]), "k--", label="B")
for e, mk in zip(lev, "^so"):
    ax[0, 1].plot(fd, ms.to_db(e["_S50"][:, 0, 0]), mk, mfc="none", label=f"3D level {e['level']}")
ax[0, 1].set(xlabel="f (GHz)", ylabel="|S11| (dB)", title="Return loss, 50 Ohm (Z_pi definition)")
ax[0, 1].legend(fontsize=8)
for e, mk in zip(lev, "^so"):
    ax[1, 0].plot(fd, ms.to_db(e["_S50"][:, 1, 0]) - ms.to_db(S_C[:, 1, 0]), mk + "-", mfc="none",
                  label=f"3D level {e['level']} - C")
ax[1, 0].plot(fd, ms.to_db(S_B[:, 1, 0]) - ms.to_db(S_C[:, 1, 0]), "k--", label="B - C (dispersion)")
ax[1, 0].axhspan(-0.1, 0.1, color="0.9", zorder=0, label="+-0.1 dB")
ax[1, 0].set(xlabel="f (GHz)", ylabel="dB", title="|S21| differences")
ax[1, 0].legend(fontsize=8)
for e, mk in zip(lev, "^so"):
    ax[1, 1].plot(fd, np.degrees(np.angle(e["_S50"][:, 1, 0] / S_C[:, 1, 0])), mk + "-", mfc="none",
                  label=f"3D level {e['level']} - C")
ax[1, 1].plot(fd, np.degrees(np.angle(S_B[:, 1, 0] / S_C[:, 1, 0])), "k--", label="B - C (dispersion)")
ax[1, 1].set(xlabel="f (GHz)", ylabel="deg", title="Phase of S21 differences")
ax[1, 1].legend(fontsize=8)
for a_ in ax.ravel():
    a_.grid(alpha=0.3)
fig.suptitle(f"Microstrip w = {g.w*1e3:g} mm on h = {g.h_sub*1e3:g} mm FR-4 (eps_r {g.eps_r}, tan d {g.tan_d}), "
             f"l = {L*1e3:g} mm, PEC box {g.a*1e3:g} x {g.b*1e3:g} mm", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "m4_3d_sparams.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(fd, eps_eff_C, "k-", label="full-wave (portmodes)")
ax[0].axhline(eps0_s, color="k", ls="--", label="static C/C0")
ax[0].set(xlabel="f (GHz)", ylabel="eps_eff", title="Quasi-TEM dispersion")
ax[0].legend()
ax[1].plot(fd, Zpi_C.real, "k-", label="Z_pi (power-current)")
ax[1].plot(fd, ref_C["Z_pv_x0"].real, "C0-", label="Z_pv, line at x = 0")
ax[1].plot(fd, ref_C["Z_pv_xw4"].real, "C1-", label="Z_pv, line at x = w/4")
ax[1].axhline(Z0_s, color="k", ls="--", label="static Z0")
ax[1].plot(fd, fin["_Zpi"][:, 0].real, "o", mfc="none", label=f"Z_pi on the 3D port mesh (L{fin['level']})")
ax[1].set(xlabel="f (GHz)", ylabel="Re Zc (Ohm)", title="Characteristic impedance: definitions")
ax[1].legend(fontsize=8)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "m4_3d_dispersion.png", dpi=150)
plt.close(fig)

if len(lev) > 1:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    hh = np.array(hs) * 1e3
    for key, lab in (("s11_C", "max |S11 - S11_C| (50 Ohm)"), ("s21_C", "max |S21 - S21_C| (50 Ohm)"),
                     ("zc_port", "max |Z_pi,port / Z_ref - 1|"), ("prop", "max |S21 - exp(-j beta_port l)|")):
        ax.loglog(hh, [e[key] for e in lev], "o-", label=lab)
    ax.loglog(hh, lev[0]["zc_port"] * (hh / hh[0]) ** 2, "k:", label="O(h^2)")
    ax.set(xlabel="h_strip (mm) of the cross-section mesh", ylabel="error",
           title="3D FEM convergence (dz refined with h)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m4_3d_convergence.png", dpi=150)
    plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for a_, (name, r_) in zip(ax, eyes.items()):
    two = r_["traces"]
    tt = (np.arange(two.shape[1]) - ns) / ns
    a_.plot(tt, two.T, color="C0", alpha=0.05, lw=0.6)
    m_ = r_["metrics"]
    a_.set_title(f"{name}: EH {m_['height'] * 1e3:.0f} mV, EW {m_['width'] / ui:.2f} UI", fontsize=9)
    a_.set_xlabel("t - t_sample (UI)")
    a_.grid(alpha=0.3)
ax[0].set_ylabel("received voltage (V), swing 1 V")
fig.suptitle(f"PRBS9 at {rate / 1e9:g} Gb/s, t_r = 0.4 UI, through the 20 mm microstrip (S21 on 50 Ohm, "
             "data 1-20 GHz, tapered); PEC conductors", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "m4_3d_eye.png", dpi=130)
plt.close(fig)

# ---------------------------------------------------------------------------------------------
out = dict(results=RESULTS, freqs=FREQS.tolist(), geometry=g.__dict__,
           static=dict(C=C_s, G_ref=G_s, L=L_s, C0=C0_s, Z0=Z0_s, eps_eff=eps0_s, orders=order_st.tolist()),
           fullwave=dict(beta=[str(x) for x in beta_C], Z_pi=[str(x) for x in Zpi_C],
                         eps_eff=eps_eff_C.tolist(), Z_pv_x0=[str(x) for x in ref_C["Z_pv_x0"]]),
           levels=[{k: v for k, v in e.items() if not k.startswith("_")} for e in lev],
           eyes={k: dict(height=v["metrics"]["height"], width_ui=v["metrics"]["width"] / ui) for k, v in eyes.items()},
           copper_dB=dcu.tolist(), quick=QUICK, seconds=time.time() - t_start)
(ROOT / "out" / ("check_09_quick.json" if QUICK else "check_09.json")).write_text(json.dumps(out, indent=1, default=str))
print(f"total {time.time() - t_start:.0f} s", flush=True)
sys.exit(1 if FAILED else 0)
