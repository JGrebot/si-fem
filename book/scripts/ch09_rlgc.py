"""Chapter 9: the RLGC(f) table of the 50 Ohm FR-4 microstrip (light script: reads files, solves nothing).

Reads the eddy-current table written by examples/si_dashboard.py (out/si_rlgc_microstrip50.csv: R(f), L(f) of the
strip over a copper ground; C and G(f_ref) of the static solve) and the dashboard numbers (out/si_dashboard.json).
Builds C(f), G(f) of the line exactly as the dashboard's line model does (tline.microstrip_zy): the causal
Djordjevic-Sarkar substrate permittivity and the affine filling-factor interpolation between C0 (air) and C.

Output: figures/data/ch09_rlgc.dat (f_GHz R L_nH G_mS C_pF Gc_mS), figures/data/ch09_rlgc_numbers.txt.
Run (laptop): ~/miniconda3/envs/pysdevice/bin/python -I book/scripts/ch09_rlgc.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
import numpy as np
from scipy.constants import c as C_LIGHT

from ch09_common import EPS_R, TAN_D, F_REF, OUT, Log, read_rlgc_table, write_table  # noqa: E402
from sifem import tline  # noqa: E402

log = Log("ch09_rlgc_numbers.txt")
f, R, L = read_rlgc_table(OUT / "si_rlgc_microstrip50.csv")
tab = np.loadtxt(OUT / "si_rlgc_microstrip50.csv", delimiter=",", skiprows=1)
G_tab, C = tab[:, 3], tab[0, 4]
summ = json.loads((OUT / "si_dashboard.json").read_text())
L_ext = summ["L_ext_static_nH"] * 1e-9
C0 = 1 / (C_LIGHT ** 2 * L_ext)               # L_ext = mu0 eps0 / C0
log(f"static 50 Ohm line: w = {summ['w50_mm']:.4f} mm, Z0 = {summ['Z0_50']:.3f} Ohm, eps_eff = {summ['eps_eff_50']:.4f}")
log(f"C = {C * 1e12:.3f} pF/m, L_ext = {L_ext * 1e9:.3f} nH/m, C0 = 1/(c^2 L_ext) = {C0 * 1e12:.3f} pF/m, "
    f"C/C0 = {C / C0:.4f}")
q = EPS_R * (C - C0) / ((EPS_R - 1) * C)
log(f"electric filling factor of the substrate q = eps_r (C - C0)/((eps_r - 1) C) = {q:.4f}; "
    f"geometric (eps_eff - 1)/(eps_r - 1) = {(C / C0 - 1) / (EPS_R - 1):.4f}")
k1 = np.argmin(abs(f - F_REF))
G_aff = 2 * np.pi * F_REF * (C - C0) * EPS_R * TAN_D / (EPS_R - 1)
log(f"G(1 GHz): complex static solve {G_tab[k1] * 1e3:.3f} mS/m; affine (secant) model of the line model "
    f"{G_aff * 1e3:.3f} mS/m ({G_aff / G_tab[k1] - 1:+.2%}); omega C tan d = {2 * np.pi * F_REF * C * TAN_D * 1e3:.3f} mS/m")
for fq in (0.0, 1e6, 1e9, 1e10, 2e10, 2.5e10):
    k = np.argmin(abs(f - fq))
    log(f"f = {f[k] / 1e9:g} GHz: R = {R[k]:.3f} Ohm/m, L = {L[k] * 1e9:.2f} nH/m")
fp = f[f > 0]
eps = tline.djordjevic_sarkar(fp, EPS_R, TAN_D, F_REF)
Ceff = C0 + (C - C0) * (eps - 1) / (EPS_R - 1)
Cf, Gf = Ceff.real, -2 * np.pi * fp * Ceff.imag
for fq in (1e6, 1e9, 1e10, 2e10):
    k = np.argmin(abs(fp - fq))
    log(f"line model at {fp[k] / 1e9:g} GHz: C = {Cf[k] * 1e12:.2f} pF/m, G = {Gf[k] * 1e3:.3f} mS/m, "
        f"tan d_eff = G/(omega C) = {Gf[k] / (2 * np.pi * fp[k] * Cf[k]):.4f}")
# slope of R on log-log between 5 and 20 GHz, ratio R(25)/R(1)
s = np.polyfit(np.log(f[(f >= 5e9) & (f <= 20e9)]), np.log(R[(f >= 5e9) & (f <= 20e9)]), 1)[0]
log(f"R slope (log-log) over 5-20 GHz: {s:.3f}")
rows = [(fp[k] / 1e9, R[1:][k], L[1:][k] * 1e9, Gf[k] * 1e3, Cf[k] * 1e12, G_tab[1:][k] * 1e3) for k in range(len(fp))]
write_table("ch09_rlgc.dat", ["f", "R", "L", "G", "C", "Gc"], rows)
log.save()
