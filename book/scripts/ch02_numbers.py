"""Chapter 2 (and two of Chapter 1): numbers quoted in the text for the 50 Ohm FR-4 microstrip that are not printed by
ch02_fr4.py / ch02_lossy.py: the low-loss example at 16 GHz, the conductor/dielectric crossover, the phase velocity of
the constant-RLGC line at low frequency, the shorted-stub and Lorentzian exercises, and the frequency at which a
20 cm line has alpha l = 40 (Chapter 1, T-matrix exercise). Run ch02_rlgc.py first.
Output: figures/data/ch02_numbers.txt.  Run on the desktop:  sh tools/remote.sh python book/scripts/ch02_numbers.py
"""
import numpy as np
from scipy.constants import c as C0

from ch02_common import DATA, TAND, fr4_static, fr4_zy, rl_of_f, tline

out = []


def say(s):
    print(s)
    out.append(s)


st = fr4_static()
L, C, Z0, ee = st.L[0, 0], st.C[0, 0], st.Z0, st.eps_eff
v = 1 / np.sqrt(L * C)
say(f"L = {L * 1e9:.2f} nH/m, C = {C * 1e12:.2f} pF/m, Z0 = sqrt(L/C) = {np.sqrt(L / C):.3f} Ohm, v = {v:.4e} m/s "
    f"= c0/{C0 / v:.4f}, (c0/v)^2 = {(C0 / v) ** 2:.4f}")

# low-loss example at 16 GHz (full loss model: eddy R, DS dielectric)
f16 = np.array([16e9])
Z, Y = fr4_zy(st, f16)
R16, G16 = Z[0, 0, 0].real, Y[0, 0, 0].real
w = 2 * np.pi * 16e9
a, b = R16 / (w * L), G16 / (w * C)
ac, ad = R16 / (2 * Z0), G16 * Z0 / 2
npdb = 20 / np.log(10) / 100
g, _ = tline.gamma_zc(Z, Y)
say(f"16 GHz: R = {R16:.3f} Ohm/m, G = {G16:.5f} S/m, alpha_c = {ac:.4f} Np/m = {ac * npdb:.4f} dB/cm, alpha_d = "
    f"{ad:.4f} Np/m = {ad * npdb:.4f} dB/cm; a = {a:.5f}, b = {b:.5f}, (a-b)^2/8 = {(a - b) ** 2 / 8:.2e}; exact alpha "
    f"{g[0, 0].real:.4f} Np/m; 10 cm loses {10 * (ac + ad) * npdb:.3f} dB (low-loss)")

# crossover alpha_c = alpha_d (low-loss estimates, full model)
f = np.geomspace(1e6, 50e9, 4000)
Z, Y = fr4_zy(st, f)
rc = Z[:, 0, 0].real / (2 * Z0)
rd = Y[:, 0, 0].real * Z0 / 2
k = np.argmax(rd > rc)
say(f"alpha_c = alpha_d at f = {f[k] / 1e6:.1f} MHz ({rc[k] * npdb:.5f} dB/cm)")
for fq in (1e9, 16e9):
    i = np.argmin(abs(f - fq))
    say(f"  at {f[i] / 1e9:.2f} GHz: conductor share of alpha {rc[i] / (rc[i] + rd[i]) * 100:.1f} %")

# constant-RLGC line (R = R_dc): phase velocity at low frequency
Rdc = float(rl_of_f(np.array([0.0]))[0][0])
for fq in (1e2, 1e4, 1e5, 3e5, 1e6):
    Zc, Yc = tline.zy_from_rlgc([fq], Rdc, L, 0.0, C)
    gg, _ = tline.gamma_zc(Zc, Yc)
    say(f"R_dc line, {fq:g} Hz: v_p sqrt(LC) = {2 * np.pi * fq / gg[0, 0].imag / v:.4f}")
say(f"R_dc line: alpha high-frequency R/(2 Z0) = {Rdc / (2 * Z0):.4e} Np/m, Heaviside G = {Rdc * C / L * 1e3:.4f} mS/m")

# shorted stub, 2 mm at 5 GHz
beta = 2 * np.pi * 5e9 / v
say(f"stub: beta l = {beta * 2e-3:.4f}, X = Z0 tan(beta l) = {Z0 * np.tan(beta * 2e-3):.2f} Ohm, omega L l = "
    f"{2 * np.pi * 5e9 * L * 2e-3:.2f} Ohm, quarter wave at {v / (4 * 2e-3) / 1e9:.2f} GHz")

# Lorentzian exercise
tau = 0.10 * np.sqrt(ee) / C0
kap = 0.5 * tau * TAND
say(f"Lorentzian: tau = {tau * 1e12:.1f} ps, kappa = {kap * 1e12:.3f} ps, kappa^2/(kappa^2 + tau^2) = "
    f"{kap ** 2 / (kap ** 2 + tau ** 2):.3e}")

# Chapter 1: frequency where alpha * 0.2 m = 40 Np
f = np.geomspace(1e10, 2e12, 3000)
Z, Y = fr4_zy(st, f)
g, _ = tline.gamma_zc(Z, Y)
k = np.argmax(g[:, 0].real * 0.2 > 40)
say(f"20 cm line: alpha l = 40 at f = {f[k] / 1e9:.0f} GHz; alpha l at 500 GHz = "
    f"{np.interp(5e11, f, g[:, 0].real) * 0.2:.1f}")

(DATA / "ch02_numbers.txt").write_text("\n".join(out) + "\n")
