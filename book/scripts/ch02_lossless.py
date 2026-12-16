"""Chapter 2, lossless line: standing waves and the quarter-wave transformer.

Outputs in figures/data:
  ch02_standing.dat  d/lambda (distance from the load), |V(d)|/|V+| for loads 50 (matched), 100, 25 Ohm, open, short
                     on a 50 Ohm line:  |V| = |V+| |1 + Gamma_L exp(-2 j beta d)|
  ch02_quarter.dat   f [GHz], |S11| of a 70.71 Ohm quarter-wave section between 50 and 100 Ohm (sifem.tline.line_s,
                     port references 50 / 100 Ohm) and of the direct 50 -> 100 Ohm junction; homogeneous dielectric
                     eps_r = 4.4, quarter wave at 10 GHz. The closed form Zin = Zq (R2 + j Zq t)/(Zq + j R2 t) is
                     printed against tline (the comparison of check 14.2).
Run on the desktop:  sh tools/remote.sh python book/scripts/ch02_lossless.py
"""
import numpy as np
from scipy.constants import c as C0

from ch02_common import tline, write_table

# ---- standing waves
Z0 = 50.0
d = np.linspace(0, 1, 401)                         # in wavelengths
loads = {"matched": 50.0, "r100": 100.0, "r25": 25.0, "open": np.inf, "short": 0.0}
cols = [d]
for name, ZL in loads.items():
    G = 1.0 if np.isinf(ZL) else (ZL - Z0) / (ZL + Z0)
    v = np.abs(1 + G * np.exp(-2j * 2 * np.pi * d))
    cols.append(v)
    print(f"{name}: Gamma = {G:+.4f}, VSWR = {(1 + abs(G)) / (1 - abs(G)) if abs(G) < 1 else np.inf:.3f}, "
          f"|V| max {v.max():.3f} min {v.min():.3f}")
write_table("ch02_standing.dat", ["d"] + list(loads), np.column_stack(cols), "%.6g")

# ---- quarter-wave transformer
EPS, F0, R1, R2 = 4.4, 10e9, 50.0, 100.0
Zq = np.sqrt(R1 * R2)
v = C0 / np.sqrt(EPS)
lq = v / (4 * F0)
Lq, Cq = Zq / v, 1 / (Zq * v)
f = np.linspace(0.05e9, 30e9, 600)
Z, Y = tline.zy_from_rlgc(f, 0.0, Lq, 0.0, Cq)
S = tline.line_s(Z, Y, lq, np.array([R1, R2]))
t = np.tan(2 * np.pi * f / v * lq)
Zin = Zq * (R2 + 1j * Zq * t) / (Zq + 1j * R2 * t)
S11_ref = (Zin - R1) / (Zin + R1)
print(f"quarter-wave: Zq = {Zq:.2f} Ohm, length {lq * 1e3:.4f} mm, L = {Lq * 1e9:.2f} nH/m, C = {Cq * 1e12:.2f} pF/m; "
      f"max |S11 - closed form| = {np.abs(S[:, 0, 0] - S11_ref).max():.1e}")
direct = abs((R2 - R1) / (R2 + R1))
s11 = np.abs(S[:, 0, 0])
band = f[s11 < 0.1]
low = band[band < F0 * 1.5]
print(f"direct junction |Gamma| = {direct:.4f}; |S11| at f0 = {abs(S[np.argmin(abs(f - F0)), 0, 0]):.1e}")
print(f"|S11| < 0.1 (-20 dB) from {low.min() / 1e9:.2f} to {low.max() / 1e9:.2f} GHz "
      f"(relative bandwidth {(low.max() - low.min()) / F0 * 100:.1f} %)")
print(f"|S21|^2 at f0 = {abs(S[np.argmin(abs(f - F0)), 1, 0]) ** 2:.6f}")
write_table("ch02_quarter.dat", ["f", "s11", "direct"], np.column_stack([f / 1e9, s11, np.full_like(f, direct)]),
            "%.6g")
