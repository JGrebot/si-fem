"""Chapter 2, lossy line: alpha and phase velocity against frequency, the Heaviside condition, and the error of the
low-loss formula alpha ~ R/(2 Z0) + G Z0/2.

Outputs in figures/data:
  ch02_alpha.dat    f [Hz], alpha [Np/m] exact and low-loss, v_phase / v0, for (i) R = R_dc of the 50 Ohm FR-4
                    microstrip (strip and ground, DC value of the eddy-current table ch02_rlgc.dat, 0.556 Ohm/m),
                    G = 0 and (ii) the same R with the Heaviside G = R C / L; L, C of that microstrip (static solve),
                    all constant in frequency (sifem.tline.gamma_zc).
  ch02_lowloss.dat  loss scale s, relative error of the low-loss alpha, the prediction (a - b)^2 / 8 with
                    a = s 0.01, b = s 0.003 (the line and losses of check 14.8: L = 300 nH/m, C = 80 pF/m, 1 GHz).
Run on the desktop:  sh tools/remote.sh python book/scripts/ch02_lossy.py
"""
import numpy as np

from ch02_common import fr4_static, rl_of_f, tline, write_table

# ---- alpha and dispersion with constant RLGC
st = fr4_static()
L, C = st.L[0, 0], st.C[0, 0]
Z0 = np.sqrt(L / C)
R = float(rl_of_f(np.array([0.0]))[0][0])
GH = R * C / L
print(f"L = {L * 1e9:.1f} nH/m, C = {C * 1e12:.1f} pF/m, R_dc = {R:.3f} Ohm/m, Heaviside G = {GH * 1e3:.4f} mS/m; "
      f"omega L = R at f = {R / (2 * np.pi * L) / 1e6:.3f} MHz")
f = np.logspace(2, 10, 321)
w = 2 * np.pi * f
v0 = 1 / np.sqrt(L * C)
cols = [f]
for G in (0.0, GH):
    Z, Y = tline.zy_from_rlgc(f, R, L, G, C)
    g, _ = tline.gamma_zc(Z, Y)
    g = g[:, 0]
    cols += [g.real, np.full_like(f, tline.low_loss_alpha(R, L, G, C)), (w / g.imag) / v0]
    print(f"G = {G:.3e}: alpha at 100 Hz {g.real[0]:.4e}, at 10 GHz {g.real[-1]:.4e} Np/m "
          f"(low-loss {tline.low_loss_alpha(R, L, G, C):.4e}); v/v0 at 100 Hz {cols[-1][0]:.4f}, "
          f"1 MHz {np.interp(1e6, f, cols[-1]):.4f}, 10 MHz {np.interp(1e7, f, cols[-1]):.4f}")
    if G == 0.0:
        k = np.argmin(abs(f - 1e3))
        print(f"   RC-line estimate sqrt(omega R C / 2) at 1 kHz: {np.sqrt(w[k] * R * C / 2):.4e}, "
              f"exact {g.real[k]:.4e}")
write_table("ch02_alpha.dat", ["f", "a0", "a0ll", "v0", "ah", "ahll", "vh"], np.column_stack(cols), "%.6e")

# ---- low-loss error (as check 14.8, on a continuous range of loss scales)
L1, C1, f8 = 300e-9, 80e-12, 1e9
w8 = 2 * np.pi * f8
a0, b0 = 0.01, 0.003
rows = []
for s in np.logspace(-2, np.log10(30), 50):
    Rs, Gs = s * a0 * w8 * L1, s * b0 * w8 * C1
    Z, Y = tline.zy_from_rlgc([f8], Rs, L1, Gs, C1)
    g, _ = tline.gamma_zc(Z, Y)
    alpha = g[0, 0].real
    rel = abs(tline.low_loss_alpha(Rs, L1, Gs, C1) - alpha) / alpha
    rows.append([s, rel, (s * (a0 - b0)) ** 2 / 8])
for s_print in (1.0, 0.1, 0.01, 30):
    r = min(rows, key=lambda x: abs(np.log(x[0] / s_print)))
    print(f"s = {r[0]:.3g}: rel. error {r[1]:.4e}, (a-b)^2/8 = {r[2]:.4e}, ratio {r[1] / r[2]:.5f}")
write_table("ch02_lowloss.dat", ["s", "rel", "pred"], rows, "%.6e")
