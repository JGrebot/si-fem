"""Chapter 2, coupled microstrips: near-end and far-end crosstalk of a step, against the weak-coupling formulas.

Pair of Chapter 3's worked example (w = s = h = 0.5 mm on FR-4, eps_r 4.4, lossless here): capacitance matrices from
the finite-element solve of check 2, C = [[84.80, -8.66], [-8.66, 84.80]] pF/m, C0 = [[27.43, -4.98], ...] pF/m,
L = mu0 eps0 C0^-1. Length 5 cm. All four ports referenced to R = sqrt(Z_e Z_o) (nearly matched for both modes).
4-port S from sifem.tline.line_s (ports: 1, 2 = lines 1, 2 at the near end; 3, 4 = lines 1, 2 at the far end).
A step with a Gaussian edge (10-90 % rise time 100 ps, 50 % point at t = 0) is launched on line 1: the incident
voltage is the step itself (V_s/2 into a matched port), so the voltage at port m is S_m1 times the step.
Outputs: figures/data/ch02_xtalk.dat  t [ns], through (port 3), near end (port 2) and far end (port 4) voltages,
and the weak-coupling predictions of the near-end plateau K_b and of the far-end pulse K_f (l/v) dV/dt.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch02_coupled.py
"""
import numpy as np
from scipy.constants import c as C0, epsilon_0, mu_0

from ch02_common import tline, write_table
from sifem import channel

C = np.array([[84.80, -8.66], [-8.66, 84.80]]) * 1e-12
Cair = np.array([[27.43, -4.98], [-4.98, 27.43]]) * 1e-12
L = mu_0 * epsilon_0 * np.linalg.inv(Cair)
Ce, Co = C[0, 0] + C[0, 1], C[0, 0] - C[0, 1]
Le, Lo = L[0, 0] + L[0, 1], L[0, 0] - L[0, 1]
Ze, Zo = np.sqrt(Le / Ce), np.sqrt(Lo / Co)
ve, vo = 1 / np.sqrt(Le * Ce), 1 / np.sqrt(Lo * Co)
R = np.sqrt(Ze * Zo)
kL, kC = L[0, 1] / L[0, 0], -C[0, 1] / C[0, 0]
print(f"L = {L[0, 0] * 1e9:.1f}, {L[0, 1] * 1e9:.1f} nH/m; Ze {Ze:.2f}, Zo {Zo:.2f}, R = sqrt(Ze Zo) = {R:.2f} Ohm; "
      f"eps_eff e {(C0 / ve) ** 2:.3f}, o {(C0 / vo) ** 2:.3f}; kL {kL:.4f}, kC {kC:.4f}")

length, tr = 0.05, 100e-12
v = 2 / (1 / ve + 1 / vo)                                    # mean speed
Td = length / v
Kb = (kL + kC) / 4
Kf = -(kL - kC) / 2
Kb_exact = (Ze - Zo) / (2 * (Ze + Zo))
print(f"length {length * 100:g} cm, Td = {Td * 1e12:.1f} ps (even {length / ve * 1e12:.1f}, odd "
      f"{length / vo * 1e12:.1f}); Kb = (kL + kC)/4 = {Kb:.4f} (even/odd: (Ze - Zo)/(2(Ze + Zo)) = {Kb_exact:.4f}); "
      f"Kf = -(kL - kC)/2 = {Kf:.4f}")

f_max, df = 100e9, 20e6
f, dt, N = channel.grid(f_max, df)
fe = np.maximum(f, 1e3)
Z, Y = tline.zy_from_rlgc(fe, 0.0, L, 0.0, C)
S = tline.line_s(Z, Y, length, R)
sigma = channel.gaussian_sigma(tr)
edge = np.exp(-2 * (np.pi * sigma * f) ** 2)
n_pre = int(round(0.5e-9 / dt))
t = (np.arange(N) - n_pre) * dt
wave = {}
for name, m in (("thru", 2), ("near", 1), ("far", 3)):
    wave[name] = channel.step_response(S[:, m, 0] * edge, df, n_pre)
# weak-coupling predictions for a matched pair (incident step u(t) with Gaussian edge, 50 % at 0)
from scipy.special import erf  # noqa: E402
u = lambda x: 0.5 * (1 + erf(x / (np.sqrt(2) * sigma)))  # noqa: E731
du = lambda x: np.exp(-x ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)  # noqa: E731
near_pred = Kb * (u(t) - u(t - 2 * Td))
far_pred = Kf * Td * du(t - Td)
sel = (t >= -0.2e-9) & (t <= 1.0e-9)
write_table("ch02_xtalk.dat", ["t", "thru", "near", "far", "nearp", "farp"],
            np.column_stack([t[sel] * 1e9, wave["thru"][sel], wave["near"][sel], wave["far"][sel],
                             near_pred[sel], far_pred[sel]]), "%.6e")
i_pl = np.argmin(abs(t - Td))
print(f"near end at t = Td: {wave['near'][i_pl]:.4f} (prediction {Kb:.4f}); far-end extreme "
      f"{wave['far'].min():.4f} at {t[np.argmin(wave['far'])] * 1e12:.1f} ps (prediction {far_pred.min():.4f} at "
      f"{Td * 1e12:.1f} ps); through final value {wave['thru'][np.argmin(abs(t - 0.9e-9))]:.4f}")
print(f"dt = {dt * 1e12:.2f} ps")
