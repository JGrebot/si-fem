"""Chapter 1: cascading S-matrices with the star product versus multiplying transfer (T) matrices.

A lossy line whose characteristic impedance (61.2 Ohm) differs from the 50 Ohm reference is cut into N sections of
5 cm. The N section S-matrices (sifem.tline.line_s) are cascaded in two ways:
  - the star product (sifem.tline.cascade), which inverts only 1 - B11 A22;
  - T-matrices, [b1; a1] = T [a2; b2], multiplied and converted back to S.
Reference: the S-matrix of one line of the total length, computed directly (exact to round-off: check 14.5).
Output figures/data/ch01_cascade.dat: N, length [m], insertion loss [dB], relative errors of S21 and S12 for both
routes. Expected: the T route loses digits in S12 = T11 - T12 T21 / T22 like eps * 10^(IL/10).
Run on the desktop:  sh tools/remote.sh python book/scripts/ch01_cascade.py
"""
import numpy as np

from ch02_common import tline, write_table

f = np.array([20e9])
L1, C1, R1, G1 = 300e-9, 80e-12, 40.0, 0.2     # Zc = 61.2 Ohm; alpha ~ 6.4 Np/m at 20 GHz
SEC = 0.05
Z, Y = tline.zy_from_rlgc(f, R1, L1, G1, C1)
S_sec = tline.line_s(Z, Y, SEC, 50.0)[0]


def s_to_t(S):
    S11, S12, S21, S22 = S[0, 0], S[0, 1], S[1, 0], S[1, 1]
    return np.array([[S12 - S11 * S22 / S21, S11 / S21], [-S22 / S21, 1 / S21]])


def t_to_s(T):
    return np.array([[T[0, 1] / T[1, 1], T[0, 0] - T[0, 1] * T[1, 0] / T[1, 1]],
                     [1 / T[1, 1], -T[1, 0] / T[1, 1]]])


rows = []
S_star = S_sec[None].copy()
T_prod = s_to_t(S_sec)
for n in range(1, 101):
    if n > 1:
        S_star = tline.cascade(S_star, S_sec[None])
        T_prod = T_prod @ s_to_t(S_sec)
    S_ex = tline.line_s(Z, Y, n * SEC, 50.0)[0]
    S_T = t_to_s(T_prod)
    il = -20 * np.log10(abs(S_ex[1, 0]))
    rel = lambda A, i, j: max(abs(A[i, j] - S_ex[i, j]) / abs(S_ex[i, j]), 1e-17)  # noqa: E731  (0 -> 1e-17, log plot)
    rows.append([n, n * SEC, il, rel(S_T, 1, 0), rel(S_T, 0, 1), rel(S_star[0], 1, 0), rel(S_star[0], 0, 1),
                 abs(S_T[0, 0] - S_ex[0, 0]), abs(S_star[0][0, 0] - S_ex[0, 0])])
    if n in (1, 4, 20, 40, 60, 80, 100):
        print(f"N={n:3d} l={n * SEC:5.2f} m IL={il:7.1f} dB  T: S21 {rows[-1][3]:.1e} S12 {rows[-1][4]:.1e}  "
              f"star: S21 {rows[-1][5]:.1e} S12 {rows[-1][6]:.1e}  |S11| {abs(S_ex[0, 0]):.3f}")
write_table("ch01_cascade.dat", ["n", "l", "il", "tS21", "tS12", "sS21", "sS12", "tS11", "sS11"], rows, "%.6e")
