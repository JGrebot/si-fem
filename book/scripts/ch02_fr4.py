"""Chapter 2, the FR-4 microstrip with frequency-dependent losses: Djordjevic-Sarkar against constant tan delta.

Line of ch02_common (50 Ohm demo strip, w = 0.38 mm, h = 0.2 mm; PLACEHOLDER conductor loss). Outputs in figures/data:
  ch02_ds.dat       f [Hz], eps' and tan d of the Djordjevic-Sarkar fit (eps_r 4.4, tan d 0.02 at 1 GHz,
                    f1 = 1 kHz, f2 = 1 THz) and of the constant model
  ch02_atten.dat    f [GHz], attenuation [dB/cm] with conductor loss only, dielectric loss only (DS), both (DS),
                    and the low-loss estimates R/(2 Z0), G Z0/2
  ch02_s21.dat      f [GHz], |S21| [dB] and the excess phase delay [ps] of a 10 cm line, DS and constant tan d
  ch02_impulse.dat  t [ns], |h(t)| / max|h| of the 10 cm line for both models (32 Gb/s grid, 64 samples/UI)
Run on the desktop:  sh tools/remote.sh python book/scripts/ch02_fr4.py
"""
import numpy as np
from scipy.constants import c as C0

from ch02_common import EPS, TAND, db, fr4_s, fr4_static, fr4_zy, tline, write_table
from sifem import channel

# ---- the dielectric models
f = np.logspace(6, 11, 201)
eds = tline.djordjevic_sarkar(f, EPS, TAND, 1e9)
ecs = tline.constant_tand(f, EPS, TAND)
write_table("ch02_ds.dat", ["f", "eds", "tds", "ec", "tc"],
            np.column_stack([f, eds.real, -eds.imag / eds.real, ecs.real, -ecs.imag / ecs.real]), "%.6e")
for fq in (1e6, 1e8, 1e9, 1e10, 5e10, 1e11):
    e = tline.djordjevic_sarkar(np.array([fq]), EPS, TAND, 1e9)[0]
    print(f"DS at {fq / 1e9:g} GHz: eps' = {e.real:.4f}, tan d = {-e.imag / e.real:.5f}")
w1, w2, wr = 2 * np.pi * 1e3, 2 * np.pi * 1e12, 2 * np.pi * 1e9
Lr = np.log10((w2 + 1j * wr) / (w1 + 1j * wr))
k = -EPS * TAND / Lr.imag
print(f"DS parameters: Delta eps/(m2-m1) = {k:.5f}, Delta eps = {k * 9:.4f}, eps_inf = {EPS - k * Lr.real:.4f}")

st = fr4_static()
Z0 = st.Z0

# ---- attenuation split
fa = np.linspace(0.1e9, 50e9, 250)
rows = []
Zc, Yc = fr4_zy(st, fa, conductor=True)
Zl, Yl = fr4_zy(st, fa, conductor=False)
# conductor only: DS dielectric replaced by its lossless real part is not available; use Y = j w C (lossless) instead
Yll = 1j * 2 * np.pi * fa[:, None, None] * st.C[0, 0]
g_c, _ = tline.gamma_zc(Zc, Yll)
g_d, _ = tline.gamma_zc(Zl, Yl)
g_b, _ = tline.gamma_zc(Zc, Yc)
npdb = 20 / np.log(10) / 100                                 # Np/m -> dB/cm
Rf = Zc[:, 0, 0].real
Gf = Yc[:, 0, 0].real
write_table("ch02_atten.dat", ["f", "ac", "ad", "ab", "acll", "adll"],
            np.column_stack([fa / 1e9, g_c[:, 0].real * npdb, g_d[:, 0].real * npdb, g_b[:, 0].real * npdb,
                             Rf / (2 * Z0) * npdb, Gf * Z0 / 2 * npdb]), "%.6e")
for fq in (1e9, 8e9, 16e9, 50e9):
    i = np.argmin(abs(fa - fq))
    print(f"{fa[i] / 1e9:.1f} GHz: R = {Rf[i]:.2f} Ohm/m, G = {Gf[i] * 1e3:.3f} mS/m; alpha_c {g_c[i, 0].real * npdb:.4f}, "
          f"alpha_d {g_d[i, 0].real * npdb:.4f}, both {g_b[i, 0].real * npdb:.4f} dB/cm")

# ---- S21 of 10 cm, both dielectric models
fs = np.linspace(0.05e9, 50e9, 500)
Sd = fr4_s(st, fs, 0.10)
Sc = fr4_s(st, fs, 0.10, "constant")
t0 = 0.10 * np.sqrt(st.eps_eff) / C0                         # static delay
ph = lambda S: -np.unwrap(np.angle(S[:, 1, 0])) / (2 * np.pi * fs) - t0  # noqa: E731  phase delay minus t0
write_table("ch02_s21.dat", ["f", "ds", "ct", "pds", "pct"],
            np.column_stack([fs / 1e9, db(Sd[:, 1, 0]), db(Sc[:, 1, 0]), ph(Sd) * 1e12, ph(Sc) * 1e12]), "%.6g")
for fq in (1e9, 16e9, 50e9):
    i = np.argmin(abs(fs - fq))
    print(f"10 cm at {fs[i] / 1e9:.1f} GHz: |S21| DS {db(Sd[i, 1, 0]):.3f} dB, constant {db(Sc[i, 1, 0]):.3f} dB; "
          f"phase delay - t0: DS {ph(Sd)[i] * 1e12:.2f} ps, constant {ph(Sc)[i] * 1e12:.2f} ps (t0 = {t0 * 1e12:.1f} ps)")

# ---- impulse responses
fi, dt, N = channel.bit_grid(32e9, 64, 20e-9)
n_pre = N // 4
rows, frac = {}, {}
for name, diel in (("ds", "djordjevic-sarkar"), ("ct", "constant")):
    H = fr4_s(st, fi, 0.10, diel)[:, 1, 0]
    h = channel.impulse_response(H, n_pre)
    t = (np.arange(N) - n_pre) * dt
    rows[name] = np.abs(h) / np.abs(h).max()
    frac[name] = np.sum(h[t < 0] ** 2) / np.sum(h ** 2)
    print(f"{diel}: peak at t = {t[np.argmax(h)] * 1e12:.1f} ps; energy fraction at t < 0: {frac[name]:.2e}; "
          f"|h| / max at t = 0: {rows[name][np.argmin(abs(t))]:.2e}, at t = t0/2: {rows[name][np.argmin(abs(t - t0 / 2))]:.2e}")
sel = (t >= -0.3e-9) & (t <= 1.2e-9)
sel &= np.arange(N) % 2 == 0
write_table("ch02_impulse.dat", ["t", "ds", "ct"],
            np.column_stack([t[sel] * 1e9, np.maximum(rows["ds"][sel], 1e-12), np.maximum(rows["ct"][sel], 1e-12)]),
            "%.6e")
