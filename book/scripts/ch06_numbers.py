"""Chapter 6, numbers quoted in the text (by-hand formulas, no FEM): figures/data/ch06_numbers.txt.

WR42 TE10/TE20/TE01 at 20 GHz, the three TE10 impedances, the coax TEM, the lossy TE10 and lossy coax
references of check 5, and the slab-loaded LSM10 root (same dispersion function as check 5).
Run:  sh tools/remote.sh python book/scripts/ch06_numbers.py
"""
import numpy as np
from scipy.optimize import brentq

from ch06_common import A_WG as a, B_WG as b, F_WG as f, R1, R2, ER_COAX, ETA0, C0, DATA, kc_rect

out = []
p = lambda s: (print(s), out.append(s))
k0 = 2 * np.pi * f / C0
p(f"WR42 a = {a*1e3:.3f} mm, b = {b*1e3:.3f} mm, f = {f/1e9:g} GHz")
p(f"  k0 = {k0:.4f} rad/m, lambda0 = {2*np.pi/k0*1e3:.4f} mm")
for m, n in [(1, 0), (2, 0), (0, 1), (1, 1), (3, 0)]:
    kc = kc_rect(m, n)
    p(f"  TE{m}{n}: kc = {kc:.4f} rad/m, fc = {kc*C0/(2*np.pi)/1e9:.4f} GHz")
kc = kc_rect(1, 0)
beta = np.sqrt(k0**2 - kc**2)
Zte = ETA0 * k0 / beta
p(f"  TE10: beta = {beta:.4f} rad/m, lambda_g = {2*np.pi/beta*1e3:.4f} mm, Z_TE = {Zte:.4f} Ohm, "
  f"v_p/c = {k0/beta:.4f}, v_g/c = {beta/k0:.4f}, beta/k0 = {beta/k0:.4f}")
E0 = np.sqrt(4 * Zte * 1.0 / (a * b))
V, I = E0 * b, 2 * a * E0 / (np.pi * Zte)
p(f"  TE10 at P = 1 W: E0 = {E0:.3f} V/m, V = E0 b = {V:.4f} V, I = {I:.6f} A, "
  f"H_x max = {E0/Zte:.4f} A/m")
Zpv, Zpi, Zvi = 2 * b / a * Zte, np.pi**2 / 8 * b / a * Zte, np.pi / 2 * b / a * Zte
p(f"  Z_pv = {Zpv:.4f}, Z_pi = {Zpi:.4f}, Z_vi = {Zvi:.4f} Ohm; Z_pv/Z_pi = 16/pi^2 = {16/np.pi**2:.4f}; "
  f"V/I = {V/I:.4f}")
p(f"  voltage on the line x = a/4: {E0*b*np.sin(np.pi/4):.4f} V (ratio {np.sin(np.pi/4):.4f})")
for m, n in [(2, 0), (0, 1)]:
    al = np.sqrt(kc_rect(m, n)**2 - k0**2)
    p(f"  TE{m}{n} evanescent at 20 GHz: alpha = {al:.3f} Np/m, 1/alpha = {1e3/al:.4f} mm, "
      f"factor 100 after {np.log(100)/al*1e3:.3f} mm, {8.686*al:.1f} dB/m")
# half models
p(f"  half-height (PEC): Z_pv half = {Zpv/2:.4f}, Z_pi half = {Zpi/2:.4f}; half-width (PMC): {2*Zpv:.4f}, {2*Zpi:.4f}")
p(f"  PMC-top half-height guide (height b/2, PEC bottom, PMC top) lowest cut-off c/(2b) = {C0/(2*b)/1e9:.3f} GHz")
# coax
fc = 10e9
kcx = 2 * np.pi * fc / C0
Z0 = ETA0 / (2 * np.pi * np.sqrt(ER_COAX)) * np.log(R2 / R1)
p(f"coax a = {R1*1e3} mm, b = {R2*1e3} mm, eps_r = {ER_COAX}: Z0 = {Z0:.6f} Ohm "
  f"(60/sqrt(eps) ln(b/a) = {60/np.sqrt(ER_COAX)*np.log(R2/R1):.6f}, rel diff {60/(ETA0/(2*np.pi))-1:.3e})")
p(f"  eta0/(2 pi) = {ETA0/(2*np.pi):.4f} Ohm; at 10 GHz beta = k0 sqrt(eps_r) = {kcx*np.sqrt(ER_COAX):.4f} rad/m")
Vc = np.sqrt(2 * Z0)
p(f"  at P = 1 W: V = sqrt(2 Z0) = {Vc:.4f} V, I = {Vc/Z0:.5f} A, E(a) = {Vc/(R1*np.log(R2/R1)):.1f} V/m")
p(f"  TE11 cut-off approx c/(pi (a+b) sqrt(eps)) = {C0/(np.pi*(R1+R2)*np.sqrt(ER_COAX))/1e9:.2f} GHz")
# lossy references
ec = 2.2 * (1 - 0.01j)
bl = np.sqrt(k0**2 * ec - kc**2 + 0j)
bl = bl if bl.imag <= 0 else -bl
p(f"lossy TE10, eps = 2.2(1 - 0.01 j), 20 GHz: beta = {bl:.6f} rad/m, alpha = {-bl.imag:.5f} Np/m = "
  f"{-8.686*bl.imag:.3f} dB/m; lossless beta with eps 2.2 = {np.sqrt(k0**2*2.2-kc**2):.4f}")
ecx = 2.1 * (1 - 0.02j)
Zl = ETA0 * np.log(R2 / R1) / (2 * np.pi * np.sqrt(ecx))
p(f"lossy coax eps = 2.1(1 - 0.02 j): Z0 = {Zl:.6f} Ohm, arg = {np.angle(Zl):.7f} rad "
  f"(0.5 atan 0.02 = {0.5*np.arctan(0.02):.7f}), beta = {kcx*np.sqrt(ecx):.5f}")
# slab-loaded guide
e1, e2, d = 4.0, 1.0, b / 3
kx = np.pi / a


def ksin(q, x):
    return np.sqrt(q) * np.sin(np.sqrt(q) * x) if q >= 0 else -np.sqrt(-q) * np.sinh(np.sqrt(-q) * x)


def kcos(q, x):
    return np.cos(np.sqrt(q) * x) if q >= 0 else np.cosh(np.sqrt(-q) * x)


def F(be):
    q1, q2 = k0**2 * e1 - kx**2 - be**2, k0**2 * e2 - kx**2 - be**2
    return ksin(q1, d) / e1 * kcos(q2, b - d) + ksin(q2, b - d) / e2 * kcos(q1, d)


bmax = np.sqrt(k0**2 * e1 - kx**2)
grid = np.linspace(1e-6 * bmax, bmax * (1 - 1e-12), 20001)
vals = np.array([F(x) for x in grid])
idx = np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))
roots = [brentq(F, grid[i], grid[i + 1], xtol=1e-12 * bmax) for i in idx]
bs = max(roots)
q1, q2 = k0**2 * e1 - kx**2 - bs**2, k0**2 - kx**2 - bs**2
p(f"slab WR42 (eps 4, d = b/3 = {d*1e3:.4f} mm), 20 GHz: LSM roots {roots}; LSM10 beta = {bs:.6f} rad/m, "
  f"beta/k0 = {bs/k0:.5f}; k1^2 = {q1:.2f}, k2^2 = {q2:.2f} (air layer {'evanescent' if q2<0 else 'oscillating'}); "
  f"k1 = {np.sqrt(abs(q1)):.3f}, kappa2 = {np.sqrt(abs(q2)):.3f}; k1 d = {np.sqrt(abs(q1))*d:.4f}")
p(f"  bounds: empty guide beta = {beta:.3f}, guide filled with eps 4: {np.sqrt(4*k0**2-kc**2):.3f}")
(DATA / "ch06_numbers.txt").write_text("\n".join(out) + "\n")
