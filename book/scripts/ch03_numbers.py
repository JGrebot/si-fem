"""Chapter 3, every hand-computed number of the chapter, and three small data files (formulas only, no FEM).

Prints the numbers quoted in book/ch03_static_lines.tex (rounded there) and writes
  figures/data/ch03_numbers.txt      the same printout (for traceability);
  figures/data/ch03_kappa.dat        kappa = k0 sqrt(eps_r) d and kappa^2 against frequency, FR-4 microstrip;
  figures/data/ch03_dispersion.dat   eps_eff(f) of the FR-4 microstrip (w/h = 1 and 1.91, h = 0.5 mm) from the
                                     Kirschning-Jansen (1982) dispersion formula (as given in the Qucs technical
                                     notes, eqs 11.26-11.32; stated accuracy 0.6 % for h/lambda0 <= 0.13), with the
                                     static value from Hammerstad-Jensen;
  figures/data/ch03_filling.dat      filling fraction q = d ln eps_eff / d ln eps_r from Hammerstad-Jensen
                                     (central difference in eps_r) and the linear estimate
                                     eps_r (eps_eff - 1) / (eps_eff (eps_r - 1)), against w/h.
The coupled-pair matrices are those printed by checks/check_02_microstrip.py (refine 1/4, 66340 nodes).
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_numbers.py
"""
import io

import numpy as np
from scipy.constants import c as c0, epsilon_0 as e0, mu_0 as mu0
from scipy.optimize import brentq

from ch03_common import DATA, EPS_R, H_SUB, TAN_D, hammerstad_jensen, write_table

out = io.StringIO()


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.write(s + "\n")


eta0 = mu0 * c0
p(f"c0 = {c0:.6e} m/s, eta0 = {eta0:.4f} Ohm, eta0/(2 pi) = {eta0 / (2 * np.pi):.4f} Ohm")

# ---------------------------------------------------------------- 1. how small is the cross-section
p("\n[1] Wavelengths and kappa, FR-4 microstrip h = 0.5 mm, eps_r = 4.4")
for f in (1e9, 5e9, 10e9, 20e9):
    lam0 = c0 / f
    lam_sub = lam0 / np.sqrt(EPS_R)
    k = 2 * np.pi * f / c0 * np.sqrt(EPS_R)
    p(f"f = {f / 1e9:4.0f} GHz: lambda0 = {lam0 * 1e3:7.2f} mm, lambda in eps_r = {lam_sub * 1e3:6.2f} mm, "
      f"k = {k:8.2f} rad/m, kappa = k h = {k * H_SUB:.4f}, kappa^2 = {(k * H_SUB) ** 2:.2e}, "
      f"kappa(d = 2h) = {2 * k * H_SUB:.3f}")
# 20 cm trace at 16 GHz, eps_eff ~ 3.2
f = 16e9
lam_line = c0 / f / np.sqrt(3.2)
p(f"20 cm trace at 16 GHz (eps_eff 3.2): guided wavelength {lam_line * 1e3:.2f} mm, {0.2 / lam_line:.1f} wavelengths")
p(f"time for light (eps_r 4.4) to cross h: {H_SUB * np.sqrt(EPS_R) / c0 * 1e12:.2f} ps; period at 10 GHz 100 ps")

fs = np.linspace(0.1e9, 40e9, 200)
kap = 2 * np.pi * fs / c0 * np.sqrt(EPS_R) * H_SUB
write_table("ch03_kappa.dat", ["f", "kappa", "kappa2"], np.column_stack([fs / 1e9, kap, kap ** 2]))

# ---------------------------------------------------------------- 2. parallel plates
p("\n[2] Parallel plates, w = 5 mm, d = 0.5 mm, eps_r = 4.4 (fringing ignored)")
w, d = 5e-3, 0.5e-3
C = e0 * EPS_R * w / d
L = mu0 * d / w
p(f"C = {C * 1e12:.2f} pF/m, L = {L * 1e9:.2f} nH/m, Z0 = {np.sqrt(L / C):.3f} Ohm "
  f"(= eta0/sqrt(eps_r) d/w = {eta0 / np.sqrt(EPS_R) * d / w:.3f}), v = {1 / np.sqrt(L * C):.4e} m/s "
  f"= c0/{c0 * np.sqrt(L * C):.4f}, LC = {L * C:.4e}, mu0 eps = {mu0 * e0 * EPS_R:.4e}")
V = 1.0
p(f"1 V: E = {V / d:.0f} V/m, surface charge {e0 * EPS_R * V / d * 1e9:.3f} nC/m^2, Q = {C * V * 1e12:.2f} pC/m, "
  f"energy W = {0.5 * C * V ** 2 * 1e12:.2f} pJ/m")
p(f"1 A: H = {1 / w:.0f} A/m, flux Psi = {L * 1e9:.2f} nWb/m")

# ---------------------------------------------------------------- 3. coax
p("\n[3] Coax a = 0.5 mm, b = 1.75 mm, PTFE eps_r = 2.1, tan d = 2e-4, 1 GHz")
a, b, er_c, td_c = 0.5e-3, 1.75e-3, 2.1, 2e-4
lnba = np.log(b / a)
C = 2 * np.pi * e0 * er_c / lnba
L = mu0 / (2 * np.pi) * lnba
G = 2 * np.pi * 1e9 * td_c * C
p(f"ln(b/a) = {lnba:.5f}, C = {C * 1e12:.3f} pF/m, C0 = {C / er_c * 1e12:.3f} pF/m, L = {L * 1e9:.2f} nH/m, "
  f"G = {G * 1e3:.4f} mS/m, Z0 = {np.sqrt(L / C):.3f} Ohm, v = {c0 / np.sqrt(er_c):.4e} m/s, "
  f"delay = {np.sqrt(er_c) / c0 * 1e9:.3f} ns/m")
p(f"field at r = a for 1 V: {1 / (a * lnba):.0f} V/m; at r = b: {1 / (b * lnba):.0f} V/m; "
  f"ratio b/a = {b / a}")
p(f"phi(r) for 1 V at r = 1 mm: {np.log(b / 1e-3) / lnba:.4f} V")
for er_, z in ((2.1, 50.0), (1.0, 50.0), (2.1, 75.0)):
    p(f"b/a for Z0 = {z} Ohm, eps_r = {er_}: {np.exp(z * np.sqrt(er_) * 2 * np.pi / eta0):.4f}")
fc_te11 = c0 / (np.pi * (a + b) * np.sqrt(er_c))
p(f"TE11 cut-off estimate c0/(pi (a + b) sqrt(eps_r)) = {fc_te11 / 1e9:.2f} GHz")
p(f"1 A: H at r = a {1 / (2 * np.pi * a):.1f} A/m, at r = b {1 / (2 * np.pi * b):.1f} A/m")

# ---------------------------------------------------------------- 4. microstrip, Hammerstad-Jensen
p("\n[4] Microstrip, Hammerstad-Jensen, h = 0.5 mm, eps_r = 4.4")
for u in (1.0, 2.0):
    fu = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u) ** 0.7528)
    z01, ee, z0 = hammerstad_jensen(u, EPS_R)
    au = 1 + np.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    be = 0.564 * ((EPS_R - 0.9) / (EPS_R + 3)) ** 0.053
    Cair = 1 / (c0 * z01)
    Cs = ee * Cair
    p(f"u = {u}: f(u) = {fu:.5f}, f/u + sqrt(1 + 4/u^2) = {fu / u + np.sqrt(1 + 4 / u ** 2):.5f}, "
      f"Z01 = {z01:.3f} Ohm, a(u) = {au:.5f}, b = {be:.5f}, (1 + 10/u) = {1 + 10 / u:.3f}, "
      f"(1+10/u)^(-ab) = {(1 + 10 / u) ** (-au * be):.5f}, eps_eff = {ee:.4f}, Z0 = {z0:.3f} Ohm, "
      f"C0 = {Cair * 1e12:.3f} pF/m, C = {Cs * 1e12:.3f} pF/m, L = {z01 / c0 * 1e9:.2f} nH/m, "
      f"delay = {np.sqrt(ee) / c0 * 1e9:.3f} ns/m")
u50 = brentq(lambda u: hammerstad_jensen(u, EPS_R)[2] - 50, 0.5, 5)
z01, ee, z0 = hammerstad_jensen(u50, EPS_R)
p(f"50 Ohm: u = {u50:.4f} (w = {u50 * H_SUB * 1e3:.3f} mm), eps_eff = {ee:.4f}, Z01 = {z01:.3f}")
for u in (0.1, 10.0):
    z01, ee, z0 = hammerstad_jensen(u, EPS_R)
    p(f"u = {u}: Z01 = {z01:.2f}, eps_eff = {ee:.4f}, Z0 = {z0:.2f}")
p(f"eps_eff limits: (eps_r + 1)/2 = {(EPS_R + 1) / 2}, eps_r = {EPS_R}")

# filling fraction from HJ: q = d ln eps_eff / d ln eps_r
def q_hj(u, er, dr=1e-4):
    lo, hi = hammerstad_jensen(u, er * (1 - dr))[1], hammerstad_jensen(u, er * (1 + dr))[1]
    return (np.log(hi) - np.log(lo)) / (np.log(er * (1 + dr)) - np.log(er * (1 - dr)))


uu = np.logspace(-1, 1, 81)
rows = []
for u in uu:
    ee = hammerstad_jensen(u, EPS_R)[1]
    rows.append([u, q_hj(u, EPS_R), EPS_R * (ee - 1) / (ee * (EPS_R - 1)), ee])
write_table("ch03_filling.dat", ["u", "q", "qlin", "epseff"], rows)

p("\n[5] Dielectric loss, tan d = 0.02")
for u in (1.0, 2.0):
    z01, ee, z0 = hammerstad_jensen(u, EPS_R)
    q, ql = q_hj(u, EPS_R), EPS_R * (ee - 1) / (ee * (EPS_R - 1))
    Cs = ee / (c0 * z01)
    for f in (1e9, 10e9):
        G = 2 * np.pi * f * q * TAN_D * Cs
        ad = G * z0 / 2
        p(f"u = {u}, f = {f / 1e9:.0f} GHz: q = {q:.4f} (linear estimate {ql:.4f}), tand_eff = {q * TAN_D:.5f}, "
          f"G = {G * 1e3:.3f} mS/m, omega C = {2 * np.pi * f * Cs * 1e3:.2f} mS/m, alpha_d = {ad:.4f} Np/m "
          f"= {8.686 * ad:.3f} dB/m, 3 dB length {3 / (8.686 * ad) * 100:.1f} cm")
    # alpha_d by the textbook form pi f sqrt(eps_eff) q tand / c0
    p(f"   check alpha_d = pi f sqrt(eps_eff) q tan d / c0 at 1 GHz: {np.pi * 1e9 * np.sqrt(ee) * q * TAN_D / c0:.4f} Np/m")

# ---------------------------------------------------------------- 5. coupled pair (matrices from check 2)
p("\n[6] Coupled pair w = s = h = 0.5 mm, eps_r 4.4 (matrices from check_02, refine 1/4)")
Cm = np.array([[8.479931394029188e-11, -8.658589197087541e-12], [-8.65858919708756e-12, 8.479940061395148e-11]])
C0m = np.array([[2.7430178870191528e-11, -4.979639590384868e-12], [-4.979639590384844e-12, 2.7430188528925648e-11]])
Cs_, Cm_ = Cm[0, 0], Cm[0, 1]
C0s, C0m_ = C0m[0, 0], C0m[0, 1]
Lm = mu0 * e0 * np.linalg.inv(C0m)
p(f"C11 = {Cs_ * 1e12:.3f}, C12 = {Cm_ * 1e12:.3f}, C0_11 = {C0s * 1e12:.3f}, C0_12 = {C0m_ * 1e12:.3f} pF/m")
p(f"L11 = {Lm[0, 0] * 1e9:.2f}, L12 = {Lm[0, 1] * 1e9:.2f} nH/m")
p(f"capacitance to ground C11 + C12 = {(Cs_ + Cm_) * 1e12:.3f} pF/m, mutual -C12 = {-Cm_ * 1e12:.3f} pF/m")
ce, co, c0e, c0o = Cs_ + Cm_, Cs_ - Cm_, C0s + C0m_, C0s - C0m_
ze, zo = 1 / (c0 * np.sqrt(ce * c0e)), 1 / (c0 * np.sqrt(co * c0o))
p(f"Ce = {ce * 1e12:.3f}, Co = {co * 1e12:.3f}, C0e = {c0e * 1e12:.3f}, C0o = {c0o * 1e12:.3f} pF/m")
p(f"Le = L11 + L12 = {(Lm[0, 0] + Lm[0, 1]) * 1e9:.2f}, Lo = L11 - L12 = {(Lm[0, 0] - Lm[0, 1]) * 1e9:.2f} nH/m; "
  f"1/(c0^2 C0e) = {1 / (c0 ** 2 * c0e) * 1e9:.2f}, 1/(c0^2 C0o) = {1 / (c0 ** 2 * c0o) * 1e9:.2f}")
p(f"Ze = {ze:.3f}, Zo = {zo:.3f}, Zdiff = {2 * zo:.2f}, Zcomm = {ze / 2:.2f} Ohm, eps_e = {ce / c0e:.4f}, "
  f"eps_o = {co / c0o:.4f}")
p(f"kC = {-Cm_ / Cs_:.4f}, kL = {Lm[0, 1] / Lm[0, 0]:.4f}")
# charges for V1 = 1, V2 = 0 and V1 = V2 = 1, V1 = -V2 = 1
for v in ([1, 0], [1, 1], [1, -1]):
    q = Cm @ np.array(v, float)
    p(f"V = {v}: Q = ({q[0] * 1e12:.2f}, {q[1] * 1e12:.2f}) pC/m, energy {0.5 * np.array(v) @ Cm @ np.array(v) * 1e12:.2f} pJ/m")

# ---------------------------------------------------------------- 6. dispersion (Kirschning-Jansen)
p("\n[7] Dispersion of eps_eff, Kirschning-Jansen, h = 0.5 mm, eps_r 4.4")


def kj(f_ghz, u, er, ee0, h_mm):
    fn = f_ghz * h_mm
    P1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * np.exp(-8.7513 * u)
    P2 = 0.33622 * (1 - np.exp(-0.03442 * er))
    P3 = 0.0363 * np.exp(-4.6 * u) * (1 - np.exp(-(fn / 38.7) ** 4.97))
    P4 = 1 + 2.751 * (1 - np.exp(-(er / 15.916) ** 8))
    P = P1 * P2 * ((0.1844 + P3 * P4) * fn) ** 1.5763
    return er - (er - ee0) / (1 + P)


fg = np.linspace(0, 40, 161)
cols = [fg]
for u in (1.0, u50):
    ee0 = hammerstad_jensen(u, EPS_R)[1]
    e = kj(fg, u, EPS_R, ee0, H_SUB * 1e3)
    cols.append(e)
    for f in (1, 5, 10, 20, 40):
        ef = kj(f, u, EPS_R, ee0, H_SUB * 1e3)
        p(f"u = {u:.3f}, f = {f:3d} GHz: eps_eff = {ef:.4f} (static {ee0:.4f}, change {ef / ee0 - 1:+.2e}), "
          f"h/lambda0 = {H_SUB * f * 1e9 / c0:.4f}")
write_table("ch03_dispersion.dat", ["f", "ee1", "ee50"], np.column_stack(cols))

(DATA / "ch03_numbers.txt").write_text(out.getvalue())
print("wrote figures/data/ch03_numbers.txt")
