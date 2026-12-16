"""Chapter 7: numbers quoted in the text and the Whitney-function picture.

1. Element matrices of the corner tetrahedron (0, e_x, e_y, e_z) from sifem.fem3d.element_matrices,
   compared with the hand formulas; the three properties of the Whitney functions checked numerically;
   gradients in the kernel of K (discrete de Rham).
2. Quiver data of N_01 on that tetrahedron (figures/data/ch07_whitney.dat).
3. WR42 at 20 GHz (beta, guide wavelength, S21 of a 30 mm section, the conj(S) distance), the slab of
   check 8 at 20 GHz, Pozar's TE10 conductor attenuation for Cu and Al, the 1D dispersion model.
Writes figures/data/ch07_numbers.txt.
Run: MEM=2000M sh tools/remote.sh python book/scripts/ch07_numbers.py
"""
import numpy as np
from scipy.constants import c as C0, mu_0
from ch07_common import A_WG, B_WG, DATA, ETA0, KC, beta_te10, slab_exact, write_table

from sifem.fem3d import element_matrices, surface_impedance
from sifem.mesh3d import Mesh3D, TET_EDGES

out = []
say = lambda s: (out.append(s), print(s, flush=True))

# ---- 1. corner tetrahedron ------------------------------------------------------------------
P = np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
m = Mesh3D(P, [[0, 1, 2, 3]], [0], ["air"])
K, T, vol = element_matrices(m)
K, T = K[0], T[0]
say(f"corner tet: volume {vol[0]:.6f} (1/6 = {1/6:.6f})")
say("edges (local): " + " ".join(f"({i}{j})" for i, j in TET_EDGES))
say("K * 3 (curl-curl, times 3):\n" + np.array2string(np.round(3 * K, 10), precision=4))
say("T * 60 (mass, times 60):\n" + np.array2string(np.round(60 * T, 10), precision=4))
g = np.array([[-1.0, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def N(e, x):
    i, j = TET_EDGES[e]
    lam = np.array([1 - x.sum(), *x])
    return lam[i] * g[j] - lam[j] * g[i]


# line integrals of N_e along edge f (Gauss-Legendre, exact for linear integrands)
s, wq = np.polynomial.legendre.leggauss(3)
s, wq = (s + 1) / 2, wq / 2
LI = np.zeros((6, 6))
for e in range(6):
    for f in range(6):
        a, b = P[TET_EDGES[f, 0]], P[TET_EDGES[f, 1]]
        LI[e, f] = sum(w * N(e, a + t * (b - a)) @ (b - a) for t, w in zip(s, wq))
say(f"line-integral matrix int_f N_e . dl: max |LI - I| = {np.abs(LI - np.eye(6)).max():.1e}")
# Monte-Carlo-free check of T: degree-2 integrand, use a 4-point degree-2 rule on the tet
a_, b_ = 0.5854101966249685, 0.1381966011250105
qp = np.array([[b_, b_, b_], [a_, b_, b_], [b_, a_, b_], [b_, b_, a_]])
Tq = np.array([[sum(N(e, x) @ N(f, x) for x in qp) * vol[0] / 4 for f in range(6)] for e in range(6)])
say(f"mass matrix vs quadrature: max |T - Tq| = {np.abs(T - Tq).max():.1e}")
curl01 = 2 * np.cross(g[0], g[1])
say(f"curl N_01 = {curl01}, K_(01,01) = V |curl|^2 = {vol[0] * curl01 @ curl01:.6f} (4/3)")
say(f"T_(01,01) = {T[0, 0]:.6f} (1/12 = {1/12:.6f})")
# gradients are in the kernel of K
D = np.zeros((6, 4))
for e, (i, j) in enumerate(TET_EDGES):
    D[e, i], D[e, j] = -1, 1
rng = np.random.default_rng(0)
gv = rng.standard_normal(4)
say(f"K D g = 0: max |K D g| = {np.abs(K @ D @ gv).max():.1e}; |T D g| = {np.abs(T @ D @ gv).max():.3f}")
say(f"rank K = {np.linalg.matrix_rank(K)} (6 edges - 3 independent gradients), rank T = {np.linalg.matrix_rank(T)}")

# ---- 2. quiver data of N_01 ---------------------------------------------------------------------
rows = []
n = 4
for i in range(n + 1):
    for j in range(n + 1 - i):
        for k in range(n + 1 - i - j):
            x = 0.85 * np.array([i, j, k]) / n + 0.15 * 0.25      # grid shrunk towards the centroid
            v = N(0, x)
            rows.append((*x, *v))
write_table("ch07_whitney.dat", ["x", "y", "z", "u", "v", "w"], rows, fmt="%.5f")

# ---- 3. waveguide numbers ---------------------------------------------------------------------
f0 = 20e9
k0 = 2 * np.pi * f0 / C0
b = beta_te10(f0).real
say(f"WR42: f_c = {C0 / (2 * A_WG) / 1e9:.4f} GHz, k0 = {k0:.3f}, kc = {KC:.3f}, beta = {b:.3f} rad/m,"
    f" lambda_g = {2 * np.pi / b * 1e3:.3f} mm, lambda0 = {C0 / f0 * 1e3:.3f} mm")
for L in (30e-3,):
    ph = b * L
    say(f"L = {L*1e3:.0f} mm: beta L = {ph:.4f} rad = {np.degrees(ph):.2f} deg = {np.degrees(ph) % 360:.2f} deg mod 360;"
        f" S21 = {np.exp(-1j * ph):.5f}; |exp(+j bL) - exp(-j bL)| = 2|sin bL| = {2 * abs(np.sin(ph)):.4f}")
for f in (18e9, 26e9):
    bb = beta_te10(f).real
    say(f"  f = {f/1e9:.0f} GHz: beta = {bb:.2f} rad/m, beta L(30 mm) = {bb * 0.03:.3f} rad, lambda_g = {2*np.pi/bb*1e3:.2f} mm")
# |exp(+j beta L) - exp(-j beta L)| over the band (the conj(S) distance of the empty guide), and its zeros
fc_ = np.linspace(18e9, 26e9, 321)
bc_ = beta_te10(fc_).real
write_table("ch07_conj_curve.dat", ["f", "conj"], [(f / 1e9, 2 * abs(np.sin(x * 0.03))) for f, x in zip(fc_, bc_)])
for n_ in (3, 4):
    f_ = C0 / (2 * np.pi) * np.sqrt((n_ * np.pi / 0.03) ** 2 + KC**2)
    say(f"beta L = {n_} pi (30 mm) at f = {f_/1e9:.3f} GHz")
a20 = np.sqrt((2 * np.pi / A_WG) ** 2 - k0**2)
say(f"TE20 decay at 20 GHz: alpha = {a20:.1f} Np/m, 1/alpha = {1e3 / a20:.2f} mm")
say(f"1D dispersion model, (k h)^2/24 at h = 0.65 mm, 20 GHz: {(b * 0.65e-3) ** 2 / 24:.2e}; "
    f"times beta L (30 mm): {(b * 0.65e-3) ** 2 / 24 * b * 0.03:.2e}")

# slab
b2 = beta_te10(f0, 4.0).real
Z1, Z2 = 2 * np.pi * f0 * mu_0 / b, 2 * np.pi * f0 * mu_0 / b2
s11, s21 = slab_exact(f0, 4.0)
s11f, s21f = slab_exact(f0, 4.0, z1=0.0)
say(f"slab eps 4, d 3 mm, 20 GHz: beta2 = {b2:.2f} rad/m, beta2 d = {b2*3e-3:.4f} rad = {np.degrees(b2*3e-3):.2f} deg,"
    f" Z1 = {Z1:.2f} Ohm, Z2 = {Z2:.2f} Ohm, Gamma(interface) = {(Z2 - Z1) / (Z2 + Z1):.4f}")
say(f"  at the slab faces: S11 = {s11f:.5f} (|.| {abs(s11f):.4f}, {np.degrees(np.angle(s11f)):.2f} deg),"
    f" S21 = {s21f:.5f} (|.| {abs(s21f):.4f}, {np.degrees(np.angle(s21f)):.2f} deg)")
say(f"  with 3 mm feeds: S11 = {s11:.5f} ({np.degrees(np.angle(s11)):.2f} deg), S21 = {s21:.5f}"
    f" ({np.degrees(np.angle(s21)):.2f} deg); |S11|^2+|S21|^2 = {abs(s11)**2 + abs(s21)**2:.12f}")
fs = np.linspace(18e9, 26e9, 801)
s11s = np.array([abs(slab_exact(f, 4.0)[0]) for f in fs])
say(f"  |S11| over 18-26 GHz: min {s11s.min():.4f} at {fs[s11s.argmin()]/1e9:.2f} GHz, max {s11s.max():.4f} at {fs[s11s.argmax()]/1e9:.2f} GHz")

# Pozar attenuation
for name, sig in (("Cu", 5.8e7), ("Al", 3.8e7)):
    Zs = complex(surface_impedance(f0, sig))
    Rs = Zs.real
    delta = np.sqrt(2 / (2 * np.pi * f0 * mu_0 * sig))
    al = Rs * (2 * B_WG * np.pi**2 + A_WG**3 * k0**2) / (A_WG**3 * B_WG * b * k0 * ETA0)
    say(f"{name} sigma {sig:.2e}: delta = {delta*1e6:.4f} um, R_s = {Rs:.5f} Ohm, |Z_s|/eta0 = {abs(Zs)/ETA0:.2e},"
        f" alpha_c = {al:.5f} Np/m = {8.686*al:.4f} dB/m; 40 mm: {8.686*al*0.04:.5f} dB, "
        f"power absorbed 1-exp(-2 alpha L) = {1-np.exp(-2*al*0.04):.5f}; wall term w mu0/|Zs| h(0.5mm) = "
        f"{2*np.pi*f0*mu_0/abs(Zs)*0.5e-3:.0f} vs 1/h = {1/0.5e-3:.0f}")
    # split of the loss: side walls vs broad walls
    side = B_WG
    broad = A_WG / 2 + b**2 * A_WG**3 / (2 * np.pi**2)
    say(f"   loss split: side walls {side/(side+broad):.3f}, broad walls {broad/(side+broad):.3f}")
(DATA / "ch07_numbers.txt").write_text("\n".join(out) + "\n")
