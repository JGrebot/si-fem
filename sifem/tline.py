r"""Uniform (multiconductor) transmission lines from per-unit-length R, L, G, C: propagation, S-parameters, cascades.

Conventions (BRIEF.md): SI units; time dependence e^{+j omega t}; Z = R + j omega L (series impedance per unit
length), Y = G + j omega C (shunt admittance per unit length), both N x N for N signal conductors over a common
return; gamma = alpha + j beta with alpha, beta >= 0; a wave travelling towards +z is exp(-gamma z).
S-parameters are power waves on stated reference impedances (scikit-rf ``s_def="power"``).
Port order of a line with N conductors (a 2N-port): ports 1..N are conductors 1..N at z = 0 (near end), ports
N+1..2N the same conductors at z = l (far end). For a single line: port 1 at z = 0, port 2 at z = l.

1. Telegrapher equations
------------------------
Cut the line into slices dz. Each slice has a series impedance Z dz (conductor resistance and the flux linked per
unit current) and a shunt admittance Y dz (dielectric leakage and the charge per unit voltage). Kirchhoff's voltage
law over the series element and the current law at the shunt node give, as dz -> 0, for the vectors of conductor
voltages V(z) and currents I(z) (current counted positive towards +z):

    dV/dz = -Z I,        dI/dz = -Y V.                                                     (1)

Eliminating I:  d^2 V / dz^2 = (Z Y) V.  For a single line Z Y = gamma^2 and V = V+ e^{-gamma z} + V- e^{+gamma z},
with gamma = sqrt(Z Y) taken with Re gamma >= 0 (the + wave decays towards +z). The current follows from (1):
I = -(1/Z) dV/dz = (gamma/Z)(V+ e^{-gamma z} - V- e^{+gamma z}), so a forward wave has V/I = Zc = Z/gamma =
sqrt(Z/Y), the characteristic impedance.

Branch of the square root. We compute gamma = j sqrt(-Z Y) with numpy's principal square root (real part >= 0).
For a passive line Im(-ZY) = -omega (R C + L G) <= 0, so sqrt(-ZY) lies in the fourth quadrant and gamma = j sqrt(.)
has alpha >= 0 and beta >= 0; in the lossless case -ZY = omega^2 L C > 0 and gamma = j omega sqrt(LC) exactly,
with no round-off ambiguity about the sign of beta (the naive sqrt(ZY) of a negative number with a -0j imaginary
part would return -j beta).

2. N coupled conductors: modes from the eigen-decomposition of Z Y
------------------------------------------------------------------
Diagonalise Z Y = T_V diag(gamma_k^2) T_V^{-1} (the columns of T_V are the modal voltage vectors). Writing
V = T_V v, the equation for v decouples: v_k'' = gamma_k^2 v_k, so v_k = a_k e^{-gamma_k z} + b_k e^{+gamma_k z}.
From (1), I = -Z^{-1} dV/dz = Z^{-1} T_V diag(gamma) (a e^{-gamma z} - b e^{+gamma z}) =: T_I i, with the modal
current matrix

    T_I = Z^{-1} T_V diag(gamma),        i_k = a_k e^{-gamma_k z} - b_k e^{+gamma_k z}.

A forward wave (b = 0) has V = T_V a, I = T_I a, hence the characteristic impedance matrix (V = Zc I)

    Zc = T_V T_I^{-1} = T_V diag(1/gamma) T_V^{-1} Z = (Z Y)^{-1/2} Z,

which does not depend on how the eigenvectors are scaled. For a symmetric pair Z = [[Zs, Zm], [Zm, Zs]] (and Y
alike) the eigenvectors are the even (1, 1) and odd (1, -1) modes, with gamma_e^2 = (Zs + Zm)(Ys + Ym) and
gamma_o^2 = (Zs - Zm)(Ys - Ym): each mode is a scalar line. Check 14 tests the matrix code against this.

3. Chain (ABCD) matrix of a length l
------------------------------------
In modal variables, with v_k(0) = a + b, i_k(0) = a - b and v_k(l) = a e^{-g l} + b e^{g l},
i_k(l) = a e^{-g l} - b e^{g l}, one checks directly that

    [v(0); i(0)] = [[cosh(g l), sinh(g l)], [sinh(g l), cosh(g l)]] [v(l); i(l)]

(mode by mode). Going back with V = T_V v, I = T_I i:

    [V(0); I(0)] = [[A, B], [C, D]] [V(l); I(l)],
    A = T_V cosh T_V^{-1},  B = T_V sinh T_I^{-1},  C = T_I sinh T_V^{-1},  D = T_I cosh T_I^{-1},

with cosh, sinh the diagonal matrices of cosh(gamma_k l), sinh(gamma_k l). Scalar line: A = D = cosh(gamma l),
B = Zc sinh(gamma l), C = sinh(gamma l)/Zc, the textbook result. I(l) is the current *leaving* the far end,
which is the standard chain-matrix convention (so ABCD matrices multiply when blocks are cascaded).

4. Why S follows, and how it is computed
----------------------------------------
Power waves at a port with voltage V, current I flowing *into* the port and reference impedance Zr (Re Zr > 0):

    a = (V + Zr I) / (2 sqrt(Re Zr)),        b = (V - Zr^* I) / (2 sqrt(Re Zr)),

|a|^2 - |b|^2 = Re(V I^*) is the power delivered to the port. S is the matrix with b = S a. Because a and b are
linear in (V, I), and (V, I) at all ports are linear in the 2N modal amplitudes, S = (outgoing map)(incoming map)^-1.

`line_s` (used by default): express the port quantities through the modal amplitudes a (forward, referred to
z = 0) and b' = e^{-gamma l} b (backward, referred to z = l). With E = diag(e^{-gamma_k l}):

    V(0) = T_V (a + E b'),    I(0) = T_I (a - E b'),    V(l) = T_V (E a + b'),    I_into(l) = -T_I (E a - b').

Only decaying exponentials appear, so the formula does not overflow for long lossy lines (cosh(gamma l) would
grow like e^{alpha l}; at 500 GHz a 20 cm FR-4 line has alpha l ~ 40). Stack these into [V_p; I_p] = M x with
x = [a; b'], then a_p = F (V_p + Zr I_p), b_p = F (V_p - Zr^* I_p) with F = diag(1/(2 sqrt(Re Zr))), and
S = (F (V-map - Zr^* I-map)) (F (V-map + Zr I-map))^{-1}.

`abcd_to_s` (any network given by its chain matrix, used as an independent route in check 14): the ABCD relation
is a set of 2N linear constraints E_c V_p + H_c I_p = 0 on the port voltages V_p = [V1; V2] and port currents
into the network I_p = [I1; -I2]:  V1 - A V2 - B I2 = 0,  I1 - C V2 - D I2 = 0, i.e.

    E_c = [[1, -A], [0, -C]],   H_c = [[0, B], [1, D]]   (blocks N x N, using I2 = -I_p2).

Inverting the wave definitions, I_p = (a - b)/sqrt(Re Zr) and V_p = (Zr^* a + Zr b)/sqrt(Re Zr); substituting
and writing u = a/sqrt(Re Zr), w = b/sqrt(Re Zr):  (E_c Zr - H_c) w = -(E_c Zr^* + H_c) u, hence

    S = sqrt(Re Zr) [-(E_c Zr - H_c)^{-1} (E_c Zr^* + H_c)] / sqrt(Re Zr).

Scalar, real Zr = R0 on both ports, this reduces to the textbook S21 = 2 / (A + B/R0 + C R0 + D).

Reference impedances. Real positive references (50 Ohm, or the real Zc of a lossless line) are the normal case and
the only one used in the checks. Complex references are accepted (power-wave definition), but note that with
power waves a lossy line terminated in its own complex Zc does *not* give S11 = 0 (a power wave is reflection-free
on the conjugate load Zr^*); "pseudo-waves" would, and are not implemented.

5. Cascading S-matrices: star product, not T-matrices
-----------------------------------------------------
Two blocks A (ports: left set 1, right set 2) and B (left set 2 joined to A's right set, right set 3), with the
same reference impedance on the joined ports. On the joined ports A's outgoing wave is B's incident wave and vice
versa. Eliminating the internal waves (a geometric series of multiple reflections, summed in closed form):

    S11 = A11 + A12 (1 - B11 A22)^{-1} B11 A21,      S12 = A12 (1 - B11 A22)^{-1} B12,
    S21 = B21 (1 - A22 B11)^{-1} A21,                S22 = B22 + B21 (1 - A22 B11)^{-1} A22 B12.

This is the Redheffer star product, the same operation as the EME interface cascade. The alternative, converting
each block to a transfer (T) matrix and multiplying, needs S21^{-1}: for a long lossy line S21 ~ e^{-alpha l} is
tiny, so T has entries ~ e^{+alpha l} and the product loses digits (and S21 can be exactly singular for a
reflecting stub). The star product only inverts 1 - B11 A22, which is well conditioned for passive blocks
(||B11 A22|| < 1). Cost is the same order.

6. Reference-plane shifts
-------------------------
Adding a length d_m of line *matched to the reference impedance* in front of port m multiplies the incident and
the outgoing wave at that port by e^{-gamma_m d_m} each, so S'_mq = S_mq e^{-gamma_m d_m} e^{-gamma_q d_q}.
Removing it (de-embedding, moving the plane into the device) is d_m < 0 in this formula; `shift_reference` uses the
de-embedding sign of `sparams.deembed` (positive d moves the plane into the device). This is exact only for a feed
whose Zc equals the reference; otherwise cascade the feed's S-matrix with `cascade` (or its inverse).

7. Frequency-dependent RLGC and causality
-----------------------------------------
Any physical line has an impulse response that vanishes before the excitation: Z(omega) and Y(omega) must be
analytic in the lower half omega-plane (for e^{+j omega t}), and then their real and imaginary parts are tied by
Kramers-Kronig relations. Two common simplifications break this:

- constant tan delta with constant eps': eps = eps' (1 - j tan d) for all f. Then G = omega C tan d grows linearly
  with f with no matching change of C(f); the attenuation is linear in |f| with a perfectly linear phase, whose
  impulse response is a Lorentzian centred on the delay, non-zero before the wave arrives and even before t = 0.
  Fine for an insertion-loss plot at one frequency, wrong in an eye diagram.
- R(f) = R_s(f)/w alone (a real sqrt(f) resistance without its internal inductance).

Djordjevic-Sarkar (wideband Debye) model (A. R. Djordjevic, R. M. Biljic, V. D. Likar-Smiljanic, T. K. Sarkar,
IEEE Trans. EMC 43(4), 2001): a continuous, uniform distribution of Debye relaxations between omega_1 and omega_2
(in log10 frequency) gives, integrating 1/(1 + j omega/omega_r) over log10(omega_r),

    eps_r(omega) = eps_inf + (Delta eps / (m2 - m1)) * log10( (omega_2 + j omega) / (omega_1 + j omega) ),

with omega_i = 10^{m_i} rad/s. Each Debye term is causal, so the sum is causal. The imaginary part of the log is
(atan(omega/omega_2) - atan(omega/omega_1)) / ln 10, which is close to -(pi/2)/ln 10 for omega_1 << omega << omega_2:
eps'' is almost flat across the band, which is why the model reproduces the nearly constant tan d of FR-4, while
eps' decreases slowly (logarithmically) with f, as Kramers-Kronig demands. Fit (`djordjevic_sarkar`): given eps' and tan d at f_ref, with L = log10((w2 + j w)/(w1 + j w)) at w_ref,
k = Delta eps/(m2 - m1) solves Im: -eps' tan d = k Im L, and eps_inf = eps' - k Re L. Defaults f1 = 1 kHz,
f2 = 1 THz (common choice; they bracket the band of interest).

Inhomogeneous cross-section (microstrip: substrate + air). We need C(f) and G(f) for a dispersive substrate without
re-solving the Laplace problem at every frequency. With the static solve at f_ref (C, the air-filled C0, and the
substrate permittivity eps'_ref), each entry of the capacitance matrix depends on eps_sub; we use its linear
interpolation between eps_sub = 1 (C0) and eps_sub = eps'_ref (C):

    Y(f) = j omega [ C0 + (C - C0) (eps_c(f) - 1) / (eps'_ref - 1) ],

with eps_c(f) the complex substrate permittivity. For a single line this is the "filling factor" picture
eps_eff = 1 + q (eps_r - 1), q fixed. It is exact for a homogeneous dielectric, first order in the change of
eps_sub otherwise; it is causal because it is an affine function of a causal eps_c(f).

Conductor loss placeholder (until `eddy.py` provides R(f), L(f)): `skin_impedance_placeholder` returns the internal
impedance per unit length Z_int(f) = R_dc sqrt(1 + j f / f_d) with R_dc = 1/(sigma w t) and
f_d = 1/(2 pi mu0 sigma t^2). It is causal (in s = j omega its only singularity is the branch point s = -2 pi f_d, in the left half
plane), equals R_dc at DC and tends to (1 + j) R_s / w at high frequency (R_s = sqrt(pi f mu0 / sigma)): the
classical "current on one face of the strip" estimate, with the internal inductance that goes with sqrt(j f).
It ignores the ground-plane loss, edge crowding and roughness, so it underestimates the loss: PLACEHOLDER ONLY.
`microstrip_zy` takes any Z_int(f) callable, so the eddy-current table can be plugged in with `table_zy` or a
callable that interpolates it.

Assumptions: quasi-TEM (no dispersion of the static field pattern), uniform line, common return conductor.
Written fresh for si-fem; no code reused. scikit-rf is used only as an independent cross-check (check 14) and for
Touchstone files (`sparams`).
"""
import numpy as np
from scipy.constants import mu_0

TWO_PI = 2 * np.pi


# ---------------------------------------------------------------------------------------------------------------------
# Per-unit-length data
# ---------------------------------------------------------------------------------------------------------------------
def _as_stack(x, F):
    """Scalar, (N, N), (F,), or (F, N, N) -> (F, N, N) complex."""
    x = np.asarray(x, complex)
    if x.ndim == 0:
        return np.broadcast_to(x, (F, 1, 1)).copy()
    if x.ndim == 1:
        return x.reshape(F, 1, 1).copy()
    if x.ndim == 2:
        return np.broadcast_to(x, (F,) + x.shape).copy()
    return x.copy()


def zy_from_rlgc(f, R, L, G, C):
    """Z = R + j w L and Y = G + j w C as (F, N, N) arrays. Each of R, L, G, C may be a scalar, an (N, N) matrix,
    an (F,) array (one line) or an (F, N, N) table."""
    f = np.atleast_1d(np.asarray(f, float))
    F = len(f)
    w = TWO_PI * f[:, None, None]
    return _as_stack(R, F) + 1j * w * _as_stack(L, F), _as_stack(G, F) + 1j * w * _as_stack(C, F)


def table_zy(f, f_tab, R_tab, L_tab, G_tab, C_tab):
    """Z, Y on frequencies f from an RLGC table (f_tab increasing; R, L, G, C tables of shape (F_tab,) or
    (F_tab, N, N)), by linear interpolation of each entry. The interface for the eddy-current R(f), L(f) table."""
    f = np.atleast_1d(np.asarray(f, float))

    def interp(tab):
        tab = np.asarray(tab, float)
        flat = tab.reshape(len(f_tab), -1)
        out = np.stack([np.interp(f, f_tab, flat[:, k]) for k in range(flat.shape[1])], axis=1)
        return out.reshape((len(f),) + tab.shape[1:])
    return zy_from_rlgc(f, interp(R_tab), interp(L_tab), interp(G_tab), interp(C_tab))


# ---------------------------------------------------------------------------------------------------------------------
# Modes, gamma, Zc
# ---------------------------------------------------------------------------------------------------------------------
def modes(Z, Y):
    """Modal decomposition (section 2). Z, Y: (F, N, N). Returns gamma (F, N) with Re, Im >= 0, T_V and T_I (F, N, N)."""
    Z, Y = np.asarray(Z, complex), np.asarray(Y, complex)
    if Z.shape[-1] == 1:
        gamma = 1j * np.sqrt(-(Z * Y)[:, 0, 0])[:, None]
        TV = np.ones_like(Z)
    else:
        lam, TV = np.linalg.eig(Z @ Y)
        gamma = 1j * np.sqrt(-lam)
    TI = np.linalg.solve(Z, TV * gamma[:, None, :])
    return gamma, TV, TI


def gamma_zc(Z, Y):
    """(gamma (F, N), Zc (F, N, N)) with Zc = T_V T_I^{-1}. Single line: gamma = sqrt(ZY), Zc = sqrt(Z/Y)."""
    gamma, TV, TI = modes(Z, Y)
    return gamma, TV @ np.linalg.inv(TI)


def low_loss_alpha(R, L, G, C):
    """Low-loss approximation alpha ~ R/(2 Z0) + G Z0/2 with Z0 = sqrt(L/C) (single line). From
    gamma = j w sqrt(LC) sqrt((1 - j a)(1 - j b)), a = R/(wL), b = G/(wC): alpha = w sqrt(LC)(a + b)/2 + O(a^3)."""
    Z0 = np.sqrt(L / C)
    return R / (2 * Z0) + G * Z0 / 2


# ---------------------------------------------------------------------------------------------------------------------
# Chain matrix and S-parameters
# ---------------------------------------------------------------------------------------------------------------------
def abcd(Z, Y, length):
    """Chain matrix (F, 2N, 2N) of a line of the given length (section 3)."""
    gamma, TV, TI = modes(Z, Y)
    gl = gamma * length
    ch, sh = np.cosh(gl)[:, None, :], np.sinh(gl)[:, None, :]
    TVi, TIi = np.linalg.inv(TV), np.linalg.inv(TI)
    A = (TV * ch) @ TVi
    B = (TV * sh) @ TIi
    C = (TI * sh) @ TVi
    D = (TI * ch) @ TIi
    return np.block([[A, B], [C, D]])


def _zref(z_ref, F, P):
    z = np.asarray(z_ref, complex)
    return np.broadcast_to(z, (F, P)) if z.ndim < 2 else z


def _waves_to_s(Vmap, Imap, zr):
    """S from port voltage and current maps (F, P, P) acting on some internal amplitudes x: V_p = Vmap x, I_p = Imap x
    (current into the ports); zr (F, P). Power waves (section 4)."""
    Fd = 1.0 / (2 * np.sqrt(zr.real))
    inc = Fd[:, :, None] * (Vmap + zr[:, :, None] * Imap)
    out = Fd[:, :, None] * (Vmap - np.conj(zr)[:, :, None] * Imap)
    return np.linalg.solve(np.swapaxes(inc, 1, 2), np.swapaxes(out, 1, 2)).swapaxes(1, 2)  # out @ inc^{-1}


def line_s(Z, Y, length, z_ref=50.0):
    """S-matrix (F, 2N, 2N) of a uniform line, ports [near 1..N, far 1..N], power waves on z_ref (scalar, (2N,) or
    (F, 2N)). Overflow-free modal formulation (section 4)."""
    gamma, TV, TI = modes(Z, Y)
    F, N = gamma.shape
    E = np.exp(-gamma * length)[:, None, :]                  # acts on columns (modes)
    Vmap = np.block([[TV, TV * E], [TV * E, TV]])
    Imap = np.block([[TI, -TI * E], [-TI * E, TI]])
    return _waves_to_s(Vmap, Imap, _zref(z_ref, F, 2 * N))


def abcd_to_s(M, z_ref=50.0):
    """S (F, 2N, 2N) of a network given by its chain matrix M (F, 2N, 2N), power waves on z_ref (section 4)."""
    M = np.asarray(M, complex)
    F, P = M.shape[0], M.shape[1]
    N = P // 2
    A, B, C, D = M[:, :N, :N], M[:, :N, N:], M[:, N:, :N], M[:, N:, N:]
    I, O = np.broadcast_to(np.eye(N), A.shape), np.zeros_like(A)
    Ec = np.block([[I, -A], [O, -C]])
    Hc = np.block([[O, B], [I, D]])
    zr = _zref(z_ref, F, P)
    sq = np.sqrt(zr.real)
    Sw = -np.linalg.solve(Ec * zr[:, None, :] - Hc, Ec * np.conj(zr)[:, None, :] + Hc)
    return Sw * sq[:, :, None] / sq[:, None, :]


def cascade(Sa, Sb):
    """Star product of two 2N-port S-matrices (F, 2N, 2N): A's ports N+1..2N joined to B's ports 1..N (section 5).
    Both blocks must use the same reference impedance on the joined ports."""
    Sa, Sb = np.asarray(Sa, complex), np.asarray(Sb, complex)
    N = Sa.shape[-1] // 2
    A11, A12, A21, A22 = Sa[..., :N, :N], Sa[..., :N, N:], Sa[..., N:, :N], Sa[..., N:, N:]
    B11, B12, B21, B22 = Sb[..., :N, :N], Sb[..., :N, N:], Sb[..., N:, :N], Sb[..., N:, N:]
    I = np.eye(N)
    X = np.linalg.solve(I - B11 @ A22, B11 @ A21)            # (1 - B11 A22)^{-1} B11 A21
    Y = np.linalg.solve(I - B11 @ A22, B12)                  # (1 - B11 A22)^{-1} B12
    W = np.linalg.solve(I - A22 @ B11, A21)                  # (1 - A22 B11)^{-1} A21
    U = np.linalg.solve(I - A22 @ B11, A22 @ B12)            # (1 - A22 B11)^{-1} A22 B12
    return np.block([[A11 + A12 @ X, A12 @ Y], [B21 @ W, B22 + B21 @ U]])


def shift_reference(S, gamma, d):
    """Move reference planes along matched feeds (section 6): S'_mq = S_mq e^{gamma_m d_m} e^{gamma_q d_q};
    d > 0 moves the plane into the device (removes line), d < 0 adds line. gamma: (P,) or (F, P) complex."""
    S = np.asarray(S, complex)
    ph = np.exp(np.asarray(gamma, complex) * np.asarray(d, float))
    return S * ph[..., :, None] * ph[..., None, :]


def to_mixed_mode(S):
    """Single-ended 4-port (ports [1: line 1 near, 2: line 2 near, 3: line 1 far, 4: line 2 far]) to mixed mode
    [[Sdd, Sdc], [Scd, Scc]], each block 2 x 2 over (near, far). Differential wave a_d = (a_1 - a_2)/sqrt 2, common
    a_c = (a_1 + a_2)/sqrt 2 at each end, i.e. Smm = M S M^T with M orthogonal. Valid when all four single-ended
    references are equal (R): the differential reference is then 2R and the common one R/2."""
    M = np.array([[1, -1, 0, 0], [0, 0, 1, -1], [1, 1, 0, 0], [0, 0, 1, 1]]) / np.sqrt(2)
    return M @ np.asarray(S, complex) @ M.T


# ---------------------------------------------------------------------------------------------------------------------
# Frequency-dependent materials (section 7)
# ---------------------------------------------------------------------------------------------------------------------
def djordjevic_sarkar(f, eps_r, tan_d, f_ref=1e9, f1=1e3, f2=1e12):
    """Causal wideband Debye permittivity eps'(f) - j eps''(f), fitted to eps_r and tan_d at f_ref.
    f1 < f2 bound the relaxation band (Hz). Returns complex eps_r(f) (e^{+jwt} sign: Im <= 0)."""
    w1, w2, wr = TWO_PI * f1, TWO_PI * f2, TWO_PI * f_ref
    Lr = np.log10((w2 + 1j * wr) / (w1 + 1j * wr))
    k = -eps_r * tan_d / Lr.imag                           # Delta eps / (m2 - m1)
    eps_inf = eps_r - k * Lr.real
    w = TWO_PI * np.asarray(f, float)
    return eps_inf + k * np.log10((w2 + 1j * w) / (w1 + 1j * w))


def constant_tand(f, eps_r, tan_d):
    """Non-causal reference model eps_r (1 - j tan d), the same at every frequency."""
    return np.full(np.shape(f), eps_r * (1 - 1j * tan_d), complex)


def skin_impedance_placeholder(f, sigma, w, t):
    """PLACEHOLDER internal impedance per unit length of a strip (Ohm/m), causal: R_dc sqrt(1 + j f/f_d),
    R_dc = 1/(sigma w t), f_d = 1/(2 pi mu0 sigma t^2); high-f limit (1 + j) R_s / w. Ground loss, edge crowding
    and roughness are ignored (section 7). To be replaced by the eddy-current R(f), L_int(f)."""
    Rdc = 1.0 / (sigma * w * t)
    fd = 1.0 / (TWO_PI * mu_0 * sigma * t ** 2)
    return Rdc * np.sqrt(1 + 1j * np.asarray(f, float) / fd)


def microstrip_zy(f, static, eps_r, tan_d, f_ref=None, dielectric="djordjevic-sarkar", z_int=None):
    """Z(f), Y(f) (F, N, N) of a quasi-TEM line from a static solve (`rlgc_static.StaticRLGC`: C, C0, L external).

    Y(f) = j w [C0 + (C - C0)(eps_c(f) - 1)/(eps_r - 1)] (section 7), eps_c from `djordjevic_sarkar` (default) or
    `constant_tand` (dielectric="constant"). Z(f) = j w L_ext + z_int(f), where z_int is a callable f -> (F,), (F, N, N)
    or None (perfect conductors). f_ref defaults to static.freq, the frequency at which (eps_r, tan_d) are given."""
    f = np.atleast_1d(np.asarray(f, float))
    f_ref = static.freq if f_ref is None else f_ref
    if dielectric == "djordjevic-sarkar":
        eps_c = djordjevic_sarkar(f, eps_r, tan_d, f_ref)
    elif dielectric == "constant":
        eps_c = constant_tand(f, eps_r, tan_d)
    else:
        raise ValueError(dielectric)
    C, C0 = np.atleast_2d(static.C), np.atleast_2d(static.C0)
    w = TWO_PI * f[:, None, None]
    Ceff = C0 + (C - C0) * ((eps_c - 1) / (eps_r - 1))[:, None, None]
    Y = 1j * w * Ceff
    Z = 1j * w * np.atleast_2d(static.L)
    if z_int is not None:
        zi = np.asarray(z_int(f), complex)
        if zi.ndim == 1:                                   # same internal impedance on every conductor
            zi = zi[:, None, None] * np.eye(Z.shape[-1])
        Z = Z + zi
    return Z, Y
