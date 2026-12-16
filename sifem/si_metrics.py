r"""Signal-integrity metrics for the design dashboard: TDR impedance profile, mixed-mode S-parameters, illustrative
spec-limit lines, eye-mask test, near- and far-end crosstalk (time and frequency).

Conventions (BRIEF.md): e^{+j omega t}, so a delay tau is H = e^{-j omega tau}; SI units (Hz, s, V, Ohm);
S-parameters are power waves on a real reference impedance Z_ref, so at a port terminated in Z_ref the port voltage
is sqrt(Z_ref) b and the incident voltage wave is V_inc = sqrt(Z_ref) a. Time responses use the grids and the exact
step-response integration of `sifem.channel` (sections 1-4 there).

1. Edge with a stated rise time
-------------------------------
Every time-domain quantity here is the response to a step whose edge is Gaussian: the ideal step convolved with a
Gaussian of standard deviation sigma, i.e. the step u(t) = (1/2)(1 + erf(t / (sigma sqrt 2))), spectrum of the
smoothing E(f) = exp(-2 pi^2 sigma^2 f^2). The p-level of the edge is reached at t = sigma Phi^{-1}(p) (Phi the
standard normal distribution), so

    10-90 % rise time = 2 Phi^{-1}(0.9) sigma = 2.5631 sigma,     20-80 % rise time = 2 Phi^{-1}(0.8) sigma = 1.6832 sigma.

Why Gaussian: E(f) is real and positive (no phase, so it does not shift any delay; the 50 % point of the edge is
exactly at t = 0), it is the edge that TDR instruments and SI tools quote "a rise time" for, and it decays fast
enough that the response is band-limited to round-off on the grids used (choose f_max with
2 pi^2 sigma^2 f_max^2 >~ 30). The step response of a network H filtered by this edge is the step response of
H(f) E(f), computed exactly from the samples by `channel.step_response`.

2. TDR impedance profile from S11
---------------------------------
A TDR instrument launches a step V_inc(t) from a source matched to Z_ref and records the reflected voltage. With
power waves on Z_ref the reflected wave is b1 = S11 a1, so the reflected voltage per volt of incident step is

    rho(t) = step response of S11(f) E(f)          (dimensionless, -1 <= rho <= 1 for a passive one-port at DC).

A step reflected by a single impedance step Z1 -> Z2 seen through a matched, lossless lead of delay T is
rho = Gamma u(t - 2T) with Gamma = (Z2 - Z1)/(Z2 + Z1). Inverting Gamma for the impedance behind the step gives
the TDR impedance profile

    Z_tdr(t) = Z_ref (1 + rho(t)) / (1 - rho(t)),

plotted against the round-trip time t or against the distance d = v t / 2 (v the phase velocity of the lead).
Exactness and limits (stated, not hidden): Z_tdr is exact up to the first discontinuity (the reflection of a matched
lossless line is zero, so Z_tdr = Z_ref; after a step it is exactly Z2 while nothing else has arrived). Beyond the
first discontinuity it is a first-order reading: a later step is seen through the earlier ones (transmission
factor 1 - Gamma^2, multiple reflections), and on a lossy line the series resistance makes Z_tdr creep upwards
with time (the reflection of a long lossy line is not zero: rho(t) -> (R t v/2)/(2 Z0) to first order). A section
shorter than the rise time does not reach its plateau. TDR "peeling" algorithms remove these effects; they are not
implemented. The time resolution is set by the rise time: two discontinuities closer than about t_r v / 2 merge.

Delay measurement. The 50 % point of the reflected edge (level halfway between the plateaus before and after) is
at exactly 2 d / v for an isolated step, because the Gaussian edge is symmetric; `crossing_time` finds it by
linear interpolation between samples. At the 50 % point (the inflection of the edge, u'' = 0) the interpolation
error is third order, O(dt^3/sigma^2); at the 20 % or 80 % point it is second order, about (dt^2/8) |u''/u'| =
(dt^2/8) 0.84/sigma per crossing, 0.15 ps at dt = 5 ps, sigma = 17.8 ps (found by check 21.4, first run). Rise
times are therefore read on an oversampled waveform (`step_with_edge(..., oversample)`).

3. Mixed-mode (differential / common) S-parameters
--------------------------------------------------
For a 4-port with single-ended ports [1: line 1 near, 2: line 2 near, 3: line 1 far, 4: line 2 far] and equal real
references R, the differential and common waves at each end are a_d = (a_1 - a_2)/sqrt 2, a_c = (a_1 + a_2)/sqrt 2.
`tline.to_mixed_mode` returns Smm = M S M^T (M orthogonal) ordered [d near, d far, c near, c far]; we name the
entries engineers read: Sdd21 (differential insertion loss), Sdd11 (differential return loss), Scd21 (conversion of
a differential drive at the near end to common mode at the far end: radiated-emission and noise risk), Scc21.
Reference impedances: 2R differential, R/2 common. A geometrically symmetric pair has Scd = 0 exactly (the even
and odd modes do not mix); conversion needs an asymmetry, e.g. a length mismatch (skew) between the two legs.

4. Illustrative spec-limit lines
--------------------------------
`limit_line` is a piecewise-linear curve through given (f, dB) points, NaN outside them. `il_budget` returns the
straight line through 0 dB at DC and -budget dB at the Nyquist frequency f_N = bit_rate / 2 (NRZ). These are
ILLUSTRATIVE, not a standard: real limits come from the interface specification (PCIe, Ethernet, ...) and include
packages, connectors and equalisation capability.

5. Eye mask test
----------------
A mask is a convex polygon in the eye (time relative to the sampling instant, in UI; voltage relative to the eye
centre level, in V), here the classical hexagon of total width W, flat top of width W_f and total height H:
vertices, counter-clockwise, (-W/2, 0), (-W_f/2, -H/2), (W_f/2, -H/2), (W/2, 0), (W_f/2, H/2), (-W_f/2, H/2). The eye passes if no
trace sample lies strictly inside. A point is strictly inside a convex polygon with counter-clockwise vertices
p_k iff cross(p_{k+1} - p_k, x - p_k) > 0 for every edge k. Mask margin: the largest scale factor s such that the
polygon scaled by s about the centre is still violation-free (bisection; s >= 1 passes). Samples are tested, not
the continuous traces: with n_s samples per UI a trace can cross a mask corner between samples by at most its
slope times dt / 2.

6. Crosstalk of a weakly coupled pair: backward (NEXT) and forward (FEXT)
-------------------------------------------------------------------------
Symmetric lossless pair with per-unit-length matrices L = [[L11, L12], [L12, L11]], C = [[C11, C12], [C12, C11]]
(Maxwell C: C12 < 0). Coupling coefficients k_L = L12 / L11, k_C = -C12 / C11; isolated-line Z0 = sqrt(L11/C11),
v = 1/sqrt(L11 C11), delay T_D = l / v. Assumptions: weak coupling (the victim does not load the aggressor; terms
O(k^2) dropped), lossless, every port terminated in Z0 (no reflections), one velocity v (the even/odd velocity split
is O(k) and its effect on the waveforms is second order for rise times well above it).
Derivation. The aggressor carries the forward wave V1 = V e^{-j beta z}, I1 = V1 / Z0 (V = incident voltage on the
aggressor). The victim's telegrapher equations get the sources -j omega L12 I1 (series) and -j omega C12 V1 (shunt).
With the victim's forward and backward waves a = (V2 + Z0 I2)/2, b = (V2 - Z0 I2)/2, and omega L11 = beta Z0,
omega C11 Z0 = beta, the victim's own terms give da/dz = -j beta a, db/dz = +j beta b, and the sources add

    da/dz = -j beta a - (j omega / (2 v)) (k_L - k_C) V e^{-j beta z},
    db/dz = +j beta b - (j omega / (2 v)) (k_L + k_C) V e^{-j beta z}.

The forward source travels with the forward wave, so it accumulates: a(l) = -(k_L - k_C) (l / (2 v)) j omega V
e^{-j beta l}. The backward source with b(l) = 0 integrates to b(0) = ((k_L + k_C)/4) (1 - e^{-2 j beta l}) V. Hence,
per volt incident on the aggressor (beta l = omega T_D),

    NEXT(f) = K_b (1 - e^{-2 j omega T_D}),   K_b = (k_L + k_C)/4      -> time: K_b [V(t) - V(t - 2 T_D)],
    FEXT(f) = K_f l j omega e^{-j omega T_D}, K_f = -(k_L - k_C)/(2 v) -> time: K_f l dV/dt (t - T_D).

In words: the near-end victim sees a plateau K_b V lasting 2 T_D (saturated NEXT, independent of length once
2 T_D > t_r); the far-end victim sees a pulse proportional to the coupled length and to the edge rate, negative for
microstrip (k_L > k_C: the field partly in air), zero for a homogeneous dielectric (stripline: k_L = k_C).
With power waves on Z0 at all ports and the aggressor driven at port 1, NEXT = S21 (victim near end, port 2) and
FEXT = S41 (victim far end, port 4): the victim port voltage is sqrt(Z0) b and the incident one sqrt(Z0) a1.

Written fresh for si-fem; no code reused (uses `channel` and `tline`).
"""
import numpy as np

from . import channel, tline

PHI_INV_80 = 0.8416212335729143      # standard normal quantile at 0.8
PHI_INV_90 = 1.2815515655446004      # at 0.9


# ---------------------------------------------------------------------------------------------------------------------
# Edge (section 1)
# ---------------------------------------------------------------------------------------------------------------------
def edge_sigma(rise_time, definition="20-80"):
    """Standard deviation of the Gaussian edge with the given rise time ('20-80' or '10-90')."""
    q = {"20-80": PHI_INV_80, "10-90": PHI_INV_90}[definition]
    return rise_time / (2 * q)


def edge_spectrum(f, sigma):
    """E(f) = exp(-2 pi^2 sigma^2 f^2): the Gaussian smoothing of the edge (real, unit DC gain)."""
    return np.exp(-2 * (np.pi * sigma * np.asarray(f, float)) ** 2)


def edge_waveform(t, sigma):
    """The Gaussian-edged unit step (1/2)(1 + erf(t / (sigma sqrt 2)))."""
    from scipy.special import erf
    return 0.5 * (1 + erf(np.asarray(t, float) / (sigma * np.sqrt(2))))


def step_with_edge(H, df, sigma, n_pre, oversample=1):
    """Response to the Gaussian-edged unit step of a transfer function H on the grid f_k = k df (k = 0..K), on the
    time axis t = (arange(2 K os) - n_pre os) dt / os (index 0 is t = -n_pre dt). Returns (t, s).

    oversample = os > 1 zero-pads the spectrum H E to os K bins: the band-limited waveform is the same trigonometric
    interpolant (E(f) is ~0 at the old f_max), evaluated os times more densely. Needed when a level crossing away
    from the edge's inflection point is read by linear interpolation (check 21.4: at dt = 0.28 sigma the 20 % and
    80 % points carry an O(dt^2/sigma) error of ~0.15 ps each)."""
    H = np.asarray(H, complex)
    K = len(H) - 1
    f = np.arange(K + 1) * df
    HE = H * edge_spectrum(f, sigma)
    os_ = int(oversample)
    if os_ > 1:
        HE = np.concatenate([HE, np.zeros(K * (os_ - 1), complex)])
    dt = 1.0 / (2 * K * os_ * df)
    s = channel.step_response(HE, df, n_pre * os_)
    return (np.arange(2 * K * os_) - n_pre * os_) * dt, s


# ---------------------------------------------------------------------------------------------------------------------
# TDR (section 2)
# ---------------------------------------------------------------------------------------------------------------------
def tdr(S11, df, rise_time, z_ref=50.0, definition="20-80", n_pre=None, oversample=1):
    """TDR of a one-port reflection S11 on the grid k df: returns dict(t, rho, Z) with rho the reflected voltage per
    volt of incident step and Z = z_ref (1 + rho)/(1 - rho) the TDR impedance profile (section 2). oversample: see
    `step_with_edge`."""
    S11 = np.asarray(S11, complex)
    sigma = edge_sigma(rise_time, definition)
    dt = 1.0 / (2 * (len(S11) - 1) * df)
    n_pre = int(np.ceil(8 * sigma / dt)) if n_pre is None else n_pre
    t, rho = step_with_edge(S11, df, sigma, n_pre, oversample)
    return dict(t=t, rho=rho, Z=z_ref * (1 + rho) / (1 - rho), sigma=sigma)


def rho_to_z(rho, z_ref=50.0):
    return z_ref * (1 + np.asarray(rho)) / (1 - np.asarray(rho))


def crossing_time(t, y, level, t_start=-np.inf, rising=None):
    """First time >= t_start at which y crosses `level` (linear interpolation between samples). rising: True/False
    restricts to upward/downward crossings; None takes either."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    d = y - level
    k = np.nonzero((t[:-1] >= t_start) & (np.sign(d[:-1]) != np.sign(d[1:])) & (d[:-1] != d[1:]))[0]
    if rising is not None:
        k = k[(d[k + 1] > d[k]) == rising]
    if len(k) == 0:
        return np.nan
    k = k[0]
    return t[k] - d[k] * (t[k + 1] - t[k]) / (d[k + 1] - d[k])


def rise_time_measured(t, y, lo, hi, definition="20-80", t_start=-np.inf):
    """Rise time of an edge from level lo to level hi (e.g. the two plateaus), at the 20/80 or 10/90 % points."""
    p0, p1 = {"20-80": (0.2, 0.8), "10-90": (0.1, 0.9)}[definition]
    up = hi > lo
    t0 = crossing_time(t, y, lo + p0 * (hi - lo), t_start, rising=up)
    t1 = crossing_time(t, y, lo + p1 * (hi - lo), t_start, rising=up)
    return t1 - t0


# ---------------------------------------------------------------------------------------------------------------------
# Mixed mode (section 3)
# ---------------------------------------------------------------------------------------------------------------------
def mixed_mode(S):
    """Named mixed-mode entries of a single-ended 4-port S (..., 4, 4), ports [1 near, 2 near, 3 far, 4 far]."""
    M = tline.to_mixed_mode(S)
    return dict(Sdd11=M[..., 0, 0], Sdd21=M[..., 1, 0], Scd21=M[..., 3, 0], Scd11=M[..., 2, 0],
                Scc21=M[..., 3, 2], Sdc21=M[..., 1, 2], Smm=M)


def uncoupled_pair(Sa, Sb):
    """4-port [near a, near b, far a, far b] of two uncoupled 2-ports Sa, Sb (F, 2, 2) (e.g. a skew section)."""
    F = Sa.shape[0]
    S = np.zeros((F, 4, 4), complex)
    for (i, j), (p, q) in {(0, 0): (0, 0), (0, 1): (0, 2), (1, 0): (2, 0), (1, 1): (2, 2)}.items():
        S[:, p, q] = Sa[:, i, j]
        S[:, p + 1, q + 1] = Sb[:, i, j]
    return S


def through(F):
    """Zero-length 2-port (S11 = 0, S21 = 1) on F frequencies."""
    S = np.zeros((F, 2, 2), complex)
    S[:, 0, 1] = S[:, 1, 0] = 1.0
    return S


# ---------------------------------------------------------------------------------------------------------------------
# Spec lines (section 4)
# ---------------------------------------------------------------------------------------------------------------------
def limit_line(f, points):
    """Piecewise-linear limit (dB) through points [(f0, dB0), (f1, dB1), ...], NaN outside [f0, f_last]."""
    fp, vp = np.array(points, float).T
    f = np.asarray(f, float)
    out = np.interp(f, fp, vp)
    out[(f < fp[0]) | (f > fp[-1])] = np.nan
    return out


def il_budget(f, bit_rate, budget_db, f_stop=None):
    """ILLUSTRATIVE insertion-loss limit (dB, negative): straight line from 0 dB at DC to -budget_db at the NRZ
    Nyquist frequency bit_rate / 2, continued to f_stop (default 1.5 x Nyquist)."""
    fn = bit_rate / 2
    f_stop = 1.5 * fn if f_stop is None else f_stop
    return limit_line(f, [(0.0, 0.0), (f_stop, -budget_db * f_stop / fn)])


# ---------------------------------------------------------------------------------------------------------------------
# Eye mask (section 5)
# ---------------------------------------------------------------------------------------------------------------------
def hexagon_mask(width_ui, flat_ui, height):
    """Counter-clockwise hexagon (t in UI, v in V) centred on (0, 0) (section 5)."""
    w, wf, h = width_ui / 2, flat_ui / 2, height / 2
    return np.array([[-w, 0.0], [-wf, -h], [wf, -h], [w, 0.0], [wf, h], [-wf, h]])


def mask_violations(t_ui, traces, polygon, v_center=0.0, scale=1.0):
    """Number of trace samples strictly inside the convex polygon scaled by `scale` about (0, v_center).
    t_ui: (n_t,) times relative to the sampling instant (UI); traces: (n_traces, n_t) voltages."""
    P = np.asarray(polygon, float) * scale
    x = np.broadcast_to(np.asarray(t_ui, float)[None, :], np.shape(traces)).ravel()
    y = np.asarray(traces, float).ravel() - v_center
    # only samples within the polygon's bounding box can be inside
    sel = (x > P[:, 0].min()) & (x < P[:, 0].max()) & (y > P[:, 1].min()) & (y < P[:, 1].max())
    x, y = x[sel], y[sel]
    inside = np.ones(len(x), bool)
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        inside &= (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0
    return int(inside.sum())


def mask_margin(t_ui, traces, polygon, v_center=0.0, s_max=20.0, n_iter=50):
    """Largest scale s in [0, s_max] with no violation of the scaled mask (bisection): s >= 1 means the mask passes
    with a margin of (s - 1) x 100 %."""
    if mask_violations(t_ui, traces, polygon, v_center, s_max) == 0:
        return s_max
    lo, hi = 0.0, s_max
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if mask_violations(t_ui, traces, polygon, v_center, mid) == 0:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------------------------------------------------
# Crosstalk (section 6)
# ---------------------------------------------------------------------------------------------------------------------
def coupling_coefficients(L, C):
    """(k_L, k_C, Z0, v) of a symmetric pair from 2 x 2 per-unit-length L and Maxwell C (C12 < 0)."""
    L, C = np.asarray(L, float), np.asarray(C, float)
    return L[0, 1] / L[0, 0], -C[0, 1] / C[0, 0], np.sqrt(L[0, 0] / C[0, 0]), 1 / np.sqrt(L[0, 0] * C[0, 0])


def classical_crosstalk(L, C, length):
    """Weak-coupling coefficients: dict(K_b, K_f, T_D, kL, kC, Z0, v) (section 6). FEXT amplitude = K_f l dV/dt."""
    kL, kC, Z0, v = coupling_coefficients(L, C)
    return dict(K_b=(kL + kC) / 4, K_f=-(kL - kC) / (2 * v), T_D=length / v, kL=kL, kC=kC, Z0=Z0, v=v)


def next_fext_closed_form_freq(f, xt, length):
    """NEXT(f), FEXT(f) per volt incident (section 6)."""
    w = 2 * np.pi * np.asarray(f, float)
    return (xt["K_b"] * (1 - np.exp(-2j * w * xt["T_D"])),
            xt["K_f"] * length * 1j * w * np.exp(-1j * w * xt["T_D"]))


def next_fext_closed_form_time(t, xt, length, sigma):
    """NEXT(t), FEXT(t) for a Gaussian-edged unit step on the aggressor (section 6)."""
    t = np.asarray(t, float)
    u = lambda tt: edge_waveform(tt, sigma)                                          # noqa: E731
    du = lambda tt: np.exp(-0.5 * (tt / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))  # noqa: E731
    return xt["K_b"] * (u(t) - u(t - 2 * xt["T_D"])), xt["K_f"] * length * du(t - xt["T_D"])


def crosstalk_time(S, df, sigma, n_pre, aggressor=0, near=1, far=3):
    """Victim near- and far-end voltages per volt of Gaussian-edged step incident on the aggressor, from a 4-port
    S (F, 4, 4) on the grid k df (all ports terminated in their reference). Returns (t, v_near, v_far)."""
    t, vn = step_with_edge(S[:, near, aggressor], df, sigma, n_pre)
    _, vf = step_with_edge(S[:, far, aggressor], df, sigma, n_pre)
    return t, vn, vf
