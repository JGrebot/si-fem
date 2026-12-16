r"""Channel post-processing: from S21(f) to impulse, step and pulse responses, PRBS bit streams and eye diagrams.

Conventions: e^{+j omega t}, so H(f) = integral h(t) e^{-j 2 pi f t} dt and a delay tau is H = e^{-j 2 pi f tau};
SI units (Hz, s, V). "Channel" = the transfer function H(f) = S21(f) between matched (reference) terminations:
with a source of internal impedance Z_ref and a load Z_ref, the load voltage is S21 times the voltage the source
would deliver into a matched load, so S21 is the voltage transfer function the eye diagram needs.

1. Sampling: one frequency grid, one time grid
----------------------------------------------
We use the discrete Fourier transform on a uniform grid f_k = k df, k = 0..K (DC to the Nyquist frequency
f_max = K df). The time grid then has N = 2K samples, step dt = 1/(2 f_max) = 1/(N df), and spans T = 1/df.
Two choices, each with a plain-words reason:

- df sets the time window T = 1/df. The DFT treats the response as periodic with period T: if the impulse
  response (including multiple reflections) has not died out after T, its tail wraps around to t = 0 (time
  aliasing). Rule: T >= several round-trip delays of the channel.
- f_max sets the time resolution dt. The input spectrum (bit stream with finite rise time) must be negligible above
  f_max, else the sampled waveform is aliased; for eye diagrams dt = UI / (samples per UI), so f_max = n_s/(2 UI).

2. From measured or simulated S21 to the uniform grid
-----------------------------------------------------
S21 usually comes on its own grid, from some f_min > 0 to f_data_max (VNA, FEM sweep). `resample`:

- interpolation: linear in the magnitude and in the *unwrapped* phase (both vary slowly; the real and imaginary
  parts of a delayed response oscillate with period 1/tau and interpolate badly). The data step must resolve the
  phase, df_data < 1/(2 tau), or unwrapping fails.
- DC extrapolation: a real impulse response has H(-f) = H(f)^*, so |H| is even and the phase is odd in f. Near DC we
  fit |H| = a + b f^2 through the two lowest points and extrapolate the phase linearly (phase ~ -2 pi f tau_g).
  The phase intercept is a multiple of 2 pi (a constant offset of the unwrap) that we remove; H(0) = a, real.
  For a passive line |H(0)| = 1 - (DC series loss), the even fit gets it to O(f_min^4).
- above f_data_max we know nothing: H = 0 there, with an optional raised-cosine taper over the top fraction of the
  data band. A hard cut is a rectangular window in f: the impulse response is convolved with a sinc, and edges ring
  (Gibbs) with a ~9 % overshoot of whatever is cut; the taper trades a little bandwidth for much less ringing. When
  the channel is a model (the RLGC line), evaluate it on the whole grid instead and no window is needed.

3. Real impulse response: conjugate symmetry and the inverse FFT
----------------------------------------------------------------
On the two-sided grid the DFT of a real sequence satisfies H_{N-k} = H_k^*. We store only k = 0..K and use
numpy's ``irfft``, which builds the negative frequencies as the conjugates (and keeps only the real part of the DC
and Nyquist bins), so the result is real by construction; there is nothing to "take the real part of".

Normalisation. The continuous inverse transform h(t) = integral H(f) e^{j 2 pi f t} df, discretised with the
rectangle (= trapezoid, for a periodic integrand) rule on the grid, is h(t_n) ~ df sum_k H_k e^{j 2 pi k n / N}
= (1/dt) irfft(H)_n. We return the *per-sample* impulse response h_n = irfft(H)_n = dt h(t_n), the one for which a
discrete convolution y_n = sum_m h_m x_{n-m} approximates the continuous one, and H(0) = sum_n h_n. Parseval:
sum_n h_n^2 = (1/N) sum_k |H_k|^2 (two-sided), and sum_n h(t_n)^2 dt = df sum_k |H_k|^2 approximates the energy
integral of |H|^2 over (-f_max, f_max) by the trapezoid rule (check 15), with one catch: the Nyquist bin of a real
sequence is real, so irfft uses Re H_K and the energy df (Im H_K)^2 is lost (check 15.4 found this). It is
harmless when the input is band-limited, as sampling requires anyway (H_K ~ 0).

Causality and delay. The time axis is periodic: index n and n - N are the same instant. A causal channel has
h = 0 for t < 0, but band-limiting (any cut at f_max) makes h ring slightly before t = 0, and a transmitter
filter that is symmetric in time (our Gaussian edge, below) is non-causal by design. We therefore rotate the array
so that it covers t in [-t_pre, T - t_pre): the last n_pre samples (which are the negative times) are moved to the
front. Nothing is discarded; only the labelling of the time axis changes.

4. Step response
----------------
The step response is s(t) = integral_{-inf}^{t} h. Summing samples (cumsum) is a rectangle rule with an O(dt h)
bias (the first sample is at a discontinuity of a causal h). Instead we integrate the trigonometric interpolant
exactly: each harmonic H_k e^{j 2 pi k df t} integrates to H_k e^{j 2 pi k df t}/(j 2 pi k df), and the DC term
to df H_0 t. The constant is fixed so that s = 0 at the start of the window (t = -t_pre, before anything arrived).
What remains is the band-limitation error: for the RC low-pass (h jumps by 1/tau at t = 0), the band-limited step
deviates from 1 - e^{-t/tau} by at most about 1/(2 pi^2 f_max tau) = dt/(pi^2 tau), at t = 0 (convolution of the
kink of s with the sinc kernel); it is first order in dt (check 15).

5. Bit stream, transmitter edge and pulse response
--------------------------------------------------
NRZ signalling: symbol s_k = +A for bit 1, -A for bit 0 (polar, swing 2A), one unit interval UI = 1/bit_rate per
symbol. The transmitted waveform is x(t) = sum_k s_k g(t - k UI), with g a rectangle of width UI smoothed by a
Gaussian of standard deviation sigma (10-90 % rise time t_r = 2 * 1.2816 sigma = 2.563 sigma). The Gaussian makes
the spectrum decay like exp(-2 pi^2 sigma^2 f^2), so the input is band-limited to round-off below f_max when
t_r is a fair fraction of the UI, and the sampled waveform is exact. In frequency:

    G(f) = UI sinc(f UI) e^{-j pi f UI} exp(-2 pi^2 sigma^2 f^2).

The pulse response (response of the channel to one isolated symbol of unit amplitude) is
p(t) = inverse FT of H(f) G(f), sampled as p_n = irfft(H G)_n / dt. By linearity the received waveform is

    y(t) = sum_k s_k p(t - k UI),

computed as a discrete convolution of the symbols (one non-zero sample every n_s = UI/dt samples) with p_n. The
pulse response is used for its whole window (all reflections included).

6. PRBS by linear-feedback shift register
-----------------------------------------
PRBS-n is the output of an n-bit Fibonacci LFSR with a primitive feedback polynomial; it visits all 2^n - 1
non-zero states, so its period is 2^n - 1 and it contains every n-bit pattern except all-zeros. Polynomials
(ITU-T O.150): PRBS7: x^7 + x^6 + 1, i.e. b_k = b_{k-7} XOR b_{k-6}; PRBS15: x^15 + x^14 + 1, b_k = b_{k-15}
XOR b_{k-14}. (PRBS9: x^9 + x^5 + 1, PRBS23: x^23 + x^18 + 1, PRBS31: x^31 + x^28 + 1 are included.) Run-length
statistics per period (a property of maximal-length sequences, check 15): 2^{n-k-2} runs of ones and as many of
zeros of each length k = 1..n-2, one run of n-1 zeros and one run of n ones.

7. Eye diagram and its metrics (worst case over the simulated bits)
-------------------------------------------------------------------
Let m0 be the sample where the pulse response peaks (the main cursor). Bit k is decided around sample
k n_s + m0; we fold the waveform into windows y[k n_s + m0 + o - n_s/2 + j], j = 0..n_s - 1 (one UI), keeping only
bits whose window sees the full pulse response (steady state). The offset o centres the window on the best
sampling phase (found in a first pass with o = 0): a lossy channel's pulse rises fast and decays slowly, so the
best phase lies ahead of the peak, and a window centred on the peak would cut the eye width. The metrics use a
2-UI window centred on the best phase, so that the width is bounded by the eye crossings, not by the window.
At each phase j:

    inner eye opening E(j) = min over bits '1' of y - max over bits '0' of y

(positive: every simulated bit is on the right side of any threshold between the two). Eye height = max_j E(j)
(at the best sampling phase); eye width = (number of contiguous phases with E(j) > h_min) * dt around it, with
h_min = 0 by default (any vertical margin can be asked for). These are "BER-free" values: they are the worst case
of the simulated sequence, not a statistical BER contour; they are only as pessimistic as the bit pattern is rich.

Peak-distortion analysis (PDA). At phase j the cursors are c_i = p[m0 - n_s/2 + j + i n_s] (i in Z, c_0 the main
cursor). A '1' gives y = A c_0 + sum_{i != 0} s_{k-i} c_i >= A (c_0 - sum_{i!=0} |c_i|), with equality for the
worst neighbouring pattern s_{k-i} = -A sign(c_i); likewise for '0'. So the worst-case eye over *all* bit sequences
is E_pda(j) = 2A (c_0 - sum_{i != 0} |c_i|). Any simulated sequence is one of those sequences, hence
E_sim(j) >= E_pda(j) at every phase, exactly (same pulse response): a sanity relation checked in check 15. PRBS
reaches the PDA bound only if it contains the worst pattern for the cursors that matter.

Written fresh for si-fem; no code reused.
"""
import numpy as np
from scipy.special import erf

TWO_PI = 2 * np.pi

PRBS_TAPS = {7: (7, 6), 9: (9, 5), 15: (15, 14), 23: (23, 18), 31: (31, 28)}


# ---------------------------------------------------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------------------------------------------------
def grid(f_max, df):
    """Uniform grid f_k = k df, k = 0..K with K = round(f_max/df). Returns f (K+1,), dt, N = 2K."""
    K = int(round(f_max / df))
    return np.arange(K + 1) * df, 1.0 / (2 * K * df), 2 * K


def bit_grid(bit_rate, samples_per_ui, t_window):
    """Grid for eye diagrams: dt = UI/n_s exactly, N = n_s * (UIs in the window). Returns f, dt, N."""
    ui = 1.0 / bit_rate
    n_ui = int(np.ceil(t_window / ui))
    N = samples_per_ui * n_ui
    if N % 2:
        N += samples_per_ui
    dt = ui / samples_per_ui
    df = 1.0 / (N * dt)
    return np.arange(N // 2 + 1) * df, dt, N


# ---------------------------------------------------------------------------------------------------------------------
# Data on its own grid -> uniform grid (section 2)
# ---------------------------------------------------------------------------------------------------------------------
def raised_cosine_taper(f, f_stop, fraction=0.1):
    """1 below f_stop (1 - fraction), cos^2 roll-off to 0 at f_stop, 0 above."""
    f = np.asarray(f, float)
    f_pass = f_stop * (1 - fraction)
    w = np.where(f <= f_pass, 1.0, 0.0)
    band = (f > f_pass) & (f < f_stop)
    if fraction > 0:
        w[band] = np.cos(0.5 * np.pi * (f[band] - f_pass) / (f_stop - f_pass)) ** 2
    return w


def resample(f_data, H_data, f, taper=0.1):
    """H on the uniform grid f (starting at 0) from data (f_data increasing, f_data[0] > 0 allowed): linear
    interpolation of |H| and unwrapped phase, even/odd DC extrapolation, zero above f_data[-1] with a raised-cosine
    taper over the top `taper` fraction of the data band (0: hard cut)."""
    f_data, H_data = np.asarray(f_data, float), np.asarray(H_data, complex)
    mag, ph = np.abs(H_data), np.unwrap(np.angle(H_data))
    if f_data[0] > 0:
        f1, f2 = f_data[0], f_data[1]
        b = (mag[1] - mag[0]) / (f2 ** 2 - f1 ** 2)          # |H| = a + b f^2 (even)
        a = mag[0] - b * f1 ** 2
        ph0 = ph[0] - f1 * (ph[1] - ph[0]) / (f2 - f1)       # linear (odd) phase
        n_turns = np.round(ph0 / TWO_PI)
        ph = ph - TWO_PI * n_turns
        ph0 -= TWO_PI * n_turns
        sign = 1.0 if np.cos(ph0) >= 0 else -1.0             # an inverting channel has phase pi at DC
        ph = ph - (0.0 if sign > 0 else np.pi)
        f_data = np.concatenate([[0.0], f_data])
        mag = np.concatenate([[a], mag])
        ph = np.concatenate([[0.0], ph])
    else:
        sign = 1.0
    H = sign * np.interp(f, f_data, mag) * np.exp(1j * np.interp(f, f_data, ph))
    H[f > f_data[-1]] = 0.0
    if taper > 0:
        H *= raised_cosine_taper(f, f_data[-1], taper)
    H[0] = H[0].real
    return H


# ---------------------------------------------------------------------------------------------------------------------
# Time responses (sections 3-5)
# ---------------------------------------------------------------------------------------------------------------------
def _time_axis(N, dt, n_pre):
    return (np.arange(N) - n_pre) * dt


def impulse_response(H, n_pre=0):
    """Per-sample impulse response h_n = dt h(t_n) from H on k = 0..K (N = 2K), rotated so that index 0 is
    t = -n_pre dt. Returns h (N,). Time axis: (arange(N) - n_pre) * dt."""
    H = np.asarray(H, complex)
    h = np.fft.irfft(H, n=2 * (len(H) - 1))
    return np.roll(h, n_pre)


def step_response(H, df, n_pre=0):
    """Step response on the rotated time axis, by exact integration of the trigonometric interpolant (section 4)."""
    H = np.asarray(H, complex)
    K = len(H) - 1
    N = 2 * K
    dt = 1.0 / (N * df)
    k = np.arange(K + 1)
    X = np.zeros(K + 1, complex)
    X[1:K] = H[1:K] / (1j * TWO_PI * k[1:K] * df)          # the Nyquist cosine integrates to sin(pi n) = 0
    periodic = np.roll(np.fft.irfft(X, n=N) / dt, n_pre)
    S = df * H[0].real * _time_axis(N, dt, n_pre) + periodic
    return S - S[0]


def gaussian_sigma(rise_time):
    """Standard deviation of the Gaussian edge with the given 10-90 % rise time (t_r = 2.563 sigma)."""
    return rise_time / (2 * 1.2815515655446004)


def symbol_spectrum(f, ui, rise_time):
    """G(f) of one transmitted symbol of unit amplitude: rectangle [0, UI] smoothed by a centred Gaussian."""
    f = np.asarray(f, float)
    s = gaussian_sigma(rise_time)
    return ui * np.sinc(f * ui) * np.exp(-1j * np.pi * f * ui) * np.exp(-2 * (np.pi * s * f) ** 2)


def symbol_waveform(t, ui, rise_time):
    """Exact time-domain transmitted symbol g(t) (unit amplitude), the inverse transform of `symbol_spectrum`."""
    s = gaussian_sigma(rise_time) * np.sqrt(2)
    return 0.5 * (erf(t / s) - erf((t - ui) / s))


def pulse_response(H, dt, ui, rise_time, n_pre):
    """Sampled pulse response p_n = p(t_n) (unit symbol amplitude) of a channel H on the grid k = 0..K, on the rotated
    time axis (index 0 at t = -n_pre dt)."""
    H = np.asarray(H, complex)
    N = 2 * (len(H) - 1)
    f = np.arange(len(H)) / (N * dt)
    return np.roll(np.fft.irfft(H * symbol_spectrum(f, ui, rise_time), n=N) / dt, n_pre)


# ---------------------------------------------------------------------------------------------------------------------
# PRBS (section 6)
# ---------------------------------------------------------------------------------------------------------------------
def prbs(order, n_bits=None, seed=None):
    """PRBS-`order` bits (0/1, uint8) from a Fibonacci LFSR: b_k = b_{k-n} XOR b_{k-m} for the taps (n, m) of
    PRBS_TAPS (polynomial x^n + x^m + 1). seed: the first n bits (default all ones). n_bits default: one period."""
    n, m = PRBS_TAPS[order]
    period = 2 ** n - 1
    n_bits = period if n_bits is None else n_bits
    b = np.empty(max(n_bits, n), np.uint8)
    b[:n] = 1 if seed is None else np.asarray(seed, np.uint8)
    if not b[:n].any():
        raise ValueError("the all-zero state is a fixed point of the LFSR")
    for k in range(n, len(b)):
        b[k] = b[k - n] ^ b[k - m]
    return b[:n_bits]


def run_lengths(bits, cyclic=True):
    """Lengths of the runs of equal bits, as two dicts {length: count} for ones and zeros. cyclic: treat the
    sequence as one period of a periodic sequence (a run may wrap around)."""
    b = np.asarray(bits, np.int8)
    if cyclic:
        k = np.argmax(b != b[0])                            # rotate to start at a run boundary
        if b[k] == b[0]:
            return ({len(b): 1}, {}) if b[0] else ({}, {len(b): 1})
        b = np.roll(b, -k)
    edges = np.flatnonzero(np.diff(b)) + 1
    starts = np.concatenate([[0], edges])
    lens = np.diff(np.concatenate([starts, [len(b)]]))
    out = ({}, {})
    for s, L in zip(starts, lens):
        d = out[0] if b[s] else out[1]
        d[int(L)] = d.get(int(L), 0) + 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Waveform, eye, PDA (sections 5, 7)
# ---------------------------------------------------------------------------------------------------------------------
def symbols_from_bits(bits, amplitude=0.5):
    """Polar NRZ symbols: +A for 1, -A for 0 (swing 2A)."""
    return amplitude * (2.0 * np.asarray(bits, float) - 1.0)


def waveform(symbols, p, samples_per_ui):
    """y_i = sum_k s_k p_{i - k n_s} (full linear convolution, length len(symbols) n_s + len(p) - 1). Sample i of y is
    at time i dt + (time of p_0), i.e. t = i dt - n_pre dt with bit 0 starting at t = 0."""
    from scipy.signal import fftconvolve
    up = np.zeros(len(symbols) * samples_per_ui)
    up[::samples_per_ui] = symbols
    return fftconvolve(up, p)


def fold_eye(y, symbols, p, samples_per_ui, offset=0, width=1):
    """Eye traces (n_bits_steady, width * n_s): window of `width` UIs centred `offset` samples after the main cursor,
    and the symbols they belong to. Only bits whose window sees the whole pulse response (steady state) are kept."""
    ns = samples_per_ui
    m0 = int(np.argmax(p))
    Lp = int(np.ceil(len(p) / ns)) + width
    k = np.arange(Lp, len(symbols) - Lp)
    idx = (k * ns + m0 + offset - (width * ns) // 2)[:, None] + np.arange(width * ns)[None, :]
    return y[idx], np.asarray(symbols)[k], m0


def eye_opening(traces, syms):
    """Inner eye opening per phase: min over '1' bits minus max over '0' bits."""
    return traces[syms > 0].min(axis=0) - traces[syms < 0].max(axis=0)


def eye_metrics(opening, dt, h_min=0.0, center=None):
    """Eye height = opening at the centre phase (default: the maximum); eye width = dt * (contiguous phases around it
    with opening > h_min). Returns dict(height, width, best_phase)."""
    j0 = int(np.argmax(opening)) if center is None else center
    ok = opening > h_min
    if not ok[j0]:
        return dict(height=float(opening[j0]), width=0.0, best_phase=j0)
    lo, hi = j0, j0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    return dict(height=float(opening[j0]), width=(hi - lo + 1) * dt, best_phase=j0)


def peak_distortion_eye(p, samples_per_ui, amplitude=0.5, offset=0, width=1):
    """Worst-case eye opening per phase over all bit sequences: 2A (c_0 - sum_{i != 0} |c_i|) (section 7), on the
    same phases as `fold_eye(..., offset, width)`; as there, every phase is attributed to the bit of the window (far
    from the centre its "main" cursor is small and the opening very negative, as in the folded eye)."""
    ns = samples_per_ui
    m0 = int(np.argmax(p))
    out = np.empty(width * ns)
    for j in range(width * ns):
        i0 = m0 + offset - (width * ns) // 2 + j
        if i0 < 0:
            raise ValueError("pulse peak too close to the start of the window: increase n_pre")
        c = p[i0 % ns::ns]                                   # all cursors at this phase
        main = c[i0 // ns]
        out[j] = 2 * amplitude * (main - (np.abs(c).sum() - abs(main)))
    return out


def simulate_eye(H, bit_rate, rise_time, bits, samples_per_ui, n_pre, amplitude=0.5, dt=None):
    """Convenience: pulse response, waveform, folded eye, metrics and PDA for a channel H on a `bit_grid` grid.
    Returns a dict with t_p, p, y, traces, syms, opening, metrics, pda."""
    ui = 1.0 / bit_rate
    dt = ui / samples_per_ui if dt is None else dt
    p = pulse_response(H, dt, ui, rise_time, n_pre)
    s = symbols_from_bits(bits, amplitude)
    y = waveform(s, p, samples_per_ui)
    ns = samples_per_ui
    # pass 1: window centred on the main cursor, to find the best phase; pass 2: window centred on it, so that the
    # eye width is not cut by the window edge (the best phase of a lossy channel is ahead of the pulse peak).
    traces, syms, m0 = fold_eye(y, s, p, ns)
    offset = int(np.argmax(eye_opening(traces, syms))) - ns // 2
    traces, syms, m0 = fold_eye(y, s, p, ns, offset, width=2)
    opening = eye_opening(traces, syms)
    pda = peak_distortion_eye(p, ns, amplitude, offset, width=2)
    return dict(t_p=_time_axis(len(p), dt, n_pre), p=p, y=y, traces=traces, syms=syms, m0=m0, offset=offset,
                opening=opening, metrics=eye_metrics(opening, dt, center=ns), pda=pda,
                pda_metrics=eye_metrics(pda, dt, center=ns), dt=dt, symbols=s)


# ---------------------------------------------------------------------------------------------------------------------
# Demonstration: FR-4 microstrip channel (python -m sifem.channel)
# ---------------------------------------------------------------------------------------------------------------------
def demo_fr4_microstrip(fig_dir="figures", out_dir="out"):
    """FR-4 microstrip, lengths 5/10/20 cm, 16 and 32 Gb/s: insertion loss, pulse responses, eye diagrams.

    Cross-section: strip w = 0.38 mm (zero thickness in the static solve), h = 0.2 mm, eps_r = 4.4, tan d = 0.02 at
    1 GHz, copper 5.8e7 S/m with t = 18 um used only in the PLACEHOLDER conductor impedance. C, C0, L from
    rlgc_static (grounded box 50 h). Dielectric: Djordjevic-Sarkar (causal), compared with constant tan d."""
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt

    from . import mesh2d, rlgc_static, tline

    fig_dir, out_dir = Path(fig_dir), Path(out_dir)
    fig_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    W, HS, EPS, TAND, SIGMA, T_CU = 0.38e-3, 0.2e-3, 4.4, 0.02, 5.8e7, 18e-6
    mesh = mesh2d.microstrip(W, HS, box=(50 * HS, 50 * HS), refine=0.5)
    st = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS}, ["strip1"], ["ground", "walls"], 1e9,
                                 tan_d={"substrate": TAND})
    print(f"static solve: C = {st.C[0, 0]:.4e} F/m, L = {st.L[0, 0]:.4e} H/m, Z0 = {st.Z0:.3f} Ohm, "
          f"eps_eff = {st.eps_eff:.4f}, G(1 GHz) = {st.G[0, 0]:.4e} S/m")
    zint = lambda f: tline.skin_impedance_placeholder(np.maximum(f, 1.0), SIGMA, W, T_CU)   # noqa: E731
    lengths = [0.05, 0.10, 0.20]
    Z50 = 50.0
    f_floor = 1e3            # the line model is evaluated at max(f, 1 kHz): at f = 0, Y = 0 and Zc is infinite

    def S_line(f, length, dielectric="djordjevic-sarkar"):
        fe = np.maximum(f, f_floor)
        Z, Y = tline.microstrip_zy(fe, st, EPS, TAND, dielectric=dielectric, z_int=zint)
        return tline.line_s(Z, Y, length, Z50)

    Zm, Ym = tline.microstrip_zy(np.array([1e9]), st, EPS, TAND, z_int=zint)
    print(f"filling-factor model at 1 GHz: G = {Ym[0, 0, 0].real:.4e} S/m (static solve {st.G[0, 0]:.4e})")
    summary = {"Z0_static": st.Z0, "eps_eff": st.eps_eff}

    # Insertion loss
    fp = np.linspace(10e6, 50e9, 1000)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for L_, c in zip(lengths, ["C0", "C1", "C2"]):
        S = S_line(fp, L_)
        Sc = S_line(fp, L_, "constant")
        ax[0].plot(fp / 1e9, 20 * np.log10(np.abs(S[:, 1, 0])), c, label=f"{L_ * 100:g} cm, Djordjevic-Sarkar")
        ax[0].plot(fp / 1e9, 20 * np.log10(np.abs(Sc[:, 1, 0])), c + "--", lw=1, label=f"{L_ * 100:g} cm, const. tan d")
        ax[1].plot(fp / 1e9, 20 * np.log10(np.abs(S[:, 0, 0])), c, label=f"{L_ * 100:g} cm")
        for fq in (8e9, 16e9):
            k = np.argmin(abs(fp - fq))
            summary[f"IL_{L_ * 100:g}cm_{fq / 1e9:g}GHz_dB"] = float(-20 * np.log10(abs(S[k, 1, 0])))
    for fq in (8, 16):
        ax[0].axvline(fq, color="0.7", lw=0.8)
    ax[0].set(xlabel="f (GHz)", ylabel="|S21| (dB)", title="FR-4 microstrip insertion loss (50 Ohm ports)")
    ax[1].set(xlabel="f (GHz)", ylabel="|S11| (dB)", title="Return loss (line Z0 vs 50 Ohm)")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Conductor loss: PLACEHOLDER R_dc sqrt(1 + j f/f_d) (strip only), until the eddy-current R(f)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "m4_tline_insertion_loss.png", dpi=150)
    plt.close(fig)

    # Pulse responses and eyes
    ns, t_win, n_pre = 64, 20e-9, None
    bits = np.tile(prbs(15), 1)
    res = {}
    for rate in (16e9, 32e9):
        ui = 1 / rate
        f, dt, N = bit_grid(rate, ns, t_win)
        n_pre = 4 * ns                                        # 4 UI of "negative time"
        bits_run = np.concatenate([bits[-int(np.ceil(N / ns)):], bits, bits[:int(np.ceil(N / ns))]])
        for L_ in lengths:
            H = S_line(f, L_)[:, 1, 0]
            r = simulate_eye(H, rate, 0.3 * ui, bits_run, ns, n_pre)
            res[(rate, L_)] = r
            summary[f"eye_{rate / 1e9:g}G_{L_ * 100:g}cm"] = dict(
                height=r["metrics"]["height"], width_ui=r["metrics"]["width"] / ui,
                pda_height=r["pda_metrics"]["height"], pda_width_ui=r["pda_metrics"]["width"] / ui)
            print(f"{rate / 1e9:g} Gb/s, {L_ * 100:g} cm: eye height {r['metrics']['height']:.4f} V "
                  f"(swing 1 V), width {r['metrics']['width'] / ui:.3f} UI; PDA worst case "
                  f"{r['pda_metrics']['height']:.4f} V, {r['pda_metrics']['width'] / ui:.3f} UI")

    # causality: impulse response before t = 0, causal vs constant tan d (10 cm, 32 Gb/s grid)
    f, dt, N = bit_grid(32e9, ns, t_win)
    n_pre_c = N // 4
    caus = {}
    for diel in ("djordjevic-sarkar", "constant"):
        H = S_line(f, 0.10, diel)[:, 1, 0]
        h = impulse_response(H, n_pre_c)
        t = _time_axis(N, dt, n_pre_c)
        caus[diel] = (t, h / dt)
        summary[f"precursor_energy_fraction_{diel}"] = float(np.sum(h[t < 0] ** 2) / np.sum(h ** 2))
    print("energy fraction of the 10 cm impulse response at t < 0: DS "
          f"{summary['precursor_energy_fraction_djordjevic-sarkar']:.2e}, constant tan d "
          f"{summary['precursor_energy_fraction_constant']:.2e}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for k, rate in enumerate((16e9, 32e9)):
        ui = 1 / rate
        for L_, c in zip(lengths, ["C0", "C1", "C2"]):
            r = res[(rate, L_)]
            ax[k].plot(r["t_p"] / ui, r["p"], c, label=f"{L_ * 100:g} cm")
        ax[k].set(xlim=(-2, 60 if rate == 32e9 else 32), xlabel="t (UI)", ylabel="p(t) (V per 1 V symbol)",
                  title=f"Pulse response, {rate / 1e9:g} Gb/s, t_r = 0.3 UI")
        ax[k].legend()
        ax[k].grid(alpha=0.3)
    for diel, c in (("djordjevic-sarkar", "C0"), ("constant", "C3")):
        t, h = caus[diel]
        ax[2].plot(t * 1e9, h / np.abs(h).max(), c, label=diel)
    ax[2].set(xlim=(-0.3, 1.2), xlabel="t (ns)", ylabel="h(t) / max", title="10 cm impulse response: causality")
    ax[2].set_yscale("symlog", linthresh=1e-4)
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].legend()
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "m4_eye_pulse_response.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), sharey=True)
    for i, rate in enumerate((16e9, 32e9)):
        ui = 1 / rate
        for j, L_ in enumerate(lengths):
            r = res[(rate, L_)]
            two = r["traces"]                                 # 2 UI around the best phase
            tt = (np.arange(two.shape[1]) - ns) / ns
            sel = slice(0, min(len(two), 3000))
            ax[i, j].plot(tt, two[sel].T, color="C0", alpha=0.03, lw=0.5)
            m = r["metrics"]
            ax[i, j].set_title(f"{rate / 1e9:g} Gb/s, {L_ * 100:g} cm: EH {m['height'] * 1e3:.0f} mV, "
                               f"EW {m['width'] / ui:.2f} UI", fontsize=9)
            ax[i, j].set_xlabel("t - t_sample (UI)")
            ax[i, j].grid(alpha=0.3)
        ax[i, 0].set_ylabel("received voltage (V), swing 1 V")
    fig.suptitle("PRBS15 eye diagrams through the FR-4 microstrip (Djordjevic-Sarkar dielectric, placeholder R(f)), "
                 "no equalisation", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "m4_eye_diagrams.png", dpi=130)
    plt.close(fig)
    (out_dir / "m4_channel_demo.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    demo_fr4_microstrip()
