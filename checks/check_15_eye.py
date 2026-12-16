"""Check 15: channel post-processing (sifem/channel.py): PRBS, IFFT normalisation, step response, eye, PDA.

Targets fixed before the first run, from the estimates given here (and derived in the channel.py docstring):
  15.1  PRBS7 and PRBS15 (x^7+x^6+1, x^15+x^14+1): smallest period 127 and 32767 (checked over every divisor)  exact
  15.2  run-length statistics per period: 2^(n-k-2) runs of ones and of zeros of each length k = 1..n-2, one run of
        n-1 zeros, one run of n ones; 2^(n-1) ones per period                                                   exact
  15.3  discrete Parseval: sum h_n^2 = (1/N) sum_k |H_k|^2 (two-sided) for a random spectrum                  < 1e-12 rel
  15.4  continuous energy of the RC low-pass H = 1/(1 + j w tau): sum h(t_n)^2 dt against the exact band-limited
        energy (1/(pi tau)) atan(2 pi f_max tau). The sum is the trapezoid rule of a smooth integrand whose
        Euler-Maclaurin endpoint terms are ~3e-11 here                                                        < 1e-8 rel
        First run: FAIL, rel. error 4.069e-7. Diagnosis: a real sequence has a real Nyquist bin, so irfft keeps
        only Re H_K and the discrete energy lacks df (Im H_K)^2 = 4.069e-7 E (computed by hand: identical). The
        reference was wrong, not the code: it now subtracts that term (target unchanged); the uncorrected
        comparison is still printed. With a band-limited input (the eye pipeline) H_K ~ 0 and the term vanishes.
  15.5  RC step response 1 - exp(-t/tau) from the exact S21 on the grid, dt/tau = 0.02 and 0.01 (tau = 50 ps).
        Expected error = band-limitation, max ~ dt/(pi^2 tau) = 2.0e-3 at t = 0 (dt/tau = 0.02):
        max abs error < 3e-3; error at t = 0 equal to dt/(pi^2 tau) within 10 %; observed order 1 +- 0.1
  15.6  the same through the full data pipeline: S21 given from 100 MHz to 500 GHz in 100 MHz steps, interpolated
        to the 50 MHz grid with DC extrapolation (interpolation adds <~ 5e-4)                                   < 4e-3
  15.7  ideal delay H = exp(-j w tau_d), tau_d = 1.2345 ns (not a multiple of dt), 16 Gb/s, PRBS7, Gaussian edges
        t_r = 0.3 UI: received waveform equals the delayed transmitted waveform (spectrum < 1e-30 at f_max, so only
        round-off remains): max error < 1e-9 V (swing 1 V); eye height = swing within 1e-3 (the Gaussian edge tails
        at +-0.5 UI are ~1e-5); eye width >= 1 UI - dt (phase-grid resolution)
  15.8  lossy FR-4-like line (10 cm, Djordjevic-Sarkar dielectric, placeholder skin impedance), 16 Gb/s: the PRBS7
        and PRBS15 simulated eye openings are >= the peak-distortion worst case at every phase (exact
        relation, same pulse response): min over phases of (E_sim - E_pda) >= -1e-12

Run: MEM=2000M sh tools/remote.sh python checks/check_15_eye.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C_LIGHT

from sifem import channel, tline

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 15.{key}  {quantity}  value={value:.4g}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS.setdefault(f"15.{key}", []).append(dict(quantity=quantity, value=float(value), reference=str(reference),
                                                    error=float(error), target=str(target), status=status))
    if not ok:
        FAILED.append(key)


def divisors(n):
    return [d for d in range(1, n) if n % d == 0]


# 15.1, 15.2 PRBS
for n in (7, 15):
    P = 2 ** n - 1
    b = channel.prbs(n, 3 * P)
    periodic = np.array_equal(b[P:], b[:-P])
    smaller = [d for d in divisors(P) if np.array_equal(b[d:], b[:-d])]
    found = P if periodic and not smaller else (min(smaller) if smaller else -1)
    check(1, f"PRBS{n} smallest period", found, P, abs(found - P), "exact", found == P)
    ones, zeros = channel.run_lengths(b[:P])
    exp_ones = {k: 2 ** (n - k - 2) for k in range(1, n - 1)}
    exp_zeros = dict(exp_ones)
    exp_ones[n] = 1
    exp_zeros[n - 1] = 1
    keys = set(ones) | set(zeros) | set(exp_ones) | set(exp_zeros)
    mism = sum(abs(ones.get(k, 0) - exp_ones.get(k, 0)) + abs(zeros.get(k, 0) - exp_zeros.get(k, 0)) for k in keys)
    check(2, f"PRBS{n} run-length table mismatches", mism, 0, mism, "exact", mism == 0)
    n1 = int(b[:P].sum())
    check(2, f"PRBS{n} ones per period", n1, 2 ** (n - 1), abs(n1 - 2 ** (n - 1)), "exact", n1 == 2 ** (n - 1))
print(f"         (PRBS7 first 16 bits from all-ones seed: {''.join(map(str, channel.prbs(7, 16)))})")

# 15.3 discrete Parseval
rng = np.random.default_rng(1)
K = 4096
H = rng.normal(size=K + 1) + 1j * rng.normal(size=K + 1)
H[0], H[-1] = H[0].real, H[-1].real
h = channel.impulse_response(H, n_pre=100)
lhs = np.sum(h ** 2)
rhs = (abs(H[0]) ** 2 + 2 * np.sum(np.abs(H[1:-1]) ** 2) + abs(H[-1]) ** 2) / (2 * K)
e = abs(lhs - rhs) / rhs
check(3, "sum h_n^2 vs (1/N) sum |H_k|^2", lhs, f"{rhs:.6g}", e, 1e-12, e < 1e-12)

# 15.4 RC energy
tau = 50e-12


def rc(f):
    return 1.0 / (1 + 2j * np.pi * f * tau)


f, dt, N = channel.grid(500e9, 100e6)
h = channel.impulse_response(rc(f), n_pre=N // 4)
E_num = np.sum(h ** 2) / dt
E_band = np.arctan(2 * np.pi * f[-1] * tau) / (np.pi * tau)
E_nyq = f[1] * rc(f[-1]).imag ** 2                    # energy of Im H at Nyquist, dropped by irfft
print(f"         (uncorrected reference: rel. error {abs(E_num - E_band) / E_band:.4e}; "
      f"df (Im H_K)^2 / E = {E_nyq / E_band:.4e})")
E_ref = E_band - E_nyq
e = abs(E_num - E_ref) / E_ref
check(4, "RC energy sum h(t_n)^2 dt (1/s), ref minus Nyquist Im", E_num, f"{E_ref:.10g}", e, 1e-8, e < 1e-8)

# 15.5 RC step response on the exact grid
errs, step_data = [], {}
for ratio in (0.02, 0.01):
    f, dt, N = channel.grid(1 / (2 * ratio * tau), 100e6)
    n_pre = N // 4
    s = channel.step_response(rc(f), f[1], n_pre)
    t = (np.arange(N) - n_pre) * dt
    s_ex = np.where(t >= 0, 1 - np.exp(-np.maximum(t, 0) / tau), 0.0)
    err = np.abs(s - s_ex)
    errs.append(err.max())
    step_data[ratio] = (t, s, s_ex)
    if ratio == 0.02:
        check(5, "RC step max|s - (1-exp(-t/tau))| (dt/tau=0.02)", err.max(), "0", err.max(), 3e-3, err.max() < 3e-3)
        pred = dt / (np.pi ** 2 * tau)
        e0 = s[n_pre] - s_ex[n_pre]
        rel0 = abs(e0 / pred - 1)
        check(5, "RC step error at t=0 / (dt/(pi^2 tau)) - 1", rel0, f"pred {pred:.4e}, got {e0:.4e}", rel0, 0.1,
              rel0 < 0.1)
order = np.log2(errs[0] / errs[1])
check(5, "RC step observed order in dt", order, 1, abs(order - 1), 0.1, abs(order - 1) < 0.1)

# 15.6 full pipeline from coarse data starting at 100 MHz
f, dt, N = channel.grid(500e9, 50e6)
n_pre = N // 4
fd = np.arange(1, 5001) * 100e6
Hp = channel.resample(fd, rc(fd), f, taper=0.0)
s = channel.step_response(Hp, f[1], n_pre)
t = (np.arange(N) - n_pre) * dt
s_ex = np.where(t >= 0, 1 - np.exp(-np.maximum(t, 0) / tau), 0.0)
ep = np.abs(s - s_ex).max()
eH = np.abs(Hp - rc(f)).max()
check(6, "RC step via resample (data from 100 MHz)", ep, "0", ep, 4e-3, ep < 4e-3)
print(f"         (resampled vs exact H on the grid: max |dH| = {eH:.2e}; DC value {Hp[0].real:.8f})")

# 15.7 ideal delay
rate, ns, tau_d = 16e9, 32, 1.2345e-9
ui = 1 / rate
tr = 0.3 * ui
f, dt, N = channel.bit_grid(rate, ns, 5e-9)
n_pre = 2 * ns
Hd = np.exp(-2j * np.pi * f * tau_d)
bits = np.tile(channel.prbs(7), 5)
r = channel.simulate_eye(Hd, rate, tr, bits, ns, n_pre)
y = r["y"]
sym = channel.symbols_from_bits(bits)
t_y = (np.arange(len(y)) - n_pre) * dt
y_ex = np.zeros_like(y)
half = int(np.ceil((ui + 10 * channel.gaussian_sigma(tr)) / dt)) + 2
for k, sk in enumerate(sym):
    i0 = int(round((k * ui + tau_d) / dt)) + n_pre
    sl = slice(max(i0 - half, 0), min(i0 + 2 * half, len(y)))
    y_ex[sl] += sk * channel.symbol_waveform(t_y[sl] - k * ui - tau_d, ui, tr)
Lp = int(np.ceil(N / ns))
steady = slice(Lp * ns, (len(bits) - Lp) * ns)
ew = np.abs(y[steady] - y_ex[steady]).max()
check(7, "ideal delay max|y - x(t - tau_d)| (V)", ew, "0", ew, 1e-9, ew < 1e-9)
eh = r["metrics"]["height"]
check(7, "ideal delay eye height (V)", eh, 1.0, abs(eh - 1), 1e-3, abs(eh - 1) < 1e-3)
wd = r["metrics"]["width"] / ui
check(7, "ideal delay eye width (UI)", wd, 1.0, 1 - wd, "1 UI - dt", wd >= 1 - 1 / ns - 1e-12)
delay_eye = r

# 15.8 PDA <= simulated eye, lossy line
eps_eff, Z0, EPS, TAND = 3.3, 50.0, 4.4, 0.02
C = np.sqrt(eps_eff) / (C_LIGHT * Z0)
C0 = C / eps_eff
st = SimpleNamespace(C=np.array([[C]]), C0=np.array([[C0]]), L=np.array([[1 / (C_LIGHT ** 2 * C0)]]), freq=1e9)
zint = lambda fr: tline.skin_impedance_placeholder(np.maximum(fr, 1.0), 5.8e7, 0.38e-3, 18e-6)  # noqa: E731
f, dt, N = channel.bit_grid(rate, ns, 10e-9)
Z, Y = tline.microstrip_zy(np.maximum(f, 1e3), st, EPS, TAND, z_int=zint)
H = tline.line_s(Z, Y, 0.10, 50.0)[:, 1, 0]
pda_res = {}
for n in (7, 15):
    Lp = int(np.ceil(N / ns))
    b = channel.prbs(n)
    reps = int(np.ceil(2 * Lp / len(b))) + 1
    bits = np.tile(b, reps + 1)
    r = channel.simulate_eye(H, rate, tr, bits, ns, 2 * ns)
    gap = (r["opening"] - r["pda"]).min()
    pda_res[n] = r
    check(8, f"PRBS{n}: min_phase(E_sim - E_pda) (V)", gap, ">= 0", max(-gap, 0), ">= -1e-12", gap >= -1e-12)
    print(f"         (PRBS{n}: eye height sim {r['metrics']['height']:.5f} V, PDA {r['pda_metrics']['height']:.5f} V; "
          f"width sim {r['metrics']['width'] / ui:.3f} UI, PDA {r['pda_metrics']['width'] / ui:.3f} UI; "
          f"|S21(8 GHz)| = {abs(H[np.argmin(abs(f - 8e9))]):.3f})")

# Figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
t, s, s_ex = step_data[0.02]
m = (t > -0.1e-9) & (t < 0.4e-9)
ax[0].plot(t[m] * 1e12, s[m], "C0", lw=2.5, alpha=0.6, label="from S21 (IFFT, dt/tau = 0.02)")
ax[0].plot(t[m] * 1e12, s_ex[m], "k--", lw=1, label="1 - exp(-t/tau)")
ax2 = ax[0].twinx()
ax2.plot(t[m] * 1e12, (s - s_ex)[m] * 1e3, "C3", lw=0.8)
ax2.set_ylabel("error (1e-3)", color="C3")
ax[0].set(xlabel="t (ps)", ylabel="step response", title="RC low-pass, tau = 50 ps")
ax[0].legend(loc="center right", fontsize=8)
two = delay_eye["traces"]
ax[1].plot((np.arange(two.shape[1]) - ns) / ns, two.T, color="C0", alpha=0.1, lw=0.6)
ax[1].set(xlabel="t - t_sample (UI)", ylabel="V", title="Ideal delay, 16 Gb/s, t_r = 0.3 UI: eye fully open")
ph = (np.arange(2 * ns) - ns) / ns              # relative to the best phase of each run
for n, c in ((7, "C0"), (15, "C1")):
    ax[2].plot(ph, pda_res[n]["opening"], c, label=f"simulated PRBS{n}")
ax[2].plot(ph, pda_res[7]["pda"], "k--", label="peak distortion (worst case)")
ax[2].set(xlabel="sampling phase (UI from the best phase)", ylabel="inner eye opening (V)",
          title="10 cm lossy line, 16 Gb/s: E_sim >= E_pda")
ax[2].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "m4_eye_check.png", dpi=150)

(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "out" / "check_15.json").write_text(json.dumps(RESULTS, indent=1))
n_lines = sum(len(v) for v in RESULTS.values())
print(f"check 15: all {n_lines} lines PASS" if not FAILED else f"check 15: FAILED sub-checks {sorted(set(FAILED))}")
sys.exit(1 if FAILED else 0)
