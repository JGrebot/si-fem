"""Chapter 1: an FR-4 microstrip channel seen in frequency and in time (qualitative overview; details in Chapter 9).

Line: the 50 Ohm FR-4 microstrip of ch02_common (h = 0.5 mm, w = 0.918 mm, t = 35 um, eps_eff 3.26 from the static
solve, Djordjevic-Sarkar dielectric, conductor R(f), L(f) from the eddy-current solver via ch02_rlgc.dat; run
ch02_rlgc.py first). Outputs in figures/data:
  ch01_s21.dat     f [GHz], |S21| [dB] for 5, 10, 20 cm, and |S11| [dB] for 10 cm (0-50 GHz)
  ch01_bits.dat    t [UI], transmitted and received waveform of 40 PCIe-5-rate bits (32 Gb/s, 20 cm)
  ch01_pulse.dat   t [UI], pulse response for 5, 10, 20 cm at 32 Gb/s (t from -2 to 52 UI)
  ch01_eye.pdf     eye diagram of the 20 cm line at 32 Gb/s (PRBS15), lines only (axes added by pgfplots):
                   x from -1 to 1 UI, y from -0.6 to 0.6 V
  ch01_numbers.txt the numbers quoted in the text
Run on the desktop:  sh tools/remote.sh python book/scripts/ch01_channel.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.constants import c as C0  # noqa: E402

from ch02_common import DATA, db, fr4_s, fr4_static, write_table  # noqa: E402
from sifem import channel  # noqa: E402

out = []


def say(s):
    print(s)
    out.append(s)


st = fr4_static()
say(f"static: Z0 {st.Z0:.3f} Ohm, eps_eff {st.eps_eff:.4f}")

# ---- scales
ee = st.eps_eff
for er in (4.4, ee):
    say(f"wavelength at 16 GHz in eps {er:.4f}: {C0 / (16e9 * np.sqrt(er)) * 1e3:.2f} mm")
say(f"bit time at 32 Gb/s: {1e12 / 32e9:.2f} ps; Nyquist 16 GHz; free-space wavelength {C0 / 16e9 * 1e3:.2f} mm")
say(f"v = c0/sqrt(eps_eff) = {C0 / np.sqrt(ee):.4e} m/s; delay per cm: {np.sqrt(ee) / C0 * 1e-2 * 1e12:.2f} ps; "
    f"10 cm: {0.1 * np.sqrt(ee) / C0 * 1e12:.1f} ps (phase of S21 at 16 GHz {-2 * np.pi * 16e9 * 0.1 * np.sqrt(ee) / C0:.1f} rad); "
    f"20 cm: {0.2 * np.sqrt(ee) / C0 * 1e9:.3f} ns = {0.2 * np.sqrt(ee) / C0 / (1 / 32e9):.1f} UI at 32 Gb/s")

# ---- S21 in frequency
lengths = [0.05, 0.10, 0.20]
fp = np.linspace(0.05e9, 50e9, 500)
S = {L_: fr4_s(st, fp, L_) for L_ in lengths}
write_table("ch01_s21.dat", ["f", "s21_5", "s21_10", "s21_20", "s11_10"],
            np.column_stack([fp / 1e9] + [db(S[L_][:, 1, 0]) for L_ in lengths] + [db(S[0.10][:, 0, 0])]), "%.6g")
for L_ in lengths:
    for fq in (8e9, 16e9):
        k = np.argmin(abs(fp - fq))
        say(f"IL {L_ * 100:g} cm at {fp[k] / 1e9:.2f} GHz: {-db(S[L_][k, 1, 0]):.2f} dB")
say(f"max |S11| of 10 cm over 0-50 GHz: {db(S[0.10][:, 0, 0]).max():.1f} dB")

# ---- time domain at 32 Gb/s
rate, ns, t_win = 32e9, 64, 20e-9
ui = 1 / rate
f, dt, N = channel.bit_grid(rate, ns, t_win)
n_pre = 4 * ns
bits = channel.prbs(15)
nb = int(np.ceil(N / ns))
bits_run = np.concatenate([bits[-nb:], bits, bits[:nb]])
res = {}
for L_ in lengths:
    H = fr4_s(st, f, L_)[:, 1, 0]
    r = channel.simulate_eye(H, rate, 0.3 * ui, bits_run, ns, n_pre)
    res[L_] = r
    m = r["metrics"]
    say(f"32 Gb/s {L_ * 100:g} cm: eye height {m['height']:.3f} V (swing 1 V), width {m['width'] / ui:.3f} UI; "
        f"pulse peak {r['p'].max():.3f} V at t = {r['t_p'][np.argmax(r['p'])] / ui:.2f} UI")

# pulse responses, decimated to 8 samples per UI, t from -2 to 52 UI
t = res[0.05]["t_p"] / ui
sel = (t >= -2) & (t <= 52)
sel &= (np.arange(len(t)) % 8 == 0)
write_table("ch01_pulse.dat", ["t", "p5", "p10", "p20"],
            np.column_stack([t[sel]] + [res[L_]["p"][sel] for L_ in lengths]), "%.6g")

# 40 bits in and out (20 cm): transmitted symbol train and received waveform, 16 samples per UI
r = res[0.20]
k0 = 2000                                                    # start bit (steady state)
nbits = 40
s = r["symbols"]
tx_t = np.arange(nbits * ns) / ns                            # in UI, from the start of bit k0
tx = sum(s[k0 + k] * channel.symbol_waveform((tx_t - k) * ui, ui, 0.3 * ui) for k in range(-3, nbits + 3))
# received sample i of y is at time i dt - n_pre dt; bit k0 starts at t = k0 UI
# shifted back by the line delay (pulse peak time minus the 0.5 UI of the transmitted peak), so that each received
# bit lies under the bit that caused it
delay = r["t_p"][np.argmax(r["p"])] / ui
shift = int(round((delay - 0.5) * ns))
i0 = k0 * ns + n_pre + shift
rx = r["y"][i0:i0 + nbits * ns]
dec = np.arange(0, nbits * ns, 4)
write_table("ch01_bits.dat", ["t", "tx", "rx"], np.column_stack([tx_t[dec], tx[dec], rx[dec]]), "%.6g")
say(f"bits figure: bits {k0}..{k0 + nbits - 1}, received waveform shifted back by {shift / ns:.2f} UI (pulse peak delay {delay:.2f} UI)")
say("bits: " + "".join(str(int(b)) for b in bits_run[k0:k0 + nbits]))

# eye diagram picture (lines only), 20 cm
tr = r["traces"]
tt = (np.arange(tr.shape[1]) - ns) / ns
fig = plt.figure(figsize=(4, 3))
ax = fig.add_axes([0, 0, 1, 1])
nshow = min(len(tr), 1500)
ax.plot(tt, tr[:nshow].T, color=(0 / 255, 114 / 255, 178 / 255), alpha=0.04, lw=0.5, rasterized=True)
ax.set_xlim(-1, 1)
ax.set_ylim(-0.6, 0.6)
ax.axis("off")
fig.savefig(DATA / "ch01_eye.pdf", dpi=300)
say(f"eye picture: {nshow} traces of the 20 cm line at 32 Gb/s")

(DATA / "ch01_numbers.txt").write_text("\n".join(out) + "\n")
