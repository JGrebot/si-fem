"""Chapter 8: data files and numbers from the combiner checks (no simulation; standard library only).

Reads (on the laptop; out/ is git-ignored):
  out/m3b_combiner.s4p  3D S-matrix, PEC walls, corner-graded mesh h = 0.566 mm, 91 points 19.5-20.4 GHz
                        (written by checks/check_12_combiner_hybrid.py, all direct solves)
  out/check_12.json, out/check_13.json, out/check_17.json
Writes figures/data/:
  ch08_s3d.dat        f (GHz), dB of S11, S12, S14, S13, S22, phase(S12) - phase(S14) (deg),
                      and the even/odd transmissions |Te| = |S12 + S14|, |To| = |S12 - S14| and their
                      phase difference (deg)
  ch08_conv_*.dat     crossing-frequency errors against the 2D PEC reference (MHz) versus h (mm):
                      3d_uniform, 3d_graded, 2d_p2, 2d_p3 (graded), 2d_p1u, 2d_p2u (ungraded)
  ch08_wide.dat       2D reference |S11|, |S22| (dB) over 15-26 GHz (check 17 wide scan, P3 h = 0.5 mm)
  ch08_numbers.txt    every other number quoted in Chapter 8 that is computed rather than copied
Run: python3 book/scripts/ch08_extract.py   (or ~/miniconda3/envs/helmholtz/bin/python -I ...)
"""
import cmath
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT, DATA = ROOT / "out", ROOT / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)
lines = []


def say(s):
    lines.append(s)
    print(s)


def db(z):
    return 20 * math.log10(abs(z))


def ang(z):
    return math.degrees(cmath.phase(z))


def write(name, head, rows, fmt="%.6f"):
    with open(DATA / name, "w") as fh:
        fh.write(head + "\n")
        for r in rows:
            fh.write(" ".join(fmt % v for v in r) + "\n")


# ------------------------------------------------------------------ 3D S(f) from the Touchstone file
nums = []
for ln in open(OUT / "m3b_combiner.s4p"):
    ln = ln.split("!")[0].strip()
    if not ln or ln.startswith("#"):
        continue
    nums += [float(x) for x in ln.split()]
rows, rec = [], 1 + 32
for k in range(0, len(nums), rec):
    f, v = nums[k], nums[k + 1:k + rec]
    S = [[complex(v[2 * (4 * i + j)], v[2 * (4 * i + j) + 1]) for j in range(4)] for i in range(4)]
    te, to = S[0][1] + S[0][3], S[0][1] - S[0][3]
    rows.append((f / 1e9, db(S[0][0]), db(S[0][1]), db(S[0][3]), db(S[0][2]), db(S[1][1]),
                 ang(S[0][1] / S[0][3]), abs(te), abs(to), ang(te / to)))
write("ch08_s3d.dat", "f S11 S12 S14 S13 S22 dphi Te To dphieo", rows)
r20 = [r for r in rows if abs(r[0] - 20.0) < 1e-9][0]
say(f"3D graded 0.566 mm at 20 GHz: S11 {r20[1]:.2f} dB, S12 {r20[2]:.3f}, S14 {r20[3]:.3f}, S13 {r20[4]:.2f}, "
    f"S22 {r20[5]:.2f} dB, dphi {r20[6]:.2f} deg; |Te| {r20[7]:.4f} |To| {r20[8]:.4f}, "
    f"phase(Te)-phase(To) {r20[9]:.2f} deg")

# ------------------------------------------------------------------ convergence data
j12 = json.load(open(OUT / "check_12.json"))
j13 = json.load(open(OUT / "check_13.json"))
j17 = json.load(open(OUT / "check_17.json"))
fref = j17["reference_pec"]["f_cross"]["value"]
say(f"2D PEC reference crossing {fref/1e9:.7f} GHz +- {j17['reference_pec']['f_cross']['unc']:.0f} Hz")
uni = j17["three_d"]["data"]
write("ch08_conv_3d_uniform.dat", "h err",
      [(h * 1e3, (f - fref) / 1e6) for h, f in zip(uni["h"], uni["f_cross"])])
gr = j12["levels"]
write("ch08_conv_3d_graded.dat", "h err edges",
      [(L["h"] * 1e3, (L["q"]["f_cross"] - fref) / 1e6, L["n_edges"]) for L in gr])
for p in ("2", "3"):
    c = j17["pec"][p]["conv"]["f_cross"]
    write(f"ch08_conv_2d_p{p}.dat", "h err",
          [(h * 1e3, abs(v - fref) / 1e6) for h, v in zip(c["h"], c["values"])], fmt="%.6e")
for p in ("1", "2"):
    u = j17["ungraded"][p]
    write(f"ch08_conv_2d_p{p}u.dat", "h err",
          [(h * 1e3, (v - fref) / 1e6) for h, v in zip(u["h"], u["f_cross"])])


def orders(h, e):
    return [math.log(abs(e[i]) / abs(e[i + 1])) / math.log(h[i] / h[i + 1]) for i in range(len(e) - 1)]


for tag, h, f in [("3D uniform", uni["h"], uni["f_cross"]),
                  ("3D graded", [L["h"] for L in gr], [L["q"]["f_cross"] for L in gr]),
                  ("2D P1 ungraded", j17["ungraded"]["1"]["h"], j17["ungraded"]["1"]["f_cross"]),
                  ("2D P2 ungraded", j17["ungraded"]["2"]["h"], j17["ungraded"]["2"]["f_cross"]),
                  ("2D P2 graded", j17["pec"]["2"]["conv"]["f_cross"]["h"], j17["pec"]["2"]["conv"]["f_cross"]["values"]),
                  ("2D P3 graded", j17["pec"]["3"]["conv"]["f_cross"]["h"], j17["pec"]["3"]["conv"]["f_cross"]["values"])]:
    e = [x - fref for x in f]
    say(f"{tag}: errors (MHz) " + ", ".join(f"{x/1e6:+.4g}" for x in e) + "; pairwise orders "
        + ", ".join(f"{o:.2f}" for o in orders(h, e)))
w = j17["wide_scan"]
write("ch08_wide.dat", "f S11 S22",
      [(f / 1e9, db(complex(*a)), db(complex(*b))) for f, a, b in zip(w["f"], w["S11"], w["S22"])])

# ------------------------------------------------------------------ hand numbers
c0, mu0 = 299792458.0, 4e-7 * math.pi * 1.00000000055
MIL = 25.4e-6
a, b = 420 * MIL, 170 * MIL
for m, n in [(1, 0), (2, 0), (0, 1), (1, 1), (3, 0)]:
    say(f"cut-off TE{m}{n} (full WR42 {a*1e3:.3f} x {b*1e3:.3f} mm): "
        f"{c0/2*math.sqrt((m/a)**2+(n/b)**2)/1e9:.2f} GHz")
f0 = 20e9
k0 = 2 * math.pi * f0 / c0
beta = math.sqrt(k0**2 - (math.pi / a) ** 2)
say(f"20 GHz: k0 {k0:.2f} rad/m, beta {beta:.2f} rad/m, lambda0 {2*math.pi/k0*1e3:.2f} mm, "
    f"lambda_g {2*math.pi/beta*1e3:.2f} mm")
a20 = math.sqrt((2 * math.pi / a) ** 2 - k0**2)
say(f"TE20 decay at 20 GHz: {a20:.1f} Np/m, 1/e length {1e3/a20:.2f} mm, over 470 mil "
    f"({470*MIL*1e3:.2f} mm) factor {math.exp(-a20*470*MIL):.4f}")
# coupling-slot region: width 2a' with a' the arm width at the slot? report TE10/TE20 of a 2a guide
for wd in (2 * a,):
    b1 = math.sqrt(k0**2 - (math.pi / wd) ** 2)
    b2 = math.sqrt(k0**2 - (2 * math.pi / wd) ** 2)
    say(f"wide guide of width {wd*1e3:.2f} mm: beta(TE10) {b1:.1f}, beta(TE20) {b2:.1f} rad/m; "
        f"length for a 90 deg even-odd phase difference {math.pi/2/(b1-b2)*1e3:.2f} mm")
say(f"slot length 612 mil = {612*MIL*1e3:.2f} mm; septum thickness 106 mil = {106*MIL*1e3:.2f} mm; "
    f"half height 85 mil = {85*MIL*1e3:.3f} mm")
sig = 3.8e7
Rs = math.sqrt(2 * math.pi * f0 * mu0 / (2 * sig))
delta = math.sqrt(2 / (2 * math.pi * f0 * mu0 * sig))
eta0 = mu0 * c0
say(f"aluminium at 20 GHz: delta {delta*1e6:.3f} um, R_s {Rs:.4f} ohm, |Z_s|/eta0 {math.sqrt(2)*Rs/eta0:.2e}")
fc = c0 / (2 * a)
alpha = Rs / (eta0 * b * math.sqrt(1 - (fc / f0) ** 2)) * (1 + 2 * b / a * (fc / f0) ** 2)
say(f"Pozar alpha_c Al WR42 20 GHz: {alpha:.4f} Np/m = {8.686*alpha:.3f} dB/m; over 64 mm "
    f"{8.686*alpha*0.064:.4f} dB")
# HFSS tolerance from the tutorial slopes (-0.060 / +0.061 dB per 100 MHz at -3.09 dB)
S = 10 ** (-3.09 / 20)
g = S * math.log(10) / 20 * (0.060 + 0.061) / 100e6
say(f"HFSS tolerance: |S| {S:.4f}, d(|S12|-|S14|)/df {g*1e8:.5f} per 100 MHz; dS = 0.005 -> "
    f"{0.005/g/1e6:.1f} MHz (one entry), {0.01/g/1e6:.1f} MHz (both); in dB "
    f"{20*math.log10(1+0.005/S):.4f} dB")
t12 = j12["hfss_tolerance"]["ours"]
say(f"check 12 own slopes: crossing {t12['df_cross_one']/1e6:.1f} / {t12['df_cross_worst']/1e6:.1f} MHz, "
    f"|dS11/df| {t12['S11_slope_per_Hz']*1e9:.4f} per GHz -> S11 minimum {t12['df_min']/1e6:.1f} MHz")
h17 = j17["hfss"]
say(f"check 17 (lossy 2D slopes): crossing {h17['df_one_entry']:.1f} / {h17['df_both']:.1f} MHz; "
    f"dB per entry {h17['ddb_one_entry']:.4f}")
for cmpd in h17["compare"]:
    say(f"  HFSS vs 2D lossy: {cmpd['quantity']}: diff {cmpd['diff']:.6g}, HFSS unc {cmpd['hfss_unc']}")
# wall loss as a dB deficit
wl = j13["wall_loss_h0.000566"]
for lab, v in wl.items():
    say(f"wall loss 0.566 mm {lab}: " + ", ".join(f"{x*100:.3f} %" for x in v) + " -> "
        + ", ".join(f"{-10*math.log10(1-x):.4f} dB" for x in v))
sup = j12["superposition_20GHz"]
for phi, P in sup.items():
    say(f"superposition phi {phi}: P = " + ", ".join(f"{x:.5f}" for x in P) + " W (of 2 W)")
# ideal hybrid sanity: phi sweep of the ideal hybrid
for phi in (90, 45, 0, -90):
    p1 = abs(1 + cmath.exp(1j * math.radians(phi - 90))) ** 2 / 2
    say(f"ideal hybrid phi {phi}: P1 = {p1:.4f} W, P3 = {2-p1:.4f} W")
say(f"first 3D uniform result 19.929 GHz vs HFSS 19.94: {19.94e9-uni['f_cross'][-1]:.3g} Hz; "
    f"HFSS - reference(Al) {19.94e9 - j17['reference_lossy']['f_cross']['value']:.4g} Hz")
with open(DATA / "ch08_numbers.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
