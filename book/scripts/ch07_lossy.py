"""Chapter 7: lossy WR42 (check 16), attenuation against Pozar's closed form.

Reads out/check_16.json (run locally, standard library only; out/ is not shipped to the desktop) and
writes figures/data/ch07_lossy_exact.dat (closed form, 18-26 GHz), ch07_lossy_fem.dat (finest mesh of
check 16: alpha_1 Cu and Al, alpha_2 Cu, delta beta Cu) and ch07_lossy_conv.dat (max relative error
per mesh).
Run: python3 book/scripts/ch07_lossy.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "out" / "check_16.json"))
conv = D["convergence"]
a, b = 10.668e-3, 4.318e-3
C0, MU0 = 299792458.0, 1.25663706212e-6
ETA0 = MU0 * C0


def alpha_c(f, sigma):
    k = 2 * math.pi * f / C0
    beta = math.sqrt(k * k - (math.pi / a) ** 2)
    Rs = math.sqrt(2 * math.pi * f * MU0 / (2 * sigma))
    return Rs * (2 * b * math.pi**2 + a**3 * k * k) / (a**3 * b * beta * k * ETA0)


with open(ROOT / "figures" / "data" / "ch07_lossy_exact.dat", "w") as fh:
    fh.write("f cu al\n")
    for i in range(161):
        f = 18e9 + i * 8e9 / 160
        fh.write(f"{f/1e9:.4f} {alpha_c(f, 5.8e7):.7f} {alpha_c(f, 3.8e7):.7f}\n")
fine = conv["rows"][-1]
with open(ROOT / "figures" / "data" / "ch07_lossy_fem.dat", "w") as fh:
    fh.write("f cu al cu2 dbeta errcu\n")
    for i, f in enumerate(conv["freqs"]):
        fh.write(f"{f/1e9:.3f} {fine['Cu']['alpha1'][i]:.7f} {fine['Al']['alpha1'][i]:.7f} "
                 f"{D['alpha2_Cu'][i]:.7f} {fine['Cu']['dbeta'][i]:.7f} {fine['Cu']['rel_err'][i]:.5f}\n")
with open(ROOT / "figures" / "data" / "ch07_lossy_conv.dat", "w") as fh:
    fh.write("h edges errcu erral pert\n")
    for r in conv["rows"]:
        fh.write(f"{r['h_mean']*1e3:.4f} {r['n_edges']} {max(r['Cu']['rel_err']):.5e} "
                 f"{max(r['Al']['rel_err']):.5e} {r['Cu']['pert_rel_diff']:.5e}\n")
print("alpha_c check vs json:", [round(alpha_c(f, 5.8e7) / x - 1, 12) for f, x in zip(conv["freqs"], conv["alpha_c"]["Cu"])])
print("finest rel err Cu per f:", fine["Cu"]["rel_err"])
