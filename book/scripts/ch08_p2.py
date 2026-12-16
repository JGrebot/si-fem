"""Chapter 8: the second-order 3D combiner of check 20 (no simulation; standard library only).

Reads out/check_20.json (checks/check_20_combiner_p2.py: second-order Nedelec elements, power-law corner grading with a
fixed radius, one z-layer, PEC walls and aluminium on the finest level) and the 2D PEC reference of check 17 as recorded
in it. Writes figures/data/ch08_conv_3d_p2.dat (h [mm], signed and absolute crossing error [MHz] against the 2D PEC
reference, edges, unknowns, LU entries, factorisation time [s], peak memory [MB]) and figures/data/ch08_p2.txt (the
numbers quoted in the text). Kept separate from ch08_extract.py because out/check_12.json and check_13.json have since
been overwritten by the smoke runs of the order-1 bit-identity test.
Run: python3 book/scripts/ch08_p2.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
j = json.load(open(ROOT / "out" / "check_20.json"))
fref = 19.8857413e9                     # 2D PEC reference crossing (check 17), as used by check 20
lev = j["levels"]
lines = []
with open(ROOT / "figures" / "data" / "ch08_conv_3d_p2.dat", "w") as fh:
    fh.write("h err abserr edges unknowns nnzLU tfactor rssMB\n")
    for L in lev:
        e = (L["q"]["f_cross"] - fref) / 1e6
        fh.write(f"{L['h'] * 1e3:.3f} {e:.6g} {abs(e):.6g} {L['n_edges']} {L['n_unknowns']} {L['nnz_LU']} "
                 f"{L['t_factor']:.3f} {L['peak_rss_MB']:.0f}\n")
        q = L["q"]
        lines.append(f"h = {L['h'] * 1e3:.3f} mm: {L['n_edges']} edges, {L['n_unknowns']} unknowns, LU {L['nnz_LU']:.3g}, "
                     f"factor {L['t_factor']:.2f} s, peak {L['peak_rss_MB']:.0f} MB; crossing {e:+.3f} MHz, level "
                     f"{q['dB_cross'] + 3.05252:+.2e} dB, phase {q['dphi_cross'] - 89.856:+.2e} deg, S11 min "
                     f"{(q['f_s11min'] - 20.00814e9) / 1e6:+.3f} MHz")
h = [L["h"] for L in lev]
e = [abs(L["q"]["f_cross"] - fref) for L in lev]
lx, ly = [math.log(x) for x in h[1:]], [math.log(x) for x in e[1:]]
mx, my = sum(lx) / 3, sum(ly) / 3
lines.append("LS order of |error| over the three finest levels: "
             f"{sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx):.2f}")
lines.append(f"aluminium (finest): crossing {(j['aluminium']['q']['f_cross'] - 19.8833256e9) / 1e3:+.1f} kHz vs Al "
             f"reference, shift {j['aluminium']['shift_Hz'] / 1e6:.4f} MHz")
(ROOT / "figures" / "data" / "ch08_p2.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
