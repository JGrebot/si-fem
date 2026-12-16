"""Chapter 7: cost of the sparse LU against the number of edges, from check 6's own measurements.

Reads out/check_06.json and out/check_08.json (written by checks/check_06_empty_guide.py on the desktop; out/ is not shipped
to the desktop, so run this one locally, standard library only) and writes figures/data/ch07_cost.dat
plus the fitted exponents of fill and factorisation time.
Run: python3 book/scripts/ch07_cost.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
rows = json.load(open(ROOT / "out" / "check_06.json"))["convergence"]["rows"]
with open(ROOT / "figures" / "data" / "ch07_cost.dat", "w") as fh:
    fh.write("edges unknowns nnzA nnzLU luMB tfactor tsolve rssMB\n")
    for r in rows:
        fh.write(f"{r['n_edges']} {r['n_unknowns']} {r['nnz_A']} {r['nnz_LU']} {r['lu_MB']:.1f} "
                 f"{r['t_factor']:.4f} {r['t_solve']:.4f} {r['peak_rss_MB']:.0f}\n")


def slope(x, y):
    lx, ly = [math.log(v) for v in x], [math.log(v) for v in y]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


n = [r["n_unknowns"] for r in rows]
lines = [f"least-squares exponents over all {len(rows)} meshes (vs unknowns):",
         f"  fill nnz(LU) ~ n^{slope(n, [r['nnz_LU'] for r in rows]):.2f}",
         f"  factorisation time ~ n^{slope(n, [r['t_factor'] for r in rows]):.2f}",
         f"  nnz(A) ~ n^{slope(n, [r['nnz_A'] for r in rows]):.2f}, nnz(A)/n = "
         + ", ".join(f"{r['nnz_A'] / r['n_unknowns']:.1f}" for r in rows),
         "  fill ratio nnz(LU)/nnz(A) = " + ", ".join(f"{r['nnz_LU'] / r['nnz_A']:.0f}" for r in rows),
         "  unknowns/edges = " + ", ".join(f"{r['n_unknowns'] / r['n_edges']:.3f}" for r in rows),
         "  last pair: fill exponent "
         f"{math.log(rows[-1]['nnz_LU'] / rows[-2]['nnz_LU']) / math.log(n[-1] / n[-2]):.2f}, time exponent "
         f"{math.log(rows[-1]['t_factor'] / rows[-2]['t_factor']) / math.log(n[-1] / n[-2]):.2f}"]
(ROOT / "figures" / "data" / "ch07_cost.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# convergence tables of checks 6 and 8 (for the verification plots)
with open(ROOT / "figures" / "data" / "ch07_check06.dat", "w") as fh:
    fh.write("h edges e21 e11\n")
    for r in rows:
        fh.write(f"{r['h_mean']*1e3:.4f} {r['n_edges']} {r['err_S21']:.5e} {r['err_S11']:.5e}\n")
c8 = json.load(open(ROOT / "out" / "check_08.json"))
with open(ROOT / "figures" / "data" / "ch07_check08.dat", "w") as fh:
    fh.write("h edges e11 e21\n")
    for r in c8["convergence"]["rows"]:
        fh.write(f"{r['h_mean']*1e3:.4f} {r['n_edges']} {r['err_S11']:.5e} {r['err_S21']:.5e}\n")
print("half-height", c8["half_height_errors"], "half-width", c8["half_width_errors"])
