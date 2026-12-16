"""Chapter 7: second-order elements, accuracy against cost and nested-mesh convergence, from check 18's own output.

Reads out/check_18.json (second-order empty WR42 levels, order-1 comparison levels, nested Kuhn meshes) and
out/check_06.json (the four order-1 levels of check 6, same guide L = 30 mm, 18-26 GHz) and writes
  figures/data/ch07_order2_cost.dat   order, h [mm], unknowns, LU entries, max_f |S21 - exp(-j beta L)|, max_f |S11|
  figures/data/ch07_order2_kuhn.dat   n (cells across b), max_f |dS21|, max_f |S11| (nested Kuhn meshes, L = 10 mm)
  figures/data/ch07_order2.txt        least-squares slopes quoted in the text
out/ is not shipped to the desktop: run locally, standard library only.  Run: python3 book/scripts/ch07_order2.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
c18 = json.load(open(ROOT / "out" / "check_18.json"))
c06 = json.load(open(ROOT / "out" / "check_06.json"))["convergence"]["rows"]
rows = [(1, r["h"], r["n_unknowns"], r["nnz_LU"], r["err_S21"], r["err_S11"]) for r in c06]
rows += [(2, r["h"], r["n_unknowns"], r["nnz_LU"], r["err_S21"], r["err_S11"]) for r in c18["cost"]["order2"]]
with open(ROOT / "figures" / "data" / "ch07_order2_cost.dat", "w") as fh:
    fh.write("order h unknowns nnzLU errS21 errS11\n")
    for r in rows:
        fh.write(f"{r[0]} {r[1] * 1e3:.3f} {r[2]} {r[3]} {r[4]:.6e} {r[5]:.6e}\n")
k = c18["kuhn"]
with open(ROOT / "figures" / "data" / "ch07_order2_kuhn.dat", "w") as fh:
    fh.write("n errS21 errS11\n")
    for n, e21, e11 in zip((2, 4, 8), k["errors_S21"], k["errors_S11"]):
        fh.write(f"{n} {e21:.6e} {e11:.6e}\n")


def slope(x, y):
    lx, ly = [math.log(v) for v in x], [math.log(v) for v in y]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


o1 = [r for r in rows if r[0] == 1]
o2 = [r for r in rows if r[0] == 2]
lines = [
    "order 1 (check 6): error vs h slope " + f"{slope([r[1] for r in o1], [r[4] for r in o1]):.2f}, "
    f"vs LU entries {slope([r[3] for r in o1], [r[4] for r in o1]):.2f}",
    "order 2 (check 18, 4 finest): error vs h slope "
    f"{slope([r[1] for r in o2[1:]], [r[4] for r in o2[1:]]):.2f}, all 5: {slope([r[1] for r in o2], [r[4] for r in o2]):.2f}",
    "order 2 vs LU entries (all 5): " + f"{slope([r[3] for r in o2], [r[4] for r in o2]):.2f}",
    f"Kuhn orders: {k['orders']}",
    "cost at equal accuracy: order 2 h=2.0 mm LU " + f"{o2[0][3]:.3g} err {o2[0][4]:.2e} vs order 1 h=0.5 mm LU "
    f"{o1[2][3]:.3g} err {o1[2][4]:.2e}: ratio {o2[0][3] / o1[2][3]:.4f}",
]
(ROOT / "figures" / "data" / "ch07_order2.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
