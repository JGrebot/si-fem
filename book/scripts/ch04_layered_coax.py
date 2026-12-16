"""Chapter 4, layered lossy coax (series and parallel), the hardened part of check 1: ch04_layered_coax.dat.

Re-runs the layered study of checks/check_01_coax.py (same geometry, materials, meshes n = 8 ... 128, same exact
references and the same polygon correction C_poly) and writes one row per mesh: n, h [mm], nodes, then for the
series and the parallel case the net relative errors of C, G, L and the FEM parts of C and G.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch04_layered_coax.py
"""
import sys

from ch03_common import ROOT, write_table

sys.path.insert(0, str(ROOT / "checks"))
import check_01_coax as c1  # noqa: E402

res = {name: c1.layered_study(name, mk, cc, cp) for name, mk, cc, cp in
       (("series", c1.series_mesh, c1.CC_SERIES, c1.c_poly_series),
        ("parallel", c1.parallel_mesh, c1.CC_PARALLEL, c1.c_poly_parallel))}
rows = []
for rs, rp in zip(res["series"]["rows"], res["parallel"]["rows"]):
    rows.append([rs["n"], rs["h"] * 1e3, rs["nodes"], rs["err_C"], rs["err_G"], rs["err_L"], rs["fem_C"],
                 rs["fem_G"], rp["nodes"], rp["err_C"], rp["err_G"], rp["err_L"], rp["fem_C"], rp["fem_G"]])
for name in res:
    print(name, "exact", res[name]["exact"], "orders", {k: round(v, 3) for k, v in res[name]["orders"].items()})
write_table("ch04_layered_coax.dat", ["n", "h", "nodes", "sC", "sG", "sL", "sfC", "sfG", "pnodes", "pC", "pG", "pL",
                                      "pfC", "pfG"], rows)
