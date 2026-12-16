r"""Check 1: coaxial line, per-unit-length C, L (and G, Z0) against the exact formulas, with mesh refinement.

Reference (exact, TEM, perfect conductors, inner radius a, outer radius b, dielectric eps_r (1 - j tan_d)):

    C = 2 pi eps0 eps_r / ln(b/a),   L = mu0 / (2 pi) ln(b/a),   G = omega tan_d C,   Z0 = sqrt(L/C).

Geometry: a = 0.5 mm, b = 1.75 mm (b/a = 3.5), eps_r = 2.1 (PTFE), tan_d = 2e-4, f = 1 GHz. Uniform Gmsh meshes of
size h = (b - a)/n, n = 4 ... 128 (up to ~1e5 nodes). C, G and Z0 use the dielectric; L uses the air-filled C0.

Sub-checks (targets from PLAN.md, check 1: rel. error < 1e-3 at the finest mesh, order 2 under refinement):
  01.1       C at the finest mesh, rel. error < 1e-3.
  01.2-01.4  L, G, Z0 at the finest mesh, rel. error < 1e-3. Labelled CONSISTENCY: with one homogeneous dielectric
             L = mu0 eps0 / C0 and G = omega tan_d C exactly, from the same solve as C, so they repeat 01.1
             (same 3.0e-8 error) and are not independent verifications. They are kept as a guard against a broken
             post-processing formula.
  01.5       observed order of the total C error (least-squares slope of log|err| vs log h): at least 2
             (target p >= 1.8; see the cancellation note below).
  01.6       observed order of the FEM part of the error: 2 +- 0.2.
  01.7       observed order of the geometric (polygon) part: 2 +- 0.2.
  01.8       energy capacitance Phi^T K Phi equals the residual-charge capacitance psi^T K Phi (rel. < 1e-10).
  INFO       capacitance from the surface integral of the P1 field (expected first order only).

Error splitting. P1 elements see the circles as inscribed polygons (nodes on the circle, straight chords). To first
order in the radial deviation, a polygon with n equal chords has the capacitance radius of a circle of radius
r * m(n), with m(n) = (n/pi) cos(pi/n) ln(sec(pi/n) + tan(pi/n)) the mean of r(theta)/r over the polygon
(m = 1 - pi^2/(3 n^2) + ...). So C_poly = 2 pi eps / ln(b m(n_b) / (a m(n_a))) estimates the exact capacitance of
the meshed polygonal domain, and

    C_h / C - 1  =  (C_poly / C - 1)  +  (C_h / C_poly - 1)  + (higher order)
                    geometric part, < 0     FEM part, > 0 (Galerkin upper bound)

(The geometric part is negative because the inscribed inner polygon lowers C more than the inscribed outer polygon
raises it: the field, hence the sensitivity to the boundary position, is strongest at r = a.)

Both are O(h^2) and they nearly cancel, so the total error converges faster than h^2 on this sequence; the split
shows that each part is a clean second-order term. The representative accuracy of C is therefore the FEM part at the
finest mesh (about 2.3e-5), not the 3e-8 net error, and the script prints it.

Layered coax (01.9-01.18): the first real test of G with different loss tangents and of L being independent of the
dielectric. Same a, b, f; two dielectrics, eps_1 = 4 (tan_d 0.02) and eps_2 = 2.1 (tan_d 1e-3), eps_ic =
eps0 eps_i (1 - j tan_i). The complex capacitance has an exact closed form, C = Re C_c, G = -omega Im C_c:

  series (concentric layers, eps_1 for a < r < r_m = 1 mm, eps_2 for r_m < r < b; E normal to the interface):
      1 / C_c = ln(r_m / a) / (2 pi eps_1c) + ln(b / r_m) / (2 pi eps_2c)          (capacitors in series)
  parallel (half-and-half angular split, eps_1 for y > 0, eps_2 for y < 0; E tangential to the interface, so the
  radial potential ln r of the homogeneous coax solves both halves and the two half-annuli add):
      C_c = pi (eps_1c + eps_2c) / ln(b / a)                                        (capacitors in parallel)
  L = mu0 / (2 pi) ln(b/a) in both cases (the dielectrics must not change it; rlgc_static takes L from the
  air-filled C0, so this checks that C0 is computed with eps_r = 1 in every region of a multi-region mesh).

The exact potential is smooth in each layer and the interfaces are meshed (circle r_m, or the segments y = 0), so the
expected order is 2, as for the homogeneous coax. Targets, fixed before the first run:
  per case (series 01.9-01.13, parallel 01.14-01.18):
    C, G, L at the finest mesh: rel. error < 1e-3;
    observed order (least-squares slope over n = 8 ... 128) of the FEM part of C and of G: >= 1.8.
The order test uses the FEM part, C_h / C_poly - 1 with C_poly the exact formula with mean polygon radii (the same
split as above; the interface circle r_m is also an inscribed polygon). Reason: for one dielectric the net error is
a cancellation of two O(h^2) terms (order 3.5 observed); with several dielectrics the two terms can cross zero and the
slope of the net error then says nothing about the method. The orders of the net errors (and of L) are printed as
INFO. The mean-radius correction is exact to first order in the chord deviation: the unperturbed field is radial and
uniform in theta, so the first-order change of the energy depends only on the mean radial displacement, separately
in each half for the parallel case (each half uses its own polygon). For a complex eps the FEM part is not
sign-definite (no upper bound: see the rlgc_static docstring), but it is still O(h^2).

Run on the desktop:  sh tools/remote.sh python checks/check_01_coax.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import epsilon_0, mu_0

from sifem import mesh2d, rlgc_static

ROOT = Path(__file__).resolve().parents[1]
A, B, EPS_R, TAN_D, FREQ = 0.5e-3, 1.75e-3, 2.1, 2e-4, 1e9
NS = [4, 8, 16, 32, 64, 128]

C_EX = 2 * np.pi * epsilon_0 * EPS_R / np.log(B / A)
L_EX = mu_0 / (2 * np.pi) * np.log(B / A)
G_EX = 2 * np.pi * FREQ * TAN_D * C_EX
Z_EX = np.sqrt(L_EX / C_EX)


def mean_radius(n):
    """Mean of r(theta)/r over a regular n-gon inscribed in a circle of radius r."""
    al = np.pi / n
    return np.cos(al) * np.log((1 + np.sin(al)) / np.cos(al)) / al


def slope(h, e):
    return np.polyfit(np.log(h), np.log(np.abs(e)), 1)[0]


KINDS = {}            # sub-check number -> "independent" or "consistency"


def line(k, qty, value, ref, err, target, ok, consistency=False):
    KINDS[k] = "consistency" if consistency else "independent"
    label = f"CONSISTENCY {qty}" if consistency else qty
    print(f"CHECK 01.{k}  {label}  value={value:.6g}  reference={ref:.6g}  error={err:.3g}  target={target}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------------------------------------------------
# Layered coax (two dielectrics, exact series / parallel combinations)
# ---------------------------------------------------------------------------------------------------------------------
RM = 1.0e-3
E1, T1, E2, T2 = 4.0, 0.02, 2.1, 1e-3
E1C, E2C = epsilon_0 * E1 * (1 - 1j * T1), epsilon_0 * E2 * (1 - 1j * T2)
NS_LAYER = [8, 16, 32, 64, 128]
CC_SERIES = 1 / (np.log(RM / A) / (2 * np.pi * E1C) + np.log(B / RM) / (2 * np.pi * E2C))
CC_PARALLEL = np.pi * (E1C + E2C) / np.log(B / A)


def series_mesh(h):
    """eps_1 ('d1') for a < r < r_m, eps_2 ('d2') for r_m < r < b."""
    return mesh2d.layered_coax(A, B, h, split="radial", rm=RM)


def parallel_mesh(h):
    """eps_1 ('d1') for y > 0, eps_2 ('d2') for y < 0, a < r < b."""
    return mesh2d.layered_coax(A, B, h, split="angular")


def chord_mean(nodes, edges, r, select=None):
    """Mean of r(theta)/r over the inscribed polygon made of `edges` (nodes on the circle of radius r), weighted by
    the angle each chord subtends; `select(midpoints)` keeps a subset of the chords (e.g. the upper half)."""
    p, q = nodes[edges[:, 0]], nodes[edges[:, 1]]
    if select is not None:
        keep = select(0.5 * (p + q))
        p, q = p[keep], q[keep]
    al = 0.5 * np.abs(np.arctan2(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0], np.einsum("kd,kd->k", p, q)))
    m = np.cos(al) * np.log((1 + np.sin(al)) / np.cos(al)) / al
    return np.sum(al * m) / np.sum(al)


def interface_edges(mesh):
    """Edges shared by a triangle of 'd1' and a triangle of 'd2'."""
    e = np.sort(mesh.tris[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    reg = np.repeat(mesh.region, 3)
    key = e[:, 0] * mesh.n_nodes + e[:, 1]
    k1 = set(key[reg == mesh.regions["d1"]])
    k2 = set(key[reg == mesh.regions["d2"]])
    both = np.array(sorted(k1 & k2), dtype=np.int64)
    return np.c_[both // mesh.n_nodes, both % mesh.n_nodes]


def c_poly_series(mesh):
    ma = chord_mean(mesh.nodes, mesh.curves["inner"], A)
    mb = chord_mean(mesh.nodes, mesh.curves["outer"], B)
    mm = chord_mean(mesh.nodes, interface_edges(mesh), RM)
    return 1 / (np.log(RM * mm / (A * ma)) / (2 * np.pi * E1C) + np.log(B * mb / (RM * mm)) / (2 * np.pi * E2C))


def c_poly_parallel(mesh):
    out = 0
    for ec, sel in ((E1C, lambda m: m[:, 1] > 0), (E2C, lambda m: m[:, 1] < 0)):
        ma = chord_mean(mesh.nodes, mesh.curves["inner"], A, sel)
        mb = chord_mean(mesh.nodes, mesh.curves["outer"], B, sel)
        out = out + np.pi * ec / np.log(B * mb / (A * ma))
    return out


def layered_study(name, make_mesh, cc_exact, c_poly):
    w = 2 * np.pi * FREQ
    C_ex, G_ex = cc_exact.real, -w * cc_exact.imag
    print(f"layered coax, {name}: exact C = {C_ex:.10e} F/m, G = {G_ex:.10e} S/m, L = {L_EX:.10e} H/m")
    rows = []
    for n in NS_LAYER:
        h = (B - A) / n
        mesh = make_mesh(h)
        ln = rlgc_static.rlgc_static(mesh, {"d1": E1, "d2": E2}, ["inner"], ["outer"], FREQ,
                                     tan_d={"d1": T1, "d2": T2})
        cp = c_poly(mesh)
        r = dict(n=n, h=h, nodes=mesh.n_nodes, C=ln.C[0, 0], G=ln.G[0, 0], L=ln.L[0, 0],
                 C_poly=cp.real, G_poly=-w * cp.imag)
        r["err_C"], r["err_G"], r["err_L"] = r["C"] / C_ex - 1, r["G"] / G_ex - 1, r["L"] / L_EX - 1
        r["fem_C"], r["fem_G"] = r["C"] / r["C_poly"] - 1, r["G"] / r["G_poly"] - 1
        rows.append(r)
        print(f"  n={n:4d} nodes={mesh.n_nodes:7d}  C err {r['err_C']:+.3e} (FEM part {r['fem_C']:+.3e})  "
              f"G err {r['err_G']:+.3e} (FEM part {r['fem_G']:+.3e})  L err {r['err_L']:+.3e}")
    h = np.array([r["h"] for r in rows])
    orders = {q: slope(h, [r[q] for r in rows]) for q in ("err_C", "err_G", "err_L", "fem_C", "fem_G")}
    print(f"  INFO {name}: orders of the net errors C {orders['err_C']:.2f}, G {orders['err_G']:.2f}, "
          f"L {orders['err_L']:.2f}")
    return dict(exact=dict(C=C_ex, G=G_ex, L=L_EX), rows=rows, orders=orders)


def main():
    rows = []
    for n in NS:
        h = (B - A) / n
        mesh = mesh2d.coax(A, B, h)
        line_ = rlgc_static.rlgc_static(mesh, {"dielectric": EPS_R}, ["inner"], ["outer"], FREQ,
                                        tan_d={"dielectric": TAN_D})
        caps = rlgc_static.capacitance(mesh, {"dielectric": EPS_R}, ["inner"], ["outer"], with_flux=True)
        na, nb = len(mesh.curves["inner"]), len(mesh.curves["outer"])
        c_poly = 2 * np.pi * epsilon_0 * EPS_R / np.log(B * mean_radius(nb) / (A * mean_radius(na)))
        r = dict(n=n, h=h, nodes=mesh.n_nodes, C=line_.C[0, 0], L=line_.L[0, 0], G=line_.G[0, 0], Z0=line_.Z0,
                 C_energy=caps["C"][0, 0], C_charge=caps["C_charge"][0, 0], C_flux=caps["C_flux"][0, 0],
                 C_poly=c_poly)
        r["err_C"] = r["C"] / C_EX - 1
        r["err_geo"] = c_poly / C_EX - 1
        r["err_fem"] = r["C_energy"] / c_poly - 1
        r["err_flux"] = r["C_flux"] / C_EX - 1
        rows.append(r)
        print(f"n={n:4d} h={h:.3e} nodes={mesh.n_nodes:7d}  C err={r['err_C']:+.3e}  (geometric {r['err_geo']:+.3e},"
              f" FEM {r['err_fem']:+.3e})  L err={r['L'] / L_EX - 1:+.3e}  flux-charge C err={r['err_flux']:+.3e}")

    h = np.array([r["h"] for r in rows])
    fin = rows[-1]
    p_tot = slope(h, [r["err_C"] for r in rows])
    p_fem = slope(h, [r["err_fem"] for r in rows])
    p_geo = slope(h, [r["err_geo"] for r in rows])
    p_flux = slope(h, [r["err_flux"] for r in rows])
    loc = np.log(np.abs([r["err_C"] for r in rows[:-1]]) / np.abs([r["err_C"] for r in rows[1:]])) / np.log(2)
    print("local orders of the total C error:", " ".join(f"{p:.2f}" for p in loc))

    ok = []
    for k, (qty, val, ref) in enumerate([("C [F/m]", fin["C"], C_EX),
                                         ("L [H/m] (= mu0 eps0/C0, same solve as C)", fin["L"], L_EX),
                                         ("G [S/m] (= omega tan_d C, same solve as C)", fin["G"], G_EX),
                                         ("Z0 [Ohm] (from C and C0)", fin["Z0"], Z_EX)], 1):
        e = abs(val / ref - 1)
        ok.append(line(k, qty, val, ref, e, "< 1e-3", e < 1e-3, consistency=k > 1))
    ok.append(line(5, "order(total C error)", p_tot, 2, p_tot - 2, ">= 1.8", p_tot >= 1.8))
    ok.append(line(6, "order(FEM part)", p_fem, 2, p_fem - 2, "2 +- 0.2", abs(p_fem - 2) <= 0.2))
    ok.append(line(7, "order(geometric part)", p_geo, 2, p_geo - 2, "2 +- 0.2", abs(p_geo - 2) <= 0.2))
    agree = max(abs(r["C_charge"] / r["C_energy"] - 1) for r in rows)
    ok.append(line(8, "energy vs residual-charge C", fin["C_charge"], fin["C_energy"], agree, "< 1e-10",
                   agree < 1e-10))
    print(f"INFO  surface-integral (flux) charge: order {p_flux:.2f} (expected 1), "
          f"error {fin['err_flux']:+.3e} at the finest mesh")
    print(f"INFO  representative accuracy of C at the finest mesh (n = {fin['n']}): FEM part {fin['err_fem']:+.3e} "
          f"(polygon part {fin['err_geo']:+.3e}); the net error {fin['err_C']:+.3e} is a cancellation of the two")

    layered = {}
    k = 9
    for name, mk, cc, cpoly in (("series", series_mesh, CC_SERIES, c_poly_series),
                                ("parallel", parallel_mesh, CC_PARALLEL, c_poly_parallel)):
        res = layered_study(name, mk, cc, cpoly)
        layered[name] = res
        lf = res["rows"][-1]
        for qty, key in (("C [F/m]", "C"), ("G [S/m]", "G"), ("L [H/m]", "L")):
            e = abs(lf[key] / res["exact"][key] - 1)
            ok.append(line(k, f"layered coax ({name}) {qty}", lf[key], res["exact"][key], e, "< 1e-3", e < 1e-3))
            k += 1
        for qty, key in (("C", "fem_C"), ("G", "fem_G")):
            p = res["orders"][key]
            ok.append(line(k, f"layered coax ({name}) order(FEM part of {qty})", p, 2, p - 2, ">= 1.8", p >= 1.8))
            k += 1
    n_ind = sum(v == "independent" for v in KINDS.values())
    n_con = sum(v == "consistency" for v in KINDS.values())
    print(f"SUMMARY check 01: {len(KINDS)} sub-checks, {n_ind} independent verifications, {n_con} consistency checks")

    out = dict(reference=dict(C=C_EX, L=L_EX, G=G_EX, Z0=Z_EX, a=A, b=B, eps_r=EPS_R, tan_d=TAN_D, freq=FREQ),
               rows=rows, order=dict(total=p_tot, fem=p_fem, geometric=p_geo, flux=p_flux),
               layered=dict(rm=RM, eps=[E1, E2], tan_d=[T1, T2], cases=layered), kinds=KINDS, passed=all(ok))
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out" / "check_01.json").write_text(json.dumps(out, indent=1))

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.loglog(h * 1e3, np.abs([r["err_C"] for r in rows]), "o-", label="total error of C")
    ax.loglog(h * 1e3, np.abs([r["err_fem"] for r in rows]), "s--", label="FEM part (> 0)")
    ax.loglog(h * 1e3, np.abs([r["err_geo"] for r in rows]), "^--", label="polygon part (< 0)")
    ax.loglog(h * 1e3, np.abs([r["err_flux"] for r in rows]), "v:", label="C from surface flux")
    ax.loglog(h * 1e3, 0.5 * (h / h[0]) ** 2 * abs(rows[0]["err_fem"]), "k-", lw=0.8, label="slope 2")
    ax.loglog(h * 1e3, 0.5 * (h / h[0]) * abs(rows[0]["err_flux"]), "k:", lw=0.8, label="slope 1")
    ax.set_xlabel("mesh size h [mm]")
    ax.set_ylabel("relative error")
    ax.set_title("Coax C per unit length, P1 FEM (b/a = 3.5)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", lw=0.3)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "m1_static_convergence.png", dpi=150)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
