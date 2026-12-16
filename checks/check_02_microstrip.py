r"""Check 2: microstrip Z0 and eps_eff against the Hammerstad-Jensen closed forms; coupled pair (printed).

Reference: E. Hammerstad and O. Jensen, "Accurate models for microstrip computer-aided design", IEEE MTT-S
International Microwave Symposium Digest, 1980, pp. 407-409. Zero-thickness strip of width w on a substrate of
thickness h and relative permittivity eps_r over an infinite ground plane, u = w/h, eta0 = mu0 c0:

    Z01(u)       = eta0/(2 pi) ln( f(u)/u + sqrt(1 + (2/u)^2) ),   f(u) = 6 + (2 pi - 6) exp(-(30.666/u)^0.7528)
                   (air-filled line; stated accuracy better than 0.01 % for u <= 1, 0.03 % for u <= 1000)
    eps_eff(u)   = (eps_r + 1)/2 + (eps_r - 1)/2 (1 + 10/u)^(-a(u) b(eps_r)),
                   a(u) = 1 + ln((u^4 + (u/52)^2)/(u^4 + 0.432))/49 + ln(1 + (u/18.1)^3)/18.7,
                   b(eps_r) = 0.564 ((eps_r - 0.9)/(eps_r + 3))^0.053
                   (stated accuracy better than 0.2 % for eps_r <= 128, 0.01 <= u <= 100)
    Z0           = Z01(u) / sqrt(eps_eff).

Targets (PLAN.md check 2: "within the formulas' stated accuracy (~1 %)"; we use the stated accuracies themselves,
which are tighter than 1 %): Z0 of the air-filled line < 1e-4 (u <= 1) or 3e-4 (u > 1); eps_eff < 2e-3; Z0 < the
sum of the Z01 tolerance and half the eps_eff tolerance (Z0 ~ Z01 eps_eff^(-1/2)).

FEM model: zero-thickness strip (t = 0, as in the formulas), eps_r = 4.4 (FR-4-like), u = 0.5, 1, 2. The ground
plane is the bottom of a box of width = height = 640 h. Two estimates of the open (unbounded) line bracket the
box truncation: grounded side and top walls (energy too high: C too large) and zero-flux walls (C too small);
we report their mean and half their difference as the truncation uncertainty. For each wall type the mesh is
refined three times (refine = 1/2, 1/4, 1/8: every element size halves); the observed order is printed and the
last two levels are Richardson-extrapolated with the theoretical order 2 (graded meshes at the strip edges, see
`mesh2d`); the size of the extrapolation step is printed as the discretization uncertainty.

Coupled pair (printed; no closed-form pass/fail): w = h, gap s = h, same substrate. We print the Maxwell C matrix,
L, G at 1 GHz (tan_d = 0.02), the even/odd impedances and effective permittivities, and check that C is
symmetric (C12 = C21 to round-off), diagonally dominant with C12 < 0, and that C11 = C22 up to discretization error
(the mesh itself is not mirror-symmetric).

Run on the desktop:  sh tools/remote.sh python checks/check_02_microstrip.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C0_LIGHT, mu_0

from sifem import mesh2d, rlgc_static

ROOT = Path(__file__).resolve().parents[1]
H_SUB, EPS_R, TAN_D, FREQ = 0.5e-3, 4.4, 0.02, 1e9
U_LIST = [0.5, 1.0, 2.0]
BOX = 640 * H_SUB
REFINE = [0.5, 0.25, 0.125]
WALLS = {"grounded": ["ground", "walls"], "zero-flux": ["ground"]}
ETA0 = mu_0 * C0_LIGHT


def hammerstad_jensen(u, er):
    """(Z01, eps_eff, Z0) of a zero-thickness microstrip, Hammerstad & Jensen (1980)."""
    f = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u) ** 0.7528)
    z01 = ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))
    a = 1 + np.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + np.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    return z01, ee, z01 / np.sqrt(ee)


def line(k, qty, value, ref, err, target, ok):
    print(f"CHECK 02.{k}  {qty}  value={value:.6g}  reference={ref:.6g}  error={err:.3g}  target={target:g}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def solve(mesh, ground, eps_r=EPS_R):
    return rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": eps_r}, list(mesh.conductors), ground, FREQ,
                                   tan_d={"substrate": TAN_D})


def single_line(u):
    """Z01, eps_eff, Z0 for each wall type and refinement level; extrapolated values and uncertainties."""
    est = {}
    for wname, ground in WALLS.items():
        vals = []
        for ref in REFINE:
            mesh = mesh2d.microstrip(u * H_SUB, H_SUB, box=(BOX, BOX), refine=ref)
            r = solve(mesh, ground)
            vals.append([1 / (C0_LIGHT * r.C0[0, 0]), r.eps_eff, r.Z0])
            print(f"  u={u:g} walls={wname:9s} refine={ref:<6g} nodes={mesh.n_nodes:7d}  Z01={vals[-1][0]:.6f}  "
                  f"eps_eff={vals[-1][1]:.6f}  Z0={vals[-1][2]:.6f}  C={r.C[0, 0]:.6e} F/m  G={r.G[0, 0]:.4e} S/m")
        v = np.array(vals)
        d1, d2 = v[1] - v[0], v[2] - v[1]
        order = np.log2(np.abs(d1 / d2))
        rich = v[2] + d2 / 3
        est[wname] = dict(levels=v.tolist(), order=order.tolist(), extrapolated=rich.tolist(),
                          step=(np.abs(d2) / 3).tolist())
        print(f"  u={u:g} walls={wname:9s} observed order (Z01, eps_eff, Z0) = "
              + ", ".join(f"{p:.2f}" for p in order))
    g, z = np.array(est["grounded"]["extrapolated"]), np.array(est["zero-flux"]["extrapolated"])
    best = (g + z) / 2
    trunc = np.abs(g - z) / 2
    disc = np.maximum(est["grounded"]["step"], est["zero-flux"]["step"])
    return dict(walls=est, best=best.tolist(), truncation=trunc.tolist(), discretization=disc.tolist())


def coupled_pair():
    w = s = H_SUB
    mesh = mesh2d.coupled_microstrip(w, s, H_SUB, box=(BOX, BOX), refine=0.25)
    r = solve(mesh, WALLS["grounded"])
    C, C0 = r.C, r.C0
    ze, zo = r.Z_even_odd
    ee = r.eps_eff
    print(f"Coupled pair w = s = h = {H_SUB * 1e3:g} mm, eps_r = {EPS_R}, grounded box {BOX * 1e3:g} mm, "
          f"{mesh.n_nodes} nodes")
    print("  C  [pF/m] =", np.array2string(C * 1e12, precision=4))
    print("  C0 [pF/m] =", np.array2string(C0 * 1e12, precision=4))
    print("  L  [nH/m] =", np.array2string(r.L * 1e9, precision=4))
    print(f"  G  [mS/m] at {FREQ / 1e9:g} GHz, tan_d = {TAN_D} =", np.array2string(r.G * 1e3, precision=4))
    print(f"  Z_even = {ze:.3f} Ohm, Z_odd = {zo:.3f} Ohm, Z_diff = 2 Z_odd = {2 * zo:.3f} Ohm, "
          f"eps_eff even = {ee['even']:.4f}, odd = {ee['odd']:.4f}")
    sym = abs(C[0, 1] - C[1, 0]) / abs(C[0, 1])
    mirror = abs(C[0, 0] - C[1, 1]) / C[0, 0]
    dom = min(C[0, 0] + C[0, 1], C[1, 1] + C[1, 0]) / C[0, 0]
    ok = [line(10, "pair: |C12-C21|/|C12|", sym, 0, sym, 1e-10, sym < 1e-10),
          line(11, "pair: C12 [F/m] (must be < 0)", C[0, 1], 0, C[0, 1], 0, C[0, 1] < 0),
          line(12, "pair: (C11 + C12)/C11 (diag. dominance, > 0)", dom, 0, dom, 0, dom > 0)]
    print(f"INFO  pair: |C11 - C22|/C11 = {mirror:.2e} (mesh not mirror-symmetric; discretization level)")
    return ok, dict(C=C.tolist(), C0=C0.tolist(), L=r.L.tolist(), G=r.G.tolist(), Z_even=ze, Z_odd=zo,
                    eps_eff_even=ee["even"], eps_eff_odd=ee["odd"], nodes=mesh.n_nodes)


def potential_figure(u=1.0):
    mesh = mesh2d.microstrip(u * H_SUB, H_SUB, box=(BOX, BOX), refine=0.25)
    r = solve(mesh, WALLS["grounded"])
    x, y = mesh.nodes[:, 0] / H_SUB, mesh.nodes[:, 1] / H_SUB
    fig, ax = plt.subplots(figsize=(7, 3.6))
    tc = ax.tricontourf(x, y, mesh.tris, r.phi[:, 0], levels=np.linspace(0, 1, 21), cmap="viridis")
    ax.tricontour(x, y, mesh.tris, r.phi[:, 0], levels=np.linspace(0.05, 0.95, 10), colors="w", linewidths=0.5)
    ax.axhline(1.0, color="0.8", lw=0.8, ls="--")
    ax.plot([-u / 2, u / 2], [1, 1], color="orange", lw=2)
    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("x / h")
    ax.set_ylabel("y / h")
    ax.set_title(f"Microstrip potential, strip at 1 V (w/h = {u:g}, eps_r = {EPS_R})\n"
                 "dashed: substrate top; note the kink of the contours at the interface", fontsize=9)
    fig.colorbar(tc, ax=ax, label="phi [V]")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m1_microstrip_potential.png", dpi=150)


def main():
    ok, out = [], {"geometries": {}}
    k = 0
    for u in U_LIST:
        res = single_line(u)
        ref = hammerstad_jensen(u, EPS_R)
        t_z01 = 1e-4 if u <= 1 else 3e-4
        targets = (t_z01, 2e-3, t_z01 + 1e-3)
        names = (f"u={u:g} Z0 air-filled [Ohm]", f"u={u:g} eps_eff", f"u={u:g} Z0 [Ohm]")
        for j in range(3):
            k += 1
            e = abs(res["best"][j] / ref[j] - 1)
            print(f"  (u={u:g} {('Z01', 'eps_eff', 'Z0')[j]}: truncation +- {res['truncation'][j] / ref[j]:.1e}, "
                  f"discretization +- {res['discretization'][j] / ref[j]:.1e}, relative)")
            ok.append(line(k, names[j], res["best"][j], ref[j], e, targets[j], e < targets[j]))
        res["reference"] = dict(zip(("Z01", "eps_eff", "Z0"), ref))
        out["geometries"][str(u)] = res
    ok_pair, out["pair"] = coupled_pair()
    ok += ok_pair
    potential_figure()
    out["passed"] = all(ok)
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out" / "check_02.json").write_text(json.dumps(out, indent=1, default=float))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
