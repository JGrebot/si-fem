r"""Check 4: skin-effect limits (DC resistance, DC internal inductance, R ~ sqrt(f) at high frequency); thick
microstrip R(f), L(f) and the full RLGC(f) table for M4.

Part A, round copper wire (a = 0.5 mm, sigma = 5.8e7 S/m, A = 0 on r = b = 2a; the finest mesh of check 3,
h_surf = a/320, which is delta/8 at a/delta = 40):
  04.1  DC resistance R = 1/(sigma pi a^2)                                   rel. error < 1e-3
  04.2  DC internal inductance L_int = mu0/(8 pi)                            rel. error < 1e-3
  04.3  slope of log R vs log f, least squares over a/delta = 20 ... 40 (9 points, f ratio 4)   0.5 +- 0.02
        (the exact Bessel slope over that range is below 0.5 by about delta/(4a), printed as INFO).
Part B, thick microstrip with a lossy ground (w = 1 mm, h_sub = 0.5 mm, eps_r = 4.4, tan_d = 0.02, strip and
ground copper, both t = 35 um; ground width 25 mm; box 50 mm x 50 mm with A = 0 on it; strip carries +1 A,
ground -1 A; tensor-product mesh `mesh2d.strip_over_ground`, h_skin = delta(20 GHz)/2 x refine, three levels):
  04.4  DC loop resistance R = 1/(sigma w t) + 1/(sigma w_gnd t_gnd) (rectangles are meshed exactly)  < 1e-3
  04.5  power identity: Z from voltage drops = sum int J J / sigma + j omega int nu grad A . grad A   < 1e-10,
        right side element by element in long double, solution with 2 steps of mixed-precision refinement
        (`eddy` docstring section 7: the current constraint cancels ~9 digits at 20 GHz, so float64 rounding of the
        assembled matrices shows at 1e-9). The plain float64 values (assembled and element-wise) are printed too.
  INFO  R(f), L(f), loss split strip/ground, high-f slope, convergence under refinement, L at 20 GHz vs the
        perfect-conductor external L = mu0 eps0 C0^-1 of rlgc_static; figures of |J| (current crowding at the
        strip edges, proximity effect: return current concentrated under the strip) and of R(f), L(f).
  Output: out/m1_rlgc_microstrip.npz and .csv, R and L from this solve, C and G from rlgc_static on a Gmsh mesh
  of the same cross-section (perfect conductors, grounded box walls), G scaled linearly in f.

Run on the desktop:  sh tools/remote.sh python checks/check_04_skin_limits.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.constants import mu_0

from sifem import eddy, mesh2d, rlgc_static

ROOT = Path(__file__).resolve().parents[1]
A, SIGMA = 0.5e-3, 5.8e7
B = 2 * A
R0, L0 = 1 / (SIGMA * np.pi * A * A), mu_0 / (8 * np.pi)
W_S, H_SUB, T, T_G, EPS_R, TAN_D = 1e-3, 0.5e-3, 35e-6, 35e-6, 4.4, 0.02
BOX = 100 * H_SUB
W_G = BOX / 2
F_REF = 1e9
D20 = eddy.skin_depth(20e9, SIGMA)
MS_LEVELS = [1, 0.5, 0.25]
INK, INK2 = "#191919", "#666666"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def freq_of(ad):
    return np.asarray(ad, float) ** 2 / (np.pi * mu_0 * SIGMA * A * A)


def line(k, qty, value, ref, err, target, ok):
    print(f"CHECK 04.{k}  {qty}  value={value:.6g}  reference={ref:.6g}  error={err:.3g}  target={target}  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def slope(f, R):
    return np.polyfit(np.log(f), np.log(R), 1)[0]


# ---------------------------------------------------------------------------------------------------------------------
def part_a():
    ok, out = [], {}
    ad_fit = np.geomspace(20, 40, 9)
    for hs_div, grade in ((160, 0.05), (320, 0.025)):
        mesh = mesh2d.round_wire(A, B, h_surf=A / hs_div, grade=grade)
        s = eddy.EddySolver(mesh, {"wire": SIGMA})
        sol = s.solve(0.0, [1.0])
        Rdc = s.losses(sol)[0, 0]
        Ldc = s.energy_matrix(sol, ["wire"])[0, 0].real
        Rpoly = 1 / (SIGMA * s.area[0])
        f = freq_of(ad_fit)
        R = np.array([s.losses(s.solve(fi, [1.0]))[0, 0] for fi in f])
        out[f"a/{hs_div}"] = dict(nodes=mesh.n_nodes, R_dc=Rdc, L_dc=Ldc, R_poly=Rpoly, R_fit=R.tolist(),
                                  slope=slope(f, R))
        print(f"mesh h_surf = a/{hs_div}: {mesh.n_nodes} nodes; R_dc err {Rdc / R0 - 1:+.2e} (vs 1/(sigma x polygon "
              f"area): {Rdc / Rpoly - 1:+.1e}); L_int(DC) err {Ldc / L0 - 1:+.2e}; slope {slope(f, R):.5f}")
    fin = out["a/320"]
    Rex = eddy.wire_internal_impedance(freq_of(ad_fit), A, SIGMA).real
    p_ex = slope(freq_of(ad_fit), Rex)
    e1, e2 = abs(fin["R_dc"] / R0 - 1), abs(fin["L_dc"] / L0 - 1)
    ok.append(line(1, "wire DC R [Ohm/m]", fin["R_dc"], R0, e1, "< 1e-3", e1 < 1e-3))
    ok.append(line(2, "wire DC L_int [H/m]", fin["L_dc"], L0, e2, "< 1e-3", e2 < 1e-3))
    p = fin["slope"]
    ok.append(line(3, "wire slope dlogR/dlogf, a/delta 20-40", p, 0.5, p - 0.5, "0.5 +- 0.02", abs(p - 0.5) <= 0.02))
    print(f"INFO  exact (Bessel) slope over the same range {p_ex:.5f}; FEM - exact = {p - p_ex:+.1e}; on the a/160 "
          f"mesh the FEM slope is {out['a/160']['slope']:.5f}. The DC R error is the polygon area (P1 sees a "
          f"polygon): FEM R_dc equals 1/(sigma x polygon area) to round-off.")
    out["slope_exact"] = p_ex
    out["a_over_delta_fit"] = ad_fit.tolist()
    return ok, out


# ---------------------------------------------------------------------------------------------------------------------
def ms_mesh(ref):
    return mesh2d.strip_over_ground(W_S, H_SUB, T, T_G, (BOX, BOX), h_skin=D20 / 2, w_gnd=W_G, grade=0.3,
                                    refine=ref)


def j_figure(solver, freqs):
    mesh = solver.mesh
    cols = [("strip1", (-0.6e-3, 0.6e-3), (H_SUB, H_SUB + T)), ("ground_plane", (-2e-3, 2e-3), (-T_G, 0.0))]
    fig, ax = plt.subplots(len(freqs), 2, figsize=(11, 2.0 * len(freqs) + 0.6), squeeze=False)
    for i, f in enumerate(freqs):
        sol = solver.solve(f, np.array([1.0, -1.0]))
        J = np.abs(solver.current_density(sol)[:, 0])
        for j, (c, xr, yr) in enumerate(cols):
            k = solver.conductors.index(c)
            jdc = 1.0 / solver.area[k]
            tri = mesh.tris[mesh.region == mesh.regions[c]]
            cen = mesh.nodes[tri].mean(axis=1)
            tri = tri[(cen[:, 0] > xr[0]) & (cen[:, 0] < xr[1])]
            val = J[tri].mean(axis=1) / jdc
            norm = LogNorm(vmin=max(val.min(), val.max() * 1e-4), vmax=val.max())
            tc = ax[i, j].tripcolor(mesh.nodes[:, 0] * 1e3, mesh.nodes[:, 1] * 1e6, tri, facecolors=val, norm=norm,
                                    cmap="viridis", rasterized=True)
            ax[i, j].set_xlim(xr[0] * 1e3, xr[1] * 1e3)
            ax[i, j].set_ylim(yr[0] * 1e6, yr[1] * 1e6)
            d = eddy.skin_depth(f, SIGMA)
            ax[i, j].set_title(f"{'strip' if j == 0 else 'ground plane (top face at y = 0)'}, f = {f / 1e9:g} GHz, "
                               f"delta = {d * 1e6:.2f} um", fontsize=9, color=INK)
            ax[i, j].set_ylabel("y [um]")
            fig.colorbar(tc, ax=ax[i, j], label="|J| / (I / area)", pad=0.01)
    for j in range(2):
        ax[-1, j].set_xlabel("x [mm]  (axes not to scale: thickness 35 um stretched)")
    fig.suptitle("Microstrip current density, 1 A on the strip returning in the ground: edge crowding in the strip, "
                 "proximity effect in the ground", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m1_skin_microstrip_J.png", dpi=150)


def rl_figure(sw, L_ext):
    f = sw["freq"]
    pos = f > 0
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    loss = sw["loss"][:, :, 0]
    ax[0].loglog(f[pos], sw["R"][pos, 0, 0], "-", color=SERIES[0], lw=2, label="R total")
    ax[0].loglog(f[pos], loss[pos, 0], "--", color=SERIES[1], lw=2, label="strip part")
    ax[0].loglog(f[pos], loss[pos, 1], ":", color=SERIES[2], lw=2, label="ground part")
    fr = f[f >= 1e8]
    ax[0].loglog(fr, 2 * sw["R"][f == 20e9, 0, 0][0] * np.sqrt(fr / 20e9), color=INK2, lw=0.8, label="~ sqrt(f) (offset x2)")
    ax[0].axhline(sw["R"][0, 0, 0], color=INK2, lw=0.8, ls="-.", label="DC value")
    ax[0].set_xlabel("f [Hz]")
    ax[0].set_ylabel("R [Ohm/m]")
    ax[0].set_title("Series resistance per unit length", fontsize=10, color=INK)
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].semilogx(f[pos], sw["L"][pos, 0, 0] * 1e9, "-", color=SERIES[0], lw=2, label="L (eddy-current FEM)")
    ax[1].axhline(L_ext * 1e9, color=INK2, lw=0.8, ls="--", label="perfect-conductor L (rlgc_static)")
    ax[1].set_xlabel("f [Hz]")
    ax[1].set_ylabel("L [nH/m]")
    ax[1].set_title("Series inductance per unit length", fontsize=10, color=INK)
    ax[1].legend(fontsize=8, frameon=False)
    for a_ in ax:
        a_.grid(True, which="both", lw=0.3, color="#dddddd")
    fig.suptitle(f"Microstrip w = {W_S * 1e3:g} mm, t = {T * 1e6:g} um Cu over a {T_G * 1e6:g} um Cu ground "
                 f"(width {W_G * 1e3:g} mm), h = {H_SUB * 1e3:g} mm", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "m1_skin_microstrip_RL.png", dpi=150)


def part_b():
    ok, out = [], {}
    probe = [0.0, 1e6, 1e9, 20e9]
    conv = []
    for ref in MS_LEVELS:
        mesh = ms_mesh(ref)
        s = eddy.EddySolver(mesh, {"strip1": SIGMA, "ground_plane": SIGMA})
        vals, ident, ident_asm, ident_el0 = [], 0.0, 0.0, 0.0
        for f in probe:
            z = s.impedance(f, ["strip1"], "ground_plane")
            vals.append([z["R"][0, 0], z["L"][0, 0]])
            zr = s.impedance(f, ["strip1"], "ground_plane", refine=2)
            ia = abs(z["Z_energy"][0, 0] - z["Z"][0, 0]) / abs(z["Z"][0, 0])
            ie = abs(z["Z_energy_el"][0, 0] - z["Z"][0, 0]) / abs(z["Z"][0, 0])
            ir = abs(zr["Z_energy_el"][0, 0] - zr["Z"][0, 0]) / abs(zr["Z"][0, 0])
            ident_asm, ident_el0, ident = max(ident_asm, ia), max(ident_el0, ie), max(ident, ir)
            print(f"   refine {ref} f={f:.0e}: identity assembled {ia:.2e}, element-wise {ie:.2e}, element-wise "
                  f"after mixed-precision refinement {ir:.2e}; R change from refinement "
                  f"{abs(zr['R'][0, 0] / z['R'][0, 0] - 1):.1e}")
        conv.append(vals)
        print(f"microstrip refine {ref}: {mesh.n_nodes} nodes; " + "; ".join(
            f"f={f:.0e}: R={v[0]:.5f} Ohm/m L={v[1] * 1e9:.3f} nH/m" for f, v in zip(probe, vals)))
    conv = np.array(conv)                                     # (levels, probe, 2)
    d1, d2 = conv[1] - conv[0], conv[2] - conv[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        order = np.log2(np.abs(d1 / d2))
        step = np.abs(d2 / conv[2])
    for i, f in enumerate(probe):
        oR = "exact (rectangles)" if step[i, 0] < 1e-12 else f"{order[i, 0]:.2f}"
        print(f"INFO  microstrip f={f:.0e}: observed order R {oR}, L {order[i, 1]:.2f}; last change "
              f"R {step[i, 0]:.1e}, L {step[i, 1]:.1e} (relative)")
    out["convergence"] = dict(freq=probe, levels=MS_LEVELS, RL=conv.tolist(), order=order.tolist())

    Rdc_ex = 1 / (SIGMA * W_S * T) + 1 / (SIGMA * W_G * T_G)
    e4 = abs(conv[-1, 0, 0] / Rdc_ex - 1)
    ok.append(line(4, "microstrip DC loop R [Ohm/m]", conv[-1, 0, 0], Rdc_ex, e4, "< 1e-3", e4 < 1e-3))
    print(f"INFO  power identity, max over levels and f: assembled A^T K A {ident_asm:.2e}; element-wise (long "
          f"double) on the same float64 solution {ident_el0:.2e}; element-wise after 2 steps of mixed-precision "
          f"refinement {ident:.2e}")
    ok.append(line(5, "microstrip |Z_u - Z_energy|/|Z| (all levels, refined)", ident, 0, ident, "< 1e-10",
                   ident < 1e-10))

    # full sweep on the finest mesh
    mesh = ms_mesh(MS_LEVELS[-1])
    s = eddy.EddySolver(mesh, {"strip1": SIGMA, "ground_plane": SIGMA})
    freqs = np.unique(np.concatenate([[0.0], np.geomspace(1e3, 1e9, 25), np.arange(1, 21) * 1e9]))
    sw = eddy.rl_sweep(s, freqs, ["strip1"], "ground_plane")
    hf = (freqs >= 5e9)
    p_hf = slope(freqs[hf], sw["R"][hf, 0, 0])
    print(f"INFO  microstrip slope dlogR/dlogf over 5-20 GHz: {p_hf:.4f} (0.5 for a pure skin effect; edge and "
          f"corner currents make it slightly different)")
    for f in (1e6, 1e8, 1e9, 1e10, 2e10):
        i = np.argmin(abs(freqs - f))
        print(f"INFO  f={freqs[i]:.0e}: R={sw['R'][i, 0, 0]:.4f} Ohm/m (strip {sw['loss'][i, 0, 0]:.4f}, ground "
              f"{sw['loss'][i, 1, 0]:.4f}), L={sw['L'][i, 0, 0] * 1e9:.3f} nH/m")

    # C, G, perfect-conductor L from rlgc_static on a Gmsh mesh of the same cross-section
    smesh = mesh2d.microstrip(W_S, H_SUB, t=T, box=(BOX, BOX / 2), refine=0.25)
    st = rlgc_static.rlgc_static(smesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"], F_REF,
                                 tan_d={"substrate": TAN_D})
    L20 = sw["L"][freqs == 20e9, 0, 0][0]
    print(f"INFO  static (perfect conductors, {smesh.n_nodes} nodes): C = {st.C[0, 0] * 1e12:.4f} pF/m, "
          f"G(1 GHz) = {st.G[0, 0] * 1e3:.4f} mS/m, L_ext = {st.L[0, 0] * 1e9:.4f} nH/m, Z0 = {st.Z0:.3f} Ohm, "
          f"eps_eff = {st.eps_eff:.4f}")
    print(f"INFO  L(20 GHz) from the eddy solve {L20 * 1e9:.4f} nH/m = L_ext x {L20 / st.L[0, 0]:.5f} "
          f"(the excess is the internal inductance ~ R/omega = {sw['R'][freqs == 20e9, 0, 0][0] / (4e10 * np.pi) * 1e9:.4f} nH/m, "
          f"plus box/ground-width differences)")
    table = eddy.rlgc_table(freqs, sw["R"], sw["L"], st.C, st.G, F_REF)
    (ROOT / "out").mkdir(exist_ok=True)
    eddy.save_rlgc(ROOT / "out" / "m1_rlgc_microstrip", table)
    i1 = np.argmin(abs(freqs - 1e9))
    i20 = np.argmin(abs(freqs - 2e10))
    for i in (i1, i20):
        print(f"INFO  RLGC at {freqs[i] / 1e9:g} GHz: Z0 = {table['Z0'][i]:.3f} Ohm, alpha = "
              f"{table['gamma'][i].real:.4f} Np/m ({table['gamma'][i].real * 8.686:.3f} dB/m), beta = "
              f"{table['gamma'][i].imag:.3f} rad/m")
    print("INFO  wrote out/m1_rlgc_microstrip.npz and out/m1_rlgc_microstrip.csv")
    rl_figure(sw, st.L[0, 0])
    j_figure(s, [1e6, 1e8, 5e9])
    out.update(nodes=mesh.n_nodes, freq=freqs.tolist(), R=sw["R"][:, 0, 0].tolist(), L=sw["L"][:, 0, 0].tolist(),
               loss_strip=sw["loss"][:, 0, 0].tolist(), loss_ground=sw["loss"][:, 1, 0].tolist(), slope_5_20GHz=p_hf,
               C=st.C[0, 0], G_1GHz=st.G[0, 0], L_ext=st.L[0, 0], R_dc_exact=Rdc_ex)
    return ok, out


def main():
    ok_a, out_a = part_a()
    ok_b, out_b = part_b()
    ok = ok_a + ok_b
    (ROOT / "out" / "check_04.json").write_text(json.dumps(dict(wire=out_a, microstrip=out_b, passed=all(ok)),
                                                           indent=1, default=float))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
