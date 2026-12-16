"""Chapter 5, thick microstrip over a finite copper ground: R(f), L(f), loss split, current distributions, |J| maps.

Same cross-section as part B of checks/check_04_skin_limits.py: strip w = 1 mm, t = 35 um, substrate h = 0.5 mm
(eps_r = 4.4, tan_d = 0.02 at 1 GHz), ground plane 25 mm wide and 35 um thick, both copper (5.8e7 S/m), box
50 mm x 50 mm with A = 0 on it, +1 A on the strip returning in the ground. Tensor-product mesh
`mesh2d.strip_over_ground` with h_skin = delta(20 GHz)/2 x refine, grade 0.3 x refine. This script uses
refine = 0.5, the middle level of check 4 (the check's sweep and RLGC table use refine = 0.25, four times as many
nodes); at 20 GHz the two differ by 0.4 % in R and 0.1 % in L (check 4 output), invisible in the plots.

Outputs (figures/data/):
  ch05_ms_rl.dat         f, R, L, loss in strip and in ground (Ohm/m per A^2), R_s/w (a crude estimate)
  ch05_ms_sheet.dat      x/w and the sheet current K(x) = integral J dy (|K| w / I) on the strip and the ground,
                         at 10 kHz, 1 MHz, 1 GHz, 20 GHz; and the perfect-conductor image estimate for the ground
  ch05_ms_J_<f>.png      |J| in the right half of the strip (x from 0 to 0.55 mm, y over the thickness),
                         log colour scale, no text (axes added by pgfplots); f = 10MHz, 1GHz, 20GHz
  ch05_ms_numbers.txt    mesh size, static C, G, L_ext, the cancellation in the current constraint at 20 GHz
Run on the desktop:  sh tools/remote.sh python book/scripts/ch05_microstrip.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from ch03_common import DATA, write_table
from sifem import eddy, mesh2d, rlgc_static

SIGMA = 5.8e7
W_S, H_SUB, T, T_G, EPS_R, TAN_D = 1e-3, 0.5e-3, 35e-6, 35e-6, 4.4, 0.02
BOX = 100 * H_SUB
W_G = BOX / 2
D20 = eddy.skin_depth(20e9, SIGMA)
REF = 0.5
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
lines = []


def say(s):
    print(s)
    lines.append(s)


mesh = mesh2d.strip_over_ground(W_S, H_SUB, T, T_G, (BOX, BOX), h_skin=D20 / 2, w_gnd=W_G, grade=0.3, refine=REF)
s = eddy.EddySolver(mesh, {"strip1": SIGMA, "ground_plane": SIGMA})
xs, ys = np.unique(mesh.nodes[:, 0]), np.unique(mesh.nodes[:, 1])
say(f"mesh refine {REF}: {mesh.n_nodes} nodes ({len(xs)} x {len(ys)} grid lines), {len(mesh.tris)} triangles; "
    f"h_skin = {D20 / 2 * REF * 1e6:.3f} um = delta(20 GHz)/{2 / REF:.0f}")
ins = (ys > H_SUB) & (ys < H_SUB + T)
say(f"  grid lines across the strip thickness: {ins.sum() + 2}; across the ground thickness: "
    f"{((ys > -T_G) & (ys < 0)).sum() + 2}; across the strip width: {((xs > -W_S / 2) & (xs < W_S / 2)).sum() + 2}")
say(f"  smallest / largest x spacing {np.diff(xs).min() * 1e6:.3f} / {np.diff(xs).max() * 1e3:.2f} mm, "
    f"largest aspect ratio of a triangle {np.max(np.diff(xs)) / np.min(np.diff(ys)):.0f} (bound)")

# ---------------------------------------------------------------- frequency sweep
freqs = np.unique(np.concatenate([[0.0], np.geomspace(1e3, 1e9, 25), np.arange(1, 21) * 1e9]))
sw = eddy.rl_sweep(s, freqs, ["strip1"], "ground_plane")
rows = []
for i, f in enumerate(freqs):
    rs_w = 1 / (SIGMA * eddy.skin_depth(f, SIGMA) * W_S) if f > 0 else 0.0
    rows.append([f, sw["R"][i, 0, 0], sw["L"][i, 0, 0] * 1e9, sw["loss"][i, 0, 0], sw["loss"][i, 1, 0], rs_w])
write_table("ch05_ms_rl.dat", ["f", "R", "L", "Rstrip", "Rgnd", "Rsw"], rows)
for f in (0, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 2e10):
    i = np.argmin(abs(freqs - f))
    say(f"  f = {freqs[i]:8.0e}: R = {sw['R'][i, 0, 0]:8.4f} Ohm/m (strip {sw['loss'][i, 0, 0]:.4f}, ground "
        f"{sw['loss'][i, 1, 0]:.4f}, strip share {sw['loss'][i, 0, 0] / sw['R'][i, 0, 0] * 100:.1f} %), "
        f"L = {sw['L'][i, 0, 0] * 1e9:.3f} nH/m")
hf = freqs >= 5e9
say(f"  slope dlogR/dlogf 5-20 GHz: {np.polyfit(np.log(freqs[hf]), np.log(sw['R'][hf, 0, 0]), 1)[0]:.4f}")
say(f"  DC: strip 1/(sigma w t) = {1 / (SIGMA * W_S * T):.4f}, ground 1/(sigma w_g t_g) = {1 / (SIGMA * W_G * T_G):.4f}")

smesh = mesh2d.microstrip(W_S, H_SUB, t=T, box=(BOX, BOX / 2), refine=0.25)
st = rlgc_static.rlgc_static(smesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"], 1e9,
                             tan_d={"substrate": TAN_D})
say(f"  static: C = {st.C[0, 0] * 1e12:.3f} pF/m, G(1 GHz) = {st.G[0, 0] * 1e3:.3f} mS/m, "
    f"L_ext = {st.L[0, 0] * 1e9:.3f} nH/m, Z0 = {st.Z0:.3f} Ohm, eps_eff = {st.eps_eff:.4f}")
i20 = np.argmin(abs(freqs - 2e10))
say(f"  L(20 GHz) - L_ext = {(sw['L'][i20, 0, 0] - st.L[0, 0]) * 1e9:.3f} nH/m; R/omega at 20 GHz = "
    f"{sw['R'][i20, 0, 0] / (4e10 * np.pi) * 1e9:.3f} nH/m")

# ---------------------------------------------------------------- sheet currents K(x) = integral J dy
cols = [("strip1", H_SUB, H_SUB + T, W_S / 2), ("ground_plane", -T_G, 0.0, W_G / 2)]
xg = mesh.nodes[:, 0].reshape(len(xs), len(ys))
prof_f = [1e4, 1e6, 1e9, 2e10]
K = {}
for f in prof_f:
    sol = s.solve(f, np.array([1.0, -1.0]))
    J = s.current_density(sol)[:, 0].reshape(len(xs), len(ys))
    for name, y0, y1, half in cols:
        jy = (ys >= y0) & (ys <= y1)
        kx = TRAPZ(J[:, jy], ys[jy], axis=1)
        kx[np.abs(xs) > half] = np.nan
        K[(name, f)] = kx
xi = np.abs(xs) <= 5e-3
img = -(1 / (np.pi * W_S)) * (np.arctan((xs + W_S / 2) / H_SUB) - np.arctan((xs - W_S / 2) / H_SUB))
rows = []
for j in np.nonzero(xi)[0]:
    r = [xs[j] / W_S]
    for f in prof_f:
        for name, *_ in cols:
            v = K[(name, f)][j]
            r.append(abs(v) * W_S if np.isfinite(v) else np.nan)
    r.append(abs(img[j]) * W_S)
    rows.append(r)
hdr = ["x"] + [f"{n}{int(round(np.log10(f)))}" for f in prof_f for n in ("s", "g")] + ["img"]
write_table("ch05_ms_sheet.dat", hdr, [[("nan" if not np.isfinite(v) else v) for v in r] for r in rows], fmt="%s")
for f in prof_f:
    ks, kg = K[("strip1", f)], K[("ground_plane", f)]
    c = np.argmin(np.abs(xs))
    say(f"  f = {f:.0e}: strip |K| w/I centre {abs(ks[c]) * W_S:.3f}, max {np.nanmax(np.abs(ks)) * W_S:.3f}; ground "
        f"|K| w/I under the centre {abs(kg[c]) * W_S:.4f}, at x = 5 mm "
        f"{abs(kg[np.argmin(np.abs(xs - 5e-3))]) * W_S:.4f}; image estimate centre {abs(img[c]) * W_S:.4f}")

# ---------------------------------------------------------------- |J| maps in the strip
jdc = 1 / (W_S * T)
tri_s = mesh.tris[mesh.region == mesh.regions["strip1"]]
cen = mesh.nodes[tri_s].mean(axis=1)
tri_s = tri_s[cen[:, 0] > -0.02e-3]
for f, tag in ((1e7, "10MHz"), (1e9, "1GHz"), (2e10, "20GHz")):
    sol = s.solve(f, np.array([1.0, -1.0]))
    J = np.abs(s.current_density(sol)[:, 0]) / jdc
    val = np.log10(np.maximum(J[tri_s].mean(axis=1), 1e-12))
    say(f"  map {tag}: log10(|J|/J_dc) from {val.min():.2f} to {val.max():.2f}; delta = "
        f"{eddy.skin_depth(f, SIGMA) * 1e6:.2f} um")
    fig = plt.figure(figsize=(6.0, 1.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.tripcolor(mesh.nodes[:, 0] * 1e3, (mesh.nodes[:, 1] - H_SUB) * 1e6, tri_s, facecolors=val, cmap="viridis",
                 norm=Normalize(vmin=-3.0, vmax=3.0), rasterized=True, edgecolors="none")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, T * 1e6)
    ax.set_axis_off()
    fig.savefig(DATA / f"ch05_ms_J_{tag}.png", dpi=250)
    plt.close(fig)

# ---------------------------------------------------------------- the cancellation in the current constraint
sol = s.solve(2e10, np.array([[1.0], [-1.0]]))
w = 2 * np.pi * 2e10
Gu = s.G * sol.u[:, 0]
BA = 1j * w * (s.B.T @ sol.A[:, 0])
say(f"  20 GHz constraint, strip: |G u| = {abs(Gu[0]):.3e} A, |j w b^T A| = {abs(BA[0]):.3e} A, "
    f"difference {Gu[0] - BA[0]:.6f} A; ground: |G u| = {abs(Gu[1]):.3e}, difference {Gu[1] - BA[1]:.6f}")
z0 = s.impedance(2e10, ["strip1"], "ground_plane")
z2 = s.impedance(2e10, ["strip1"], "ground_plane", refine=2)
for lab, z in (("plain float64", z0), ("2 steps of mixed-precision refinement", z2)):
    say(f"  {lab}: |Z_u - Z_energy(assembled)|/|Z| = {abs(z['Z_energy'][0, 0] - z['Z'][0, 0]) / abs(z['Z'][0, 0]):.2e}, "
        f"element-wise long double {abs(z['Z_energy_el'][0, 0] - z['Z'][0, 0]) / abs(z['Z'][0, 0]):.2e}, "
        f"R_u = {z['Z'][0, 0].real:.9f}, R_loss = {z['R_loss'][0]:.9f}")
(DATA / "ch05_ms_numbers.txt").write_text("\n".join(lines) + "\n")
