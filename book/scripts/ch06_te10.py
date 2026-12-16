"""Chapter 6, the WR42 TE10 mode at 20 GHz: field map, arrows and the profile against sin(pi x / a).

ch06_te10_map.dat     |E_t| (V/m) at P = 1 W on a 64 x 26 grid of cell centres, mesh n = 40 (as figure m2)
ch06_te10_arrows.dat  E_x, E_y on a coarse 11 x 5 grid (for a quiver plot)
ch06_te10_profile.dat E_y(x, b/2) on meshes n = 8 and n = 40, and the exact E0 sin(pi x / a), E0 from P = 1 W
Run:  sh tools/remote.sh python book/scripts/ch06_te10.py
"""
import numpy as np

from ch06_common import A_WG as a, B_WG as b, F_WG as f, ETA0, C0, kc_rect, wr42_mesh, write_table
from sifem.portmodes import PortMesh, solve_modes

k0 = 2 * np.pi * f / C0
beta = np.sqrt(k0**2 - kc_rect(1, 0)**2)
Zte = ETA0 * k0 / beta
E0 = np.sqrt(4 * Zte / (a * b))
vline = ((a / 2, 0.0), (a / 2, b))


def mode(n):
    mesh = PortMesh(*wr42_mesh(n))
    return solve_modes(mesh, f, 1, vline=vline)[0]


m40 = mode(40)
print(f"n = 40: beta = {m40.beta:.6f} (exact {beta:.6f}), P = {m40.power():.12f}, V = {m40.voltage():.6f} "
      f"(E0 b = {E0*b:.6f})")
nx, ny = 64, 26
xs, ys = (np.arange(nx) + 0.5) * a / nx, (np.arange(ny) + 0.5) * b / ny
rows = []
for y in ys:                                   # pgfplots matrix plot: x varies fastest
    pts = np.c_[xs, np.full(nx, y)]
    E, _ = m40.fields_at(pts)
    for x, e in zip(xs, E):
        rows.append([x * 1e3, y * 1e3, np.hypot(abs(e[0]), abs(e[1]))])
write_table("ch06_te10_map.dat", ["x", "y", "E"], rows)
rows = []
for y in (np.arange(5) + 0.5) * b / 5:
    pts = np.c_[(np.arange(11) + 0.5) * a / 11, np.full(11, y)]
    E, _ = m40.fields_at(pts)
    for (x, _y), e in zip(pts, E):
        rows.append([x * 1e3, y * 1e3, e[0].real, e[1].real])
write_table("ch06_te10_arrows.dat", ["x", "y", "Ex", "Ey"], rows)
# profile at mid-height; y = b/2 lies inside cells for n = 8 (ny = 3) and on a grid line for n = 40 (ny = 16);
# use y = 0.47 b so that both are evaluated inside triangles
m8 = mode(8)
xs = np.linspace(0, a, 401)
xs[0], xs[-1] = 1e-9 * a, a * (1 - 1e-9)
pts = np.c_[xs, np.full(len(xs), 0.47 * b)]
E8, _ = m8.fields_at(pts)
E40, _ = m40.fields_at(pts)
rows = [[x * 1e3, e8[1].real, e40[1].real, E0 * np.sin(np.pi * x / a)] for x, e8, e40 in zip(xs, E8, E40)]
write_table("ch06_te10_profile.dat", ["x", "Ey8", "Ey40", "exact"], rows)
print(f"E0 = {E0:.3f} V/m; max E_y n=8: {np.max(np.abs(E8[:, 1])):.2f}, n=40: {np.max(np.abs(E40[:, 1])):.2f}; "
      f"n=8 beta {m8.beta:.4f}; max |E_x| n=40 on profile {np.max(np.abs(E40[:, 0])):.3e}")
