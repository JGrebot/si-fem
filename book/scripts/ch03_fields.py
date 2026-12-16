"""Chapter 3, microstrip potential map and mesh pictures (w/h = 1, eps_r = 4.4, strip at 1 V, grounded box 640 h).

Writes
  ch03_potential_map.dat       phi on a 81 x 41 grid, x/h in [-4, 4], y/h in [0, 4] (rows of constant y, blank
                               line between rows: pgfplots mesh format), linear interpolation of the P1 solution;
  ch03_potential_contours.dat  contour lines phi = 0.05, 0.15, ..., 0.95 of the P1 solution itself (x/h, y/h,
                               level; blank line between segments, read with empty line=jump);
                               each connected contour piece is written separately (split at MOVETO codes)
  ch03_mesh_far.pdf, ch03_mesh_edge.pdf, ch03_mesh_tip.pdf
                               pictures (vector, no text) of the default mesh (refine = 1) in three nested
                               windows around the right strip edge at x/h = 0.5, to show the geometric grading.
Run on the desktop:  sh tools/remote.sh python book/scripts/ch03_fields.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
import numpy as np

from ch03_common import BOX, DATA, EPS_R, H_SUB, ROOT
from sifem import mesh2d, rlgc_static

# potential on a fine mesh
mesh = mesh2d.microstrip(H_SUB, H_SUB, box=(BOX, BOX), refine=0.25)
r = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": EPS_R}, ["strip1"], ["ground", "walls"])
x, y = mesh.nodes[:, 0] / H_SUB, mesh.nodes[:, 1] / H_SUB
tri = mtri.Triangulation(x, y, mesh.tris)
interp = mtri.LinearTriInterpolator(tri, r.phi[:, 0])
gx, gy = np.linspace(-4, 4, 81), np.linspace(0, 4, 41)
with open(DATA / "ch03_potential_map.dat", "w") as fh:
    fh.write("x y phi\n")
    for yy in gy:
        vals = interp(gx, np.full_like(gx, yy))
        for xx, v in zip(gx, np.ma.filled(vals, np.nan)):
            fh.write(f"{xx:.4f} {yy:.4f} {v:.5f}\n")
        fh.write("\n")
fig, ax = plt.subplots()
levels = np.arange(0.05, 1.0, 0.1)
cs = ax.tricontour(tri, r.phi[:, 0], levels=levels)


def connected_pieces(path):
    """Split a matplotlib Path into its connected polylines at every MOVETO code (one path may hold several
    separate contour curves of the same level: joining them gives spurious straight segments)."""
    verts, codes = path.vertices, path.codes
    if codes is None:
        return [verts]
    starts = list(np.flatnonzero(codes == path.MOVETO)) + [len(verts)]
    pieces = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        piece = verts[s0:s1].copy()
        if codes[s1 - 1] == path.CLOSEPOLY:
            piece[-1] = piece[0]
        pieces.append(piece)
    return pieces


if hasattr(cs, "get_paths") and len(cs.get_paths()) == len(cs.levels):   # matplotlib >= 3.8: one path per level
    level_paths = [[pth] for pth in cs.get_paths()]
else:                                                                     # older: one collection per level
    level_paths = [coll.get_paths() for coll in cs.collections]
nseg = 0
with open(DATA / "ch03_potential_contours.dat", "w") as fh:
    fh.write("x y phi\n")
    for lev, paths in zip(cs.levels, level_paths):
        for pth in paths:
            for seg in connected_pieces(pth):
                keep = (np.abs(seg[:, 0]) <= 4.0) & (seg[:, 1] <= 4.0)
                # split into runs of consecutive points inside the window (a contour may leave and re-enter it)
                breaks = np.flatnonzero(np.diff(keep.astype(int))) + 1
                for run in np.split(np.arange(len(seg)), breaks):
                    if not keep[run[0]] or len(run) < 2:
                        continue
                    part = seg[run]
                    # thin out: at most one point per 0.02 h of arc length
                    d = np.r_[0, np.cumsum(np.hypot(*np.diff(part, axis=0).T))]
                    idx = np.unique(np.r_[np.searchsorted(d, np.arange(0, d[-1], 0.02)), len(part) - 1])
                    for q in part[idx]:
                        fh.write(f"{q[0]:.4f} {q[1]:.4f} {lev:.2f}\n")
                    fh.write("\n")
                    nseg += 1
print("potential map and", nseg, "contour segments written")

# mesh windows (default mesh)
coarse = mesh2d.microstrip(H_SUB, H_SUB, box=(BOX, BOX), refine=1.0)
print("default mesh nodes:", coarse.n_nodes)
p = coarse.nodes / H_SUB
e = np.sort(coarse.tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
e = np.unique(e, axis=0)
# Mesh windows: (xmin, xmax, ymin, ymax, zoom square of the next window). Drawn by matplotlib as small vector PDFs
# without text (labels are set by LaTeX): a few thousand edges per panel exceed TeX's memory in pgfplots.
windows = {"far": (-1.1, 1.1, 0.0, 2.2, 0.08), "edge": (0.42, 0.58, 0.92, 1.08, 0.0015),
           "tip": (0.4985, 0.5015, 0.9985, 1.0015, None)}
segs = p[e]
for name, (x0, x1, y0, y1, zoom) in windows.items():
    m = ((segs[:, :, 0] >= x0 - (x1 - x0)) & (segs[:, :, 0] <= x1 + (x1 - x0))
         & (segs[:, :, 1] >= y0 - (y1 - y0)) & (segs[:, :, 1] <= y1 + (y1 - y0))).any(axis=1)
    fig = plt.figure(figsize=(1.9, 1.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(LineCollection(segs[m], colors=[(0.0, 0.36, 0.57)], linewidths=0.18))
    ax.plot([-0.5, 0.5], [1, 1], color=(0.73, 0.49, 0.0), lw=2.4, solid_capstyle="butt")
    if zoom:
        ax.add_patch(plt.Rectangle((0.5 - zoom, 1 - zoom), 2 * zoom, 2 * zoom, fill=False, ec=(0.85, 0.0, 0.0),
                                   lw=1.2, zorder=5))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("0.45")
        sp.set_linewidth(0.6)
    fig.savefig(DATA / f"ch03_mesh_{name}.pdf")
    plt.close(fig)
    print(f"mesh window {name}: {m.sum()} edges drawn")
