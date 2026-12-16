r"""Triangle meshes of transmission-line cross-sections, built with the Gmsh Python API.

What this module does
---------------------
A cross-section is a set of named 2D pieces: dielectrics (``air``, ``substrate``, ...) and conductors (``inner``,
``strip1``, ...). Conductors are either areas (a strip of thickness t > 0, the inner disk of a coax) or curves (a
strip of zero thickness). We build the pieces with Gmsh's OpenCASCADE kernel, glue them with a boolean *fragment*
(so that every interface becomes a shared curve and the mesh is conforming across it), mesh with linear triangles,
and return plain numpy arrays in a `Mesh2D`:

- ``nodes`` (N, 2) coordinates in metres, ``tris`` (M, 3) node indices (counter-clockwise);
- ``region`` (M,) an integer tag per triangle, with ``regions`` the name -> tag map;
- ``curves`` a dict name -> (K, 2) array of boundary edges (two node indices each): the surface of each conductor
  (its name), the outer boundary pieces (``outer`` for the coax shield, ``ground`` and ``walls`` for the box).

Conductor interiors are left out of the mesh by default (electrostatics never needs them: the potential inside a
conductor is a known constant). With ``mesh_conductors=True`` they are meshed and tagged with the conductor's name,
which the eddy-current solver (current flows inside the conductors) will need.

Overlaps are resolved by priority: a piece listed later wins over earlier ones (the box is listed first, the
substrate next, the strips last), so a strip cut out of the air is not also counted as air.

Curved boundaries and the order of accuracy
-------------------------------------------
Gmsh places the boundary nodes of a circle *on* the circle, but a P1 (linear) element only sees the straight chord
between two nodes: the computational domain is an inscribed polygon. For a chord of length h on a circle of radius
r, the gap between arc and chord is about h^2/(8r), so the polygon differs from the disk by O(h^2) in area and in
its "capacitance radius". The P1 energy error on a smooth problem is also O(h^2) (the energy error is the square of
the O(h) gradient error), so the geometry error does not lower the order of the capacitance: both are second order.
"Snapping" nodes to the circle therefore buys nothing here (they already are on it); to beat O(h^2) one would need
curved (isoparametric) elements *and* higher-order shape functions. The two O(h^2) errors have opposite signs for
a coax: the discrete energy is too large, i.e. C too large; the polygon error is negative, because the inscribed
inner polygon is too small (C too small), and although the inscribed outer polygon is also too small (C too large),
the inner effect dominates (the field is strongest at r = a). So they cancel to a large extent; check_01 measures
each part (both second order) and the net error.

Mesh size
---------
``coax`` and ``layered_coax`` use a uniform target size ``h``. The strip builders grade the mesh towards the strip:
the target size at distance d from a strip edge (corner) is ``h_edge + grade*d``, at distance d from the rest of the
strip surface ``h_strip + grade*d``, capped at ``h_max``. The charge density of a thin strip is singular at its edges (the
potential behaves like r^{1/2} there), so uniform refinement would converge only at first order in h. Near an edge
the size grows linearly with distance (h ~ grade * r), i.e. the element layers are geometric; for a singularity
r^s, P1 needs h ~ r^{1-s} to recover the O(h^2) energy error of a smooth problem, and h ~ r (more refined than
that) does it with a logarithmic number of extra layers, so h_edge can be tiny (default width * 1e-4) at little
cost. All sizes, and the growth rate, scale together with the factor ``refine``.

Meshes for the skin effect (`eddy`)
-----------------------------------
The current in a good conductor lives in a layer a few skin depths delta thick under its surface, and P1 needs
elements a fraction of delta *across* that layer (see `eddy`). ``round_wire`` grades a Gmsh mesh towards the
circle r = a with the exact distance |r - a| (size h_surf + grade |r - a|). ``strip_over_ground`` (thick strip over
a ground plane of finite thickness) uses no Gmsh: a tensor-product grid graded in x towards the strip's side faces
and in y towards every horizontal conductor face (``graded_coords``), each rectangle cut into two right triangles.
Its elements are thin across the layers and long along them; P1 interpolation tolerates such large aspect ratios
because no angle exceeds 90 degrees (the maximum-angle condition), so the cost is a few hundred grid lines per
direction instead of millions of isotropic triangles.

No code is reused from ``~/dev/helmholtz-waveguide`` here (that code uses tensor-product finite-volume grids).
"""
from dataclasses import dataclass, field

import gmsh
import numpy as np


@dataclass
class Mesh2D:
    """Linear triangle mesh with named regions and named boundary curves (SI units, metres)."""
    nodes: np.ndarray                     # (N, 2) float
    tris: np.ndarray                      # (M, 3) int, counter-clockwise
    region: np.ndarray                    # (M,) int region tag per triangle
    regions: dict                         # name -> tag
    curves: dict = field(default_factory=dict)   # name -> (K, 2) int edges
    conductors: tuple = ()                # names of the conductors (curves, and regions if meshed)

    @property
    def n_nodes(self):
        return len(self.nodes)

    def curve_nodes(self, name):
        """Sorted unique node indices on the named curve (empty if absent)."""
        e = self.curves.get(name)
        return np.unique(e) if e is not None and len(e) else np.zeros(0, int)

    def region_nodes(self, name):
        """Sorted unique node indices of the triangles of the named region (empty if absent)."""
        if name not in self.regions:
            return np.zeros(0, int)
        return np.unique(self.tris[self.region == self.regions[name]])

    def conductor_nodes(self, name):
        """Every node held at the conductor's potential: its surface, plus its interior if it was meshed."""
        return np.union1d(self.curve_nodes(name), self.region_nodes(name))

    def edge_lengths(self):
        p = self.nodes[self.tris]
        return np.linalg.norm(p - np.roll(p, -1, axis=1), axis=2)

    def h(self):
        """Mesh size: the largest edge length."""
        return self.edge_lengths().max()


# ---------------------------------------------------------------------------------------------------------------------
# Generic builder
# ---------------------------------------------------------------------------------------------------------------------
def _build(make_pieces, size_callback, mesh_conductors, name_outer, verbose=False):
    """Run Gmsh: create pieces, fragment, size, mesh, and convert to a `Mesh2D`.

    make_pieces() -> list of (name, kind, dimtags) with kind 'dielectric' or 'conductor'; dimtags are OCC entities
        (dim 2 areas, or dim 1 curves for zero-thickness conductors). Later pieces win overlaps.
    size_callback(conductor_curves, conductor_points) -> sets up the mesh-size fields (called after synchronize).
    name_outer(curve_tag) -> name of an outer-boundary curve (e.g. 'ground' or 'walls').
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("xsec")
        occ = gmsh.model.occ
        pieces = make_pieces()
        flat = [(i, dt) for i, (_, _, dts) in enumerate(pieces) for dt in dts]
        dimtags = [dt for _, dt in flat]
        _, outmap = occ.fragment(dimtags[:1], dimtags[1:])
        occ.synchronize()

        # owner of each resulting entity = the last piece whose fragment contains it
        owner = {}
        for (i, _), out in zip(flat, outmap):
            for dt in out:
                owner[dt] = i if dt not in owner else max(owner[dt], i)
        surf_owner = {t: i for (d, t), i in owner.items() if d == 2}

        all_surfs = [(2, t) for t in surf_owner]
        outer = {abs(t) for _, t in gmsh.model.getBoundary(all_surfs, combined=True, oriented=False)}

        curves = {}          # name -> set of curve tags
        cond_names = []
        for i, (name, kind, _) in enumerate(pieces):
            if kind != "conductor":
                continue
            cond_names.append(name)
            mine = [dt for dt, j in owner.items() if j == i]
            surfs = [dt for dt in mine if dt[0] == 2]
            tags = {t for d, t in mine if d == 1}
            if surfs:
                tags |= {abs(t) for _, t in gmsh.model.getBoundary(surfs, combined=True, oriented=False)}
            curves.setdefault(name, set()).update(tags)
        claimed = set().union(*curves.values()) if curves else set()
        for t in outer - claimed:
            curves.setdefault(name_outer(t), set()).add(t)

        cond_curves = sorted(claimed)
        cond_points = sorted({abs(t) for _, t in gmsh.model.getBoundary([(1, c) for c in cond_curves],
                                                                        combined=False, oriented=False)})
        if not mesh_conductors:
            drop = [(2, t) for t, i in surf_owner.items() if pieces[i][1] == "conductor"]
            if drop:
                occ.remove(drop, recursive=False)
                occ.synchronize()
                surf_owner = {t: i for t, i in surf_owner.items() if (2, t) not in drop}

        for opt, val in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                         ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 6)):
            gmsh.option.setNumber(opt, val)
        size_callback(cond_curves, cond_points)
        gmsh.model.mesh.generate(2)

        # nodes
        ntags, coords, _ = gmsh.model.mesh.getNodes()
        xy = coords.reshape(-1, 3)[:, :2]
        index = np.full(int(ntags.max()) + 1, -1)
        index[ntags.astype(int)] = np.arange(len(ntags))

        # triangles, with region names
        names = []
        for i, (name, kind, _) in enumerate(pieces):
            if name not in names and (kind == "dielectric" or mesh_conductors) and i in surf_owner.values():
                names.append(name)
        regions = {n: k for k, n in enumerate(names)}
        tri_list, reg_list = [], []
        for t, i in surf_owner.items():
            types, _, enodes = gmsh.model.mesh.getElements(2, t)
            for ty, en in zip(types, enodes):
                if ty != 2:
                    raise RuntimeError(f"unexpected element type {ty}: only 3-node triangles are supported")
                tri = index[en.astype(int)].reshape(-1, 3)
                tri_list.append(tri)
                reg_list.append(np.full(len(tri), regions[pieces[i][0]]))
        tris = np.vstack(tri_list)
        region = np.concatenate(reg_list)

        # edges of the named curves
        edges = {}
        for name, tags in curves.items():
            el = []
            for t in sorted(tags):
                types, _, enodes = gmsh.model.mesh.getElements(1, t)
                for ty, en in zip(types, enodes):
                    if ty == 1:
                        el.append(index[en.astype(int)].reshape(-1, 2))
            edges[name] = np.vstack(el) if el else np.zeros((0, 2), int)
    finally:
        gmsh.finalize()

    # keep only nodes used by triangles; renumber
    used = np.unique(tris)
    new = np.full(len(xy), -1)
    new[used] = np.arange(len(used))
    tris = new[tris]
    for name in edges:
        e = new[edges[name]]
        edges[name] = e[(e >= 0).all(axis=1)]
    xy = xy[used]
    # orient counter-clockwise
    p = xy[tris]
    det = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    tris[det < 0] = tris[det < 0][:, [0, 2, 1]]
    return Mesh2D(nodes=xy, tris=tris, region=region, regions=regions, curves=edges, conductors=tuple(cond_names))


def _uniform_size(h):
    def cb(_curves, _points):
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    return cb


def _graded_size(h_edge, h_strip, grade, h_max):
    """size = min(h_max, h_edge + grade*d(edges), h_strip + grade*d(strip surface))."""
    def cb(curves, points):
        f = gmsh.model.mesh.field
        fp = f.add("Distance")
        f.setNumbers(fp, "PointsList", points)
        fc = f.add("Distance")
        f.setNumbers(fc, "CurvesList", curves)
        f.setNumber(fc, "Sampling", 200)
        m = f.add("MathEval")
        f.setString(m, "F", f"Min({h_max:.17g}, Min({h_edge:.17g} + {grade:.17g}*F{fp}, "
                            f"{h_strip:.17g} + {grade:.17g}*F{fc}))")
        f.setAsBackgroundMesh(m)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_edge)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
    return cb


# ---------------------------------------------------------------------------------------------------------------------
# Cross-sections
# ---------------------------------------------------------------------------------------------------------------------
def coax(a, b, h, shield_thickness=0.0, mesh_conductors=False, verbose=False):
    """Coaxial line: inner conductor radius a (conductor ``inner``), dielectric annulus a < r < b (``dielectric``),
    outer conductor at r = b (curve ``outer``; with ``shield_thickness`` > 0 an annulus conductor ``outer`` of that
    thickness). Uniform mesh size h."""
    def pieces():
        occ = gmsh.model.occ
        out = []
        if shield_thickness > 0:
            out.append(("outer", "conductor", [(2, occ.addDisk(0, 0, 0, b + shield_thickness, b + shield_thickness))]))
        out.append(("dielectric", "dielectric", [(2, occ.addDisk(0, 0, 0, b, b))]))
        out.append(("inner", "conductor", [(2, occ.addDisk(0, 0, 0, a, a))]))
        return out
    return _build(pieces, _uniform_size(h), mesh_conductors, lambda t: "outer", verbose)


def layered_coax(a, b, h, split="radial", rm=None, verbose=False):
    """Coax with two dielectric regions ``d1`` and ``d2`` (materials are assigned by name in `rlgc_static`), inner
    conductor radius a (``inner``, not meshed), outer conductor curve ``outer`` at r = b. Uniform mesh size h.

    split="radial":  ``d1`` for a < r < rm, ``d2`` for rm < r < b (concentric layers; the circle r = rm is meshed).
    split="angular": ``d1`` for y > 0, ``d2`` for y < 0 (half-and-half; the segments y = 0 are meshed).
    Exact references for both are in check_01 (series and parallel combinations of capacitors)."""
    if split == "radial":
        if rm is None or not a < rm < b:
            raise ValueError("split='radial' needs a < rm < b")

        def pieces():
            occ = gmsh.model.occ
            return [("d2", "dielectric", [(2, occ.addDisk(0, 0, 0, b, b))]),
                    ("d1", "dielectric", [(2, occ.addDisk(0, 0, 0, rm, rm))]),
                    ("inner", "conductor", [(2, occ.addDisk(0, 0, 0, a, a))])]
    elif split == "angular":
        def pieces():
            occ = gmsh.model.occ
            upper = occ.intersect([(2, occ.addRectangle(-2 * b, 0, 0, 4 * b, 2 * b))],
                                  [(2, occ.addDisk(0, 0, 0, b, b))])[0]
            return [("d2", "dielectric", [(2, occ.addDisk(0, 0, 0, b, b))]),
                    ("d1", "dielectric", upper),
                    ("inner", "conductor", [(2, occ.addDisk(0, 0, 0, a, a))])]
    else:
        raise ValueError(f"split must be 'radial' or 'angular', not {split!r}")
    return _build(pieces, _uniform_size(h), False, lambda t: "outer", verbose)


def strips_on_substrate(strips, h_sub, t=0.0, box=None, h_edge=None, h_strip=None, grade=0.25, h_max=None,
                        refine=1.0, mesh_conductors=False, verbose=False):
    """Strips on a grounded substrate, inside a closed box.

    strips: list of (x_centre, width); the strips are named ``strip1``, ``strip2``, ...
    h_sub: substrate thickness. The ground plane is the box bottom y = 0 (curve ``ground``); the substrate fills
        0 < y < h_sub across the whole box (region ``substrate``), air above (region ``air``).
    t: strip thickness (0: zero-thickness strips, meshed as curves embedded in the mesh).
    box: (width, height) of the box, centred on x = 0, from y = 0; its sides and top are the curve ``walls``
        (the solver chooses grounded or zero-flux walls). Default (60 h_sub, 60 h_sub) widened to fit the strips.
    Mesh sizes (all multiplied by ``refine``, so that refine = 1/2 halves every element): h_edge at strip edges
        (default min width * 1e-4), h_strip on the strip surface (default min width / 20), growth ``grade`` per unit
        distance, cap h_max (default box width / 20).
    """
    wmin = min(w for _, w in strips)
    xr = max(abs(x) + w / 2 for x, w in strips)
    if box is None:
        box = (max(60 * h_sub, 2 * xr + 40 * h_sub), 60 * h_sub)
    bw, bh = box
    h_edge = (h_edge or wmin * 1e-4) * refine
    h_strip = (h_strip or wmin / 20) * refine
    h_max = (h_max or bw / 20) * refine
    grade = grade * refine

    def pieces():
        occ = gmsh.model.occ
        out = [("air", "dielectric", [(2, occ.addRectangle(-bw / 2, 0, 0, bw, bh))]),
               ("substrate", "dielectric", [(2, occ.addRectangle(-bw / 2, 0, 0, bw, h_sub))])]
        for k, (x, w) in enumerate(strips, 1):
            if t > 0:
                dt = [(2, occ.addRectangle(x - w / 2, h_sub, 0, w, t))]
            else:
                p0, p1 = occ.addPoint(x - w / 2, h_sub, 0), occ.addPoint(x + w / 2, h_sub, 0)
                dt = [(1, occ.addLine(p0, p1))]
            out.append((f"strip{k}", "conductor", dt))
        return out

    def name_outer(tag):
        _, y, _ = gmsh.model.occ.getCenterOfMass(1, tag)
        return "ground" if abs(y) < 1e-6 * bh else "walls"

    return _build(pieces, _graded_size(h_edge, h_strip, grade, h_max), mesh_conductors, name_outer, verbose)


def microstrip(w, h_sub, t=0.0, **kw):
    """Single microstrip of width w on a substrate of thickness h_sub (conductor ``strip1``); see
    `strips_on_substrate` for the box and mesh options."""
    return strips_on_substrate([(0.0, w)], h_sub, t, **kw)


def coupled_microstrip(w, s, h_sub, t=0.0, **kw):
    """Symmetric coupled pair: two strips of width w, edge-to-edge gap s (conductors ``strip1`` left, ``strip2``
    right); see `strips_on_substrate`."""
    x = (w + s) / 2
    return strips_on_substrate([(-x, w), (x, w)], h_sub, t, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# Meshes for the eddy-current (skin-effect) solver, `eddy.py`
# ---------------------------------------------------------------------------------------------------------------------
def round_wire(a, b, h_surf, grade=0.05, h_max=None, verbose=False):
    """Round wire of radius a (conductor region and curve ``wire``) in an air disk of radius b (region ``air``,
    outer curve ``outer``), conductor interior meshed, for skin-effect computations.

    The current crowds into a layer of a few skin depths delta under r = a, so the mesh is graded towards that
    circle: target size h_surf + grade * |r - a| (the exact distance to the circle, not a sampled one), capped at
    h_max (default b / 10). Inside the wire the elements grow towards the centre, outside towards r = b.
    """
    h_max = h_max or b / 10

    def pieces():
        occ = gmsh.model.occ
        return [("air", "dielectric", [(2, occ.addDisk(0, 0, 0, b, b))]),
                ("wire", "conductor", [(2, occ.addDisk(0, 0, 0, a, a))])]

    def size(_curves, _points):
        f = gmsh.model.mesh.field
        m = f.add("MathEval")
        f.setString(m, "F", f"Min({h_max:.17g}, {h_surf:.17g} + {grade:.17g}*Abs(Sqrt(x*x + y*y) - {a:.17g}))")
        f.setAsBackgroundMesh(m)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_surf)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)

    return _build(pieces, size, True, lambda t: "outer", verbose)


def graded_coords(lo, hi, breaks, fine, h_fine, grade, h_max, h_mid=None, mid=()):
    """1D grid on [lo, hi] containing every point of ``breaks``, with local size
    s(x) = min(h_max, h_fine + grade * dist(x, fine), h_mid + grade * dist(x, mid intervals)).

    Points are placed uniformly in the stretched coordinate xi(x) = integral dx / s(x) (computed numerically on a
    sample that is geometric near the fine points), separately on each interval between consecutive breaks, so a
    break is always a grid line. ``mid`` is a list of (x0, x1) intervals where the size is at most h_mid."""
    fine = np.asarray(fine, float)
    breaks = np.unique(np.concatenate([[lo, hi], np.asarray(breaks, float)]))
    L = hi - lo

    def s(x):
        out = np.minimum(h_max, h_fine + grade * np.min(np.abs(x[:, None] - fine[None, :]), axis=1))
        for x0, x1 in mid:
            d = np.maximum(0.0, np.maximum(x0 - x, x - x1))
            out = np.minimum(out, h_mid + grade * d)
        return out

    off = h_fine * np.logspace(-2, np.log10(L / h_fine), 2000)
    sample = np.concatenate([np.linspace(lo, hi, 20001)] + [p + off for p in fine] + [p - off for p in fine]
                            + [breaks])
    sample = np.unique(sample[(sample >= lo) & (sample <= hi)])
    inv = 1.0 / s(sample)
    xi = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(sample))])
    pts = [np.array([lo])]
    for p0, p1 in zip(breaks[:-1], breaks[1:]):
        x0, x1 = np.interp([p0, p1], sample, xi)
        n = max(1, int(np.ceil(x1 - x0)))
        pts.append(np.interp(np.linspace(x0, x1, n + 1)[1:], xi, sample))
        pts[-1][-1] = p1
    return np.concatenate(pts)


def _tensor_mesh(xs, ys, region_of):
    """Triangulate the tensor grid xs x ys (each rectangle cut along one diagonal). region_of(xc, yc) -> name of
    the region at the rectangle centre. Returns a `Mesh2D` with ``curves``: each region's boundary edges that it
    shares with another region (named after a conductor region if one side is a conductor) and ``walls``
    (the outer boundary)."""
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange(nx * ny).reshape(nx, ny)
    v00, v10, v11, v01 = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    xc = (0.5 * (xs[:-1] + xs[1:]))[:, None] * np.ones((1, ny - 1))
    yc = np.ones((nx - 1, 1)) * (0.5 * (ys[:-1] + ys[1:]))[None, :]
    names = np.asarray(region_of(xc.ravel(), yc.ravel()))
    tris = np.vstack([np.column_stack([v00, v10, v11]), np.column_stack([v00, v11, v01])])
    names = np.concatenate([names, names])
    uniq = list(dict.fromkeys(names.tolist()))
    regions = {n: k for k, n in enumerate(uniq)}
    region = np.array([regions[n] for n in names])
    return nodes, tris, region, regions


def strip_over_ground(w, h_sub, t, t_gnd, box, h_skin, w_gnd=None, grade=0.15, h_max=None, h_mid=None, refine=1.0):
    """Thick microstrip over a ground plane of finite thickness, both meshed as conductors, on a tensor-product grid
    (structured, no Gmsh), for skin- and proximity-effect computations.

    Geometry (metres): ground plane ``ground_plane`` = [-w_gnd/2, w_gnd/2] x [-t_gnd, 0] (default w_gnd = W/2, so
    that it does not touch the boundary); substrate ``substrate`` = [-W/2, W/2] x [0, h_sub]; strip ``strip1`` = [-w/2, w/2] x [h_sub, h_sub + t];
    ``air`` elsewhere. box = (W, H): the domain is [-W/2, W/2] x [-H/2, H/2 + h_sub] (air also below the ground),
    outer boundary curve ``walls``.

    Why a tensor grid: the current lives in layers a skin depth thick along the conductor faces. A structured grid
    graded in x towards the strip edges and in y towards the faces y = -t_gnd, 0, h_sub, h_sub + t gives elements
    that are thin across a layer (size h_skin) but long along it: right triangles of large aspect ratio, which P1
    tolerates (the interpolation error is controlled by the largest angle, here 90 degrees). An isotropic mesh with
    the same normal resolution would need orders of magnitude more elements. Sizes: h_skin at those lines, growing
    by ``grade`` per unit distance, at most h_mid across the strip width (default w / 40) and h_max (default W / 30)
    far away; all sizes and the growth rate scale with ``refine``.
    """
    W, H = box
    w_gnd = w_gnd or W / 2
    h_max = (h_max or W / 30) * refine
    h_mid = (h_mid or w / 40) * refine
    h_skin, grade = h_skin * refine, grade * refine
    xs = graded_coords(-W / 2, W / 2, [-w_gnd / 2, -w / 2, w / 2, w_gnd / 2], [-w / 2, w / 2], h_skin, grade, h_max,
                       h_mid, [(-w / 2, w / 2)])
    yl = [-t_gnd, 0.0, h_sub, h_sub + t]
    ys = graded_coords(-H / 2, H / 2 + h_sub, yl, yl, h_skin, grade, h_max)

    def region_of(x, y):
        out = np.full(len(x), "air", dtype=object)
        out[(y > 0) & (y < h_sub)] = "substrate"
        out[(np.abs(x) < w_gnd / 2) & (y > -t_gnd) & (y < 0)] = "ground_plane"
        out[(np.abs(x) < w / 2) & (y > h_sub) & (y < h_sub + t)] = "strip1"
        return out

    nodes, tris, region, regions = _tensor_mesh(xs, ys, region_of)
    conductors = ("strip1", "ground_plane")
    # boundary edges: the outer boundary ("walls") and every conductor's surface
    e = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owner = np.repeat(region, 3)
    key = e[:, 0] * len(nodes) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key_s, e_s, own_s = key[order], e[order], owner[order]
    first = np.r_[True, key_s[1:] != key_s[:-1]]
    cnt = np.diff(np.r_[np.nonzero(first)[0], len(key_s)])
    starts = np.nonzero(first)[0]
    curves = {"walls": e_s[starts[cnt == 1]]}
    pair = starts[cnt == 2]
    ra, rb = own_s[pair], own_s[pair + 1]
    for c in conductors:
        tag = regions[c]
        curves[c] = e_s[pair[(ra == tag) != (rb == tag)]]
    return Mesh2D(nodes=nodes, tris=tris, region=region, regions=regions, curves=curves, conductors=conductors)
