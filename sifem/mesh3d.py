r"""Tetrahedral meshes for the 3D FEM (milestone M3): Gmsh geometry in, plain numpy arrays out.

What this module does
---------------------
``Mesh3D`` is the only mesh object the 3D solver (``sifem.fem3d``) sees: node coordinates, tetrahedra
with a region name (for materials), and the triangles of named surfaces (Gmsh physical surfaces, e.g.
a zero-thickness strip conductor inside the volume). From the tetrahedra it derives

* the global edge list ``edges`` (one row (A, B) with A < B per mesh edge) and ``tet_edges`` (the 6
  global edge numbers of every tetrahedron). Every tetrahedron's nodes are stored in increasing order,
  so its local edge (i, j), i < j, runs from the smaller to the larger global node: the local and
  global edge orientations always agree and no sign array is needed (the "sorted-vertex" trick);
* the boundary triangles (faces that belong to exactly one tetrahedron), with the owning tetrahedron,
  from which the solver builds PEC walls, PMC faces and waveport faces.

Boundary faces are selected geometrically (``select_plane``: all boundary triangles in a plane,
optionally inside a box or a predicate) or by Gmsh physical surface name (``surface``). Geometric
selection works for any orientation, so a rotated copy of a mesh (``transformed``) needs no new tags.

Gmsh is used in-process (Python API, OpenCASCADE kernel). ``generate(build, h)`` runs a user geometry
function and extracts the mesh; builders for the shapes of M3/M3b are below (``box_guide``,
``polygon_prism``). The mesh size is uniform (``h``) unless the build function sets a size field.
Lengths are in metres. No reused code.
"""
from dataclasses import dataclass, field

import numpy as np

# local edges of a tetrahedron (nodes sorted ascending): (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
# local faces: face k is opposite node k
TET_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def edge_keys(pairs, n_nodes):
    """Integer key A * n + B of edges given as (K, 2) arrays with A < B (for searchsorted lookups)."""
    pairs = np.asarray(pairs, np.int64)
    return pairs[..., 0] * np.int64(n_nodes) + pairs[..., 1]


@dataclass
class Mesh3D:
    """Tetrahedral mesh. ``nodes`` (N, 3) m; ``tets`` (M, 4) sorted rows; ``tet_region`` (M,) int index
    into ``regions`` (list of names); ``surfaces`` maps a physical-surface name to its triangles (K, 3)
    (sorted rows)."""
    nodes: np.ndarray
    tets: np.ndarray
    tet_region: np.ndarray
    regions: list
    surfaces: dict = field(default_factory=dict)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, float)
        self.tets = np.sort(np.asarray(self.tets, np.int64), axis=1)
        self.tet_region = np.asarray(self.tet_region, int)
        self.surfaces = {k: np.sort(np.asarray(v, np.int64), axis=1) for k, v in self.surfaces.items()}
        n = len(self.nodes)
        pairs = self.tets[:, TET_EDGES].reshape(-1, 2)
        keys = edge_keys(pairs, n)
        ukeys, inv = np.unique(keys, return_inverse=True)
        self.edge_key = ukeys                                   # sorted, for lookups
        self.edges = np.c_[ukeys // n, ukeys % n]
        self.tet_edges = inv.reshape(-1, 6)
        # boundary faces: triangles that occur once
        faces = self.tets[:, TET_FACES].reshape(-1, 3)          # already sorted (rows of sorted tet)
        fkey = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
        uf, first, count = np.unique(fkey, return_index=True, return_counts=True)
        once = first[count == 1]
        self.bfaces = faces[once]                               # (F, 3)
        self.bface_tet = once // 4                              # owning tetrahedron
        self.bface_opp = self.tets[self.bface_tet, once % 4]    # node opposite to the face (inside)

    # -- sizes ------------------------------------------------------------------------------
    @property
    def n_edges(self):
        return len(self.edges)

    def summary(self):
        return (f"{len(self.nodes)} nodes, {len(self.tets)} tets, {self.n_edges} edges, "
                f"{len(self.bfaces)} boundary faces, regions {self.regions}")

    def edge_index(self, pairs):
        """Global edge numbers of node pairs (K, 2) (any order); -1 if not an edge."""
        pairs = np.sort(np.asarray(pairs, np.int64), axis=1)
        k = edge_keys(pairs, len(self.nodes))
        i = np.searchsorted(self.edge_key, k)
        i = np.minimum(i, len(self.edge_key) - 1)
        return np.where(self.edge_key[i] == k, i, -1)

    def h_max(self):
        """Longest edge (m)."""
        d = self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]]
        return float(np.sqrt((d**2).sum(1)).max())

    def h_mean(self):
        d = self.nodes[self.edges[:, 1]] - self.nodes[self.edges[:, 0]]
        return float(np.sqrt((d**2).sum(1)).mean())

    # -- face selection --------------------------------------------------------------------
    def select_plane(self, point, normal, tol=None, inside=None):
        """Indices into ``bfaces`` of the boundary triangles lying in the plane through ``point``
        with ``normal`` (all three nodes within ``tol``, default 1e-6 x mesh size). ``inside``:
        optional predicate on the triangle centroids (K, 3) -> bool to keep only part of the plane."""
        normal = np.asarray(normal, float)
        normal = normal / np.linalg.norm(normal)
        if tol is None:
            tol = 1e-6 * np.ptp(self.nodes, axis=0).max()
        d = np.abs((self.nodes[self.bfaces] - np.asarray(point, float)) @ normal)
        sel = np.all(d < tol, axis=1)
        if inside is not None:
            sel &= inside(self.nodes[self.bfaces].mean(axis=1))
        return np.flatnonzero(sel)

    def surface(self, name):
        """Triangles (K, 3) of the physical surface ``name`` (may be interior to the volume)."""
        return self.surfaces[name]

    def bface_index(self, tris):
        """Indices into ``bfaces`` of the given triangles (K, 3); raises if one is not on the boundary."""
        n = len(self.nodes)
        key = lambda f: (f[:, 0] * n + f[:, 1]) * n + f[:, 2]
        bk = key(self.bfaces)
        order = np.argsort(bk)
        t = np.sort(np.asarray(tris, np.int64), axis=1)
        pos = np.searchsorted(bk[order], key(t))
        pos = np.minimum(pos, len(bk) - 1)
        idx = order[pos]
        if np.any(bk[idx] != key(t)):
            raise ValueError("some triangles are not boundary faces")
        return idx

    # -- transformations ---------------------------------------------------------------------
    def transformed(self, R, shift=(0.0, 0.0, 0.0)):
        """Copy with nodes mapped to R @ p + shift (R orthogonal): same topology, rotated geometry."""
        R = np.asarray(R, float)
        return Mesh3D(self.nodes @ R.T + np.asarray(shift, float), self.tets.copy(),
                      self.tet_region.copy(), list(self.regions),
                      {k: v.copy() for k, v in self.surfaces.items()})


def rotation(axis, angle):
    """Rotation matrix (Rodrigues) about ``axis`` by ``angle`` (rad)."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * Kx + (1 - np.cos(angle)) * Kx @ Kx


# ---------------------------------------------------------------------------------------------
# Gmsh
def generate(build, h, algorithm3d=1, optimize=True, verbose=False):
    """Mesh the geometry made by ``build(gmsh)`` with uniform size ``h`` (m) and return a Mesh3D.

    ``build`` creates the OCC geometry, synchronises, and adds physical groups: every volume must be
    in a named physical volume (region names for materials); named physical surfaces are optional
    (for interior PEC sheets, or to select faces by name). ``build`` may set its own size fields; the
    uniform ``h`` is then the upper bound."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("m3")
        build(gmsh)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        if gmsh.option.getNumber("Mesh.MeshSizeMin") > h:
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm3d)
        gmsh.option.setNumber("Mesh.Optimize", 1 if optimize else 0)
        gmsh.model.mesh.generate(3)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        index = np.zeros(int(tags.max()) + 1, np.int64)
        index[tags.astype(np.int64)] = np.arange(len(tags))
        nodes = xyz.reshape(-1, 3)
        tets, reg, regions = [], [], []
        for dim, ptag in gmsh.model.getPhysicalGroups(3):
            name = gmsh.model.getPhysicalName(dim, ptag) or f"vol{ptag}"
            regions.append(name)
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, ptag):
                etypes, _, conn = gmsh.model.mesh.getElements(3, ent)
                for et, cn in zip(etypes, conn):
                    if et != 4:
                        raise ValueError("only linear tetrahedra are supported")
                    t = index[cn.astype(np.int64)].reshape(-1, 4)
                    tets.append(t)
                    reg.append(np.full(len(t), len(regions) - 1))
        if not tets:
            raise ValueError("no physical volume: tag every volume in build()")
        surfaces = {}
        for dim, ptag in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(dim, ptag) or f"surf{ptag}"
            tris = []
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, ptag):
                etypes, _, conn = gmsh.model.mesh.getElements(2, ent)
                for et, cn in zip(etypes, conn):
                    if et == 2:
                        tris.append(index[cn.astype(np.int64)].reshape(-1, 3))
            surfaces[name] = np.vstack(tris) if tris else np.zeros((0, 3), np.int64)
    finally:
        gmsh.finalize()
    tets = np.vstack(tets)
    used = np.unique(np.r_[tets.ravel(), *[s.ravel() for s in surfaces.values()]])
    remap = np.full(len(nodes), -1, np.int64)
    remap[used] = np.arange(len(used))
    return Mesh3D(nodes[used], remap[tets], np.concatenate(reg), regions,
                  {k: remap[v] for k, v in surfaces.items()})


def box_guide(a, b, L, h, blocks=(), holes=(), **kw):
    """Rectangular guide [0, a] x [0, b] x [0, L] (region "air"), meshed with size h.

    ``blocks``: list of (name, (x0, y0, z0), (dx, dy, dz)) material boxes embedded conformally
    (region ``name``; several blocks may share a name). ``holes``: list of OCC shapes to cut out (PEC
    obstacles): each item is a callable ``occ -> [(3, tag), ...]`` creating the solid(s) to remove.
    Ports and walls are selected afterwards with ``Mesh3D.select_plane``."""
    def build(gmsh):
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, a, b, L)
        tools = [(3, occ.addBox(*p0, *d)) for _, p0, d in blocks]
        cut = []
        for mk in holes:
            cut += mk(occ)
        obj = [(3, box)]
        if cut:
            obj, _ = occ.cut(obj, cut)
        if tools:
            out, omap = occ.fragment(obj, tools)
            occ.synchronize()
            # the pieces coming from each tool are that block; everything else is air
            in_block = {}
            for (name, _, _), m in zip(blocks, omap[len(obj):]):
                for dt in m:
                    in_block[dt[1]] = name
            allv = [t for d_, t in out if d_ == 3]
        else:
            occ.synchronize()
            in_block, allv = {}, [t for d_, t in obj if d_ == 3]
        names = {}
        for v in allv:
            names.setdefault(in_block.get(v, "air"), []).append(v)
        for name, vols in names.items():
            gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, vols), name)
    return generate(build, h, **kw)


def polygon_prism(xy, height, h, z0=0.0, **kw):
    """Right prism over the polygon ``xy`` (K, 2) (m), from z0 to z0 + height, region "air".

    Side face k joins vertex k to vertex k + 1; select a port side with
    ``select_plane(point_on_side, outward_normal_of_side, inside=...)``."""
    xy = np.asarray(xy, float)

    def build(gmsh):
        occ = gmsh.model.occ
        pts = [occ.addPoint(x, y, z0) for x, y in xy]
        lines = [occ.addLine(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))]
        loop = occ.addCurveLoop(lines)
        surf = occ.addPlaneSurface([loop])
        ext = occ.extrude([(2, surf)], 0, 0, height)
        occ.synchronize()
        vols = [t for d, t in ext if d == 3]
        gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, vols), "air")
    return generate(build, h, **kw)
