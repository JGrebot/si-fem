r"""Waveport eigenmodes of a 2D cross-section (milestone M2), as boundary data for the 3D FEM (M3).

Conventions: time dependence e^{+j w t}; a mode travels towards +z of the port's local frame as
exp(-j beta z); gamma = j beta = alpha + j beta_r with alpha >= 0. SI units at every public interface
(m, Hz, V/m, A/m, Ohm). Constants from scipy.constants.

Reused code
-----------
The assembly (Whitney edge elements, element matrices, global edge numbering, shift-invert ARPACK
solve) is adapted from the user's own ``~/dev/helmholtz-waveguide/fem_mode_solver.py`` (verified
there on photonic waveguides). Changes: PML removed; relative permeability mu_r added; arbitrary
PEC/PMC boundary segments; SI units at the interface; fields, power normalisation, integration lines
and impedances added. That code used e^{-i w t} with fields ~ exp(+i beta z) and the substitution
E_z = i beta phi. Replacing i by -j (complex conjugation of the time convention) gives exactly our
convention exp(-j beta z) with E_z = -j beta phi, and the same eigenproblem in beta^2: for lossless
media the matrices are identical; for lossy media we enter eps_r = eps'(1 - j tan d) directly (the
old code would have used eps'(1 + i tan d)). The derivation below is redone in our convention.

1. Strong form
--------------
Source-free Maxwell, e^{jwt}:  curl E = -j w mu0 mu_r H,  curl H = j w eps0 eps_r E, hence

    curl( mu_r^{-1} curl E ) - k0^2 eps_r E = 0,     k0 = w / c.

In a guide uniform along z, look for E(x, y, z) = (E_t(x, y) + z_hat E_z(x, y)) exp(-j beta z). Then
curl -> (grad_t - j beta z_hat) x, and

    curl E = [ z_hat curl_t E_t  -  z_hat x (grad_t E_z + j beta E_t) ] exp(-j beta z),

with curl_t E_t = d_x E_y - d_y E_x the scalar 2D curl.

2. Weak form (Lee-Sun-Cendes)
-----------------------------
Multiply by a test field (F_t + z_hat F_z) exp(+j beta z) (no complex conjugate: the bilinear form
keeps the matrices complex-symmetric when eps or mu is lossy), integrate over the cross-section and
by parts. Boundary terms vanish on PEC walls (test functions have zero tangential trace there) and on
PMC walls (natural condition n x H = 0). Using (z x a).(z x b) = a.b:

    int mu_r^{-1} [ curl_t E_t curl_t F_t + (grad E_z + j beta E_t).(grad F_z - j beta F_t) ]
      - k0^2 eps_r (E_t.F_t + E_z F_z)  dA = 0 .

This is quadratic in beta. The Lee-Sun-Cendes substitution E_z = -j beta phi, F_z = +j beta psi
makes it linear in beta^2, because grad E_z + j beta E_t = j beta (E_t - grad phi):

    int [ mu_r^{-1} curl E_t curl F_t - k0^2 eps_r E_t.F_t ] dA
       = -beta^2 int [ mu_r^{-1} (E_t - grad phi).(F_t - grad psi) - k0^2 eps_r phi psi ] dA .

3. Discretisation and the eigenproblem
--------------------------------------
E_t is expanded in lowest-order Nedelec (Whitney) edge functions, phi in P1 nodal functions. On a
triangle with barycentric coordinates lambda_i, the function of the edge from local node i to local
node j is N_ij = lambda_i grad lambda_j - lambda_j grad lambda_i: its tangential component is
constant along that edge, it integrates to 1 along it and to 0 along the other two edges, and only
its tangential component is continuous between triangles (the normal component may jump, as the
physical E_t does at a dielectric interface). The unknowns x = (e, phi) give the generalized
eigenproblem

    [ K - k0^2 T_eps   0 ] [e  ]            [ T_mu     -G_mu              ] [e  ]
    [ 0                0 ] [phi]  = beta^2 (-[ -G_mu^T   S_mu - k0^2 M_eps ]) [phi]

with K = int mu^-1 curl N_a curl N_b, T_w = int w N_a.N_b, G_mu = int mu^-1 N_a.grad L_n,
S_mu = int mu^-1 grad L_m.grad L_n, M_eps = int eps L_m L_n. Element integrals are exact (products of
linear functions). PEC removes the edge unknowns on PEC edges and the phi unknowns on PEC nodes.
We solve it by shift-invert Arnoldi (ARPACK) around a shift sigma: eigenvalues of
(A - sigma B)^{-1} B are 1 / (beta^2 - sigma), so the modes with beta^2 nearest to sigma converge
first. The default shift is just above k0^2 max(eps_r mu_r), the largest possible beta^2, so the
modes come out in order of decreasing beta (fundamental first). beta is the root of beta^2 with
Im beta <= 0 (decay towards +z; Re beta >= 0 when lossless and propagating); evanescent modes have
beta = -j alpha.

Why edge elements and no spurious modes. With nodal (P1 vector) elements for E_t, the discrete
space does not contain the gradients that the curl annihilates in the right way, and the spectrum
fills with non-physical "spurious" modes at beta^2 values among the physical ones. The Whitney space
contains exactly the gradients of the P1 space (grad of a P1 function is a Whitney field, and every
curl-free Whitney field is such a gradient on a simply connected domain): the discrete spaces form
the same exact sequence (de Rham complex) as the continuous ones, which is what makes the discrete
spectrum converge to the true one without pollution. The phi block plays the role of Gauss's law.
One family of trivial solutions remains and is easy to recognise: x = (0, phi) with any phi solves
the problem with beta^2 = 0 (the A matrix ignores phi), but then E_z = -j beta phi = 0 and E_t = 0:
the field is zero. They are discarded (e = 0) and they sit at beta^2 = 0, away from the default
shift. With a lossless medium the pencil is real; eigenvalues with a relative imaginary part above
1e-8 are discarded as numerical artefacts.

TEM and quasi-TEM. For a TEM mode E_z = 0, so phi = 0, and E_t = -grad V is a gradient. With
e = (edge values of a discrete harmonic V_h), the first row gives beta^2 = k0^2 eps_r exactly and
the second row is the discrete Laplace equation G^T e = S V_h = 0. So on every mesh the discrete
TEM mode of a homogeneously filled coax has beta = k0 sqrt(eps_r) to round-off, and its fields are
those of the discrete electrostatic problem.

Low-frequency breakdown. The solve loses accuracy at low frequency: on the coax of check_05 the
relative error grows like f^-2 (2.5e-10 at 100 MHz, 2.9e-8 at 10 MHz, 2.4e-5 at 1 MHz, 3.3e-3 at
100 kHz, no mode found below 10 kHz). It is the classical low-frequency breakdown of the curl-curl
operator. The edge-element stiffness K annihilates every discrete gradient, a null space with one
dimension per free node; on it A reduces to -k0^2 T_eps, of size (k0 L)^2 against O(1/h^2) on the
rest, so A - sigma B with sigma ~ (k0 L)^2 becomes nearly singular as k0 -> 0 and the round-off of
its factorisation grows like (k0 L)^-2. (The zero phi block of A is not the cause: rescaling the phi
block does not change the error.) Standard remedies, not implemented here (future work, an M5
option): a tree-cotree gauge that removes the gradient null space, A-phi (potential) formulations,
and loop-star or discrete Helmholtz-decomposition preconditioning. Lengths are scaled by the
cross-section size L before assembly (beta L, k0 L dimensionless) to keep the matrix entries
O(1)-O(1/h^2); check_05 reports from which frequency the coax result stays accurate.

Convergence (lowest order): beta^2 and integrated quantities (power, impedances) converge as O(h^2)
on smooth problems; E_t itself converges as O(h) in L^2 (Whitney elements are only constant along
each edge). A curved conductor boundary is replaced by its inscribed polygon (nodes on the circle),
which adds an O(h^2) geometric error.

4. Fields from the eigenvector
------------------------------
E_t = sum_a e_a N_a, E_z = -j beta phi (P1), and from Faraday, H = (j / (w mu0 mu_r)) curl E:

    H_t = (beta / (w mu0 mu_r)) z_hat x (E_t - grad phi),   H_z = (j / (w mu0 mu_r)) curl_t E_t .

For a TEM mode H_t = z_hat x E_t / Z_w with Z_w = w mu / beta = eta0 sqrt(mu_r / eps_r).

5. Normalisation and sign (what makes S-parameters well defined)
-----------------------------------------------------------------
Complex power through the port, P = (1/2) int (E_t x H_t^*).z dA. Every propagating mode is scaled
so that Re P = 1 W (exact: the integrand is a quadratic polynomial on each triangle and is integrated
with the 3-point edge-midpoint rule). An eigenvector is defined up to a complex factor; the modulus
is fixed by the power, the phase by an integration line (as in HFSS): the voltage
V = int_line E.dl along a user-given segment is made real and positive. Without a line the phase is
fixed by making the largest edge DOF real positive (arbitrary with respect to the geometry: always
give a line when the phase of S matters). Non-propagating modes (Re P ~ 0) are scaled so that
|int (E_t x H_t).z dA| = 2 instead.

6. Impedances (peak phasors)
----------------------------
With V the integration-line voltage and I = (closed or open) line integral of H along a path around
a conductor (Ampere: a closed loop counter-clockwise seen from +z gives the current flowing to +z):

    Z_pv = V V^* / (2 P^*),   Z_pi = 2 P / (I I^*),   Z_vi = sqrt(Z_pv Z_pi)  (= V/I up to sign).

For a TEM line P = V I^* / 2 and all three equal V / I = Z0. For a waveguide they differ (no
unique voltage). TE10 of an a x b guide (E_y = E0 sin(pi x / a), Z_TE = eta0 k0 / beta, voltage on
the centre line, current on the broad wall; fields from e.g. Pozar, Microwave Engineering, Sec. 3.3):
V = E0 b, P = E0^2 a b / (4 Z_TE), I = 2 a E0 / (pi Z_TE), so

    Z_pv = 2 (b/a) Z_TE,   Z_pi = (pi^2 / 8)(b/a) Z_TE,   Z_vi = (pi / 2)(b/a) Z_TE .

Impedance multiplier (symmetry planes). A half model cut by a symmetry plane carries half the power.
A PEC (perfect-E) cut, used when E is normal to the plane (the mid-height plane of TE10), halves V
and keeps I: all three impedances are halved, so multiplier = 2 restores the full device. A PMC
(perfect-H) cut, used when E is tangential to the plane (the mid-width plane of TE10), keeps V and
halves I: all impedances doubled, multiplier = 1/2. ``impedances(..., multiplier=m)`` multiplies
all three by m.

7. What M3 needs from a port (the API)
--------------------------------------
Port geometry: M3 builds a ``PortMesh`` from the triangles of the 3D boundary face, in local
coordinates (x, y) = ((p - o).ex, (p - o).ey) of an orthonormal frame with z_hat = ex x ey pointing
INTO the 3D domain (the incident wave travels into the device along +z). Node i of the port mesh is
a node of the 3D mesh, so edges match.

Edge orientation convention: global edge k of a PortMesh joins nodes ``edges[k] = (lo, hi)`` with
lo < hi (port-mesh node indices), and its DOF is e_k = int_{lo -> hi} E_t . dl (volts). The 3D
lowest-order Nedelec DOF of the same edge is the same line integral; with the 3D orientation from
3D node A to B, the sign is +1 if (A, B) maps to (lo, hi), else -1. The tangential trace on the
face of a 3D Whitney function is the 2D Whitney function of the same edge.

Port boundary term. Let a be the incident amplitude, b the reflected one; on the port face
E_t = (a + b) e_m, H_t = (a - b) h_m (single mode m; for several modes, sum over m). The modes are
orthogonal for the unconjugated product int (e_m x h_n).z dA = N_m delta_mn (N_m = 2 for a lossless
propagating mode with Re P = 1, real fields), so the total-field amplitude is
c(E) = int (E_t x h_m).z dA / N_m = (u . x) / N_m, with u_k = int (N_k x h_m).z dA (``u_vector``)
and x the port edge DOFs, and b = c(E) - a. The 3D weak form
int mu_r^-1 curl E.curl F - k0^2 eps_r E.F - j w mu0 oint (n x H).F dS = 0 with outward
n = -z_hat on the port gives

    + (j w mu0 / N_m) (u.x)(u.y)   on the left (a symmetric rank-one block on the port edges),
    + 2 j w mu0 a (u.y)            on the right,

and after the solve S_{port,port} = c(E)/a - 1, S_{other,port} = c_other(E)/a. With Re P = 1 W per
mode these are power-wave S-parameters referenced to the mode's own impedance. M3 therefore needs,
per port mode: ``beta`` (or ``gamma``), ``u_vector()``, ``N`` (``cross_norm``), the edge
numbering ``mesh.edges``, and for field maps ``E_t``/``H_t`` at quadrature points
(``tri``, barycentric coordinates). Units in that block: SI (u in A, x in V).
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.constants import c as C0, epsilon_0 as EPS0, mu_0 as MU0

ETA0 = np.sqrt(MU0 / EPS0)
_LOC = np.array([[0, 1], [1, 2], [2, 0]])  # local edge k joins local nodes (k, k+1)
# 3-point edge-midpoint rule: exact for quadratics on a triangle (weights x area)
_MID_BARY = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
_MID_W = np.full(3, 1.0 / 3.0)


# ---------------------------------------------------------------------------
# meshes (small helpers; structured from fem_mode_solver.rect_mesh, unstructured via gmsh)
def rect_mesh(xs, ys):
    """Triangulate the tensor grid xs x ys (cells split along alternating diagonals).

    Copied from helmholtz-waveguide/fem_mode_solver.py. Returns nodes (N, 2), triangles (M, 3)."""
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel()]
    ny = len(ys)
    idx = lambda i, j: i * ny + j
    tris = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return pts, np.array(tris)


def _gmsh_triangles(build, h):
    """Run gmsh on the 2D geometry made by ``build(occ)``, uniform size h; return nodes, triangles."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("port")
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        _, _, conn = gmsh.model.mesh.getElements(2)
        tri_tags = conn[0].reshape(-1, 3)
    finally:
        gmsh.finalize()
    index = np.zeros(int(tags.max()) + 1, int)
    index[tags.astype(int)] = np.arange(len(tags))
    nodes = xyz.reshape(-1, 3)[:, :2]
    tris = index[tri_tags.astype(int)]
    used = np.unique(tris)                      # drop geometry-only nodes, renumber
    remap = np.full(len(nodes), -1)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[tris]


def rectangle_mesh_gmsh(a, b, h):
    """Unstructured triangle mesh of [0, a] x [0, b] with size h (gmsh, Frontal-Delaunay)."""
    return _gmsh_triangles(lambda occ: occ.addRectangle(0, 0, 0, a, b), h)


def annulus_mesh(r_in, r_out, h):
    """Unstructured mesh of the annulus r_in < r < r_out (coax dielectric), centred at the origin.

    Boundary nodes lie exactly on both circles (gmsh places curve nodes on the true curve); the
    boundary itself is the inscribed polygon. The inner conductor is a hole (PEC boundary)."""
    def build(occ):
        outer = occ.addDisk(0, 0, 0, r_out, r_out)
        inner = occ.addDisk(0, 0, 0, r_in, r_in)
        occ.cut([(2, outer)], [(2, inner)])
    return _gmsh_triangles(build, h)


def on_segments(segments, tol):
    """Predicate: True for points within ``tol`` (m) of any of the segments ((x0, y0), (x1, y1))."""
    segs = [np.asarray(s, float) for s in segments]

    def pred(p):
        out = np.zeros(len(p), bool)
        for p0, p1 in segs:
            d = p1 - p0
            s = np.clip(((p - p0) @ d) / (d @ d), 0, 1)
            out |= np.hypot(*(p - p0 - s[:, None] * d).T) < tol
        return out
    return pred


# ---------------------------------------------------------------------------
class PortMesh:
    """Triangle mesh of a port cross-section with materials and boundary conditions.

    Parameters
    ----------
    nodes : (N, 2) array, local coordinates in m.
    tris : (M, 3) int array (any orientation; stored counter-clockwise).
    eps_r, mu_r : scalar or (M,) array, complex allowed (lossy eps = eps'(1 - j tan d)).
    pmc : None, callable(points (K, 2)) -> bool, or list of segments. Boundary edges whose midpoint
        satisfies it are PMC (natural condition, unknowns kept free). Default: all boundary is PEC.
    pec : same types; INTERIOR edges whose midpoint satisfies it are also PEC (zero-thickness
        conductors, e.g. a thin microstrip). The mesh boundary (outer wall and holes cut out for
        conductors) is always PEC except where ``pmc`` says otherwise.

    Edge convention: ``edges[k] = (lo, hi)`` with lo < hi; DOF k = int_{lo->hi} E_t . dl.
    """

    order = 1           # element order; ``sifem.portmodes2.PortMesh2`` (second order) has order = 2

    def __init__(self, nodes, tris, eps_r=1.0, mu_r=1.0, pmc=None, pec=None):
        nodes = np.asarray(nodes, float)
        tris = np.array(tris, int)
        P = nodes[tris]
        det = ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
               - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        tris[det < 0] = tris[det < 0][:, [0, 2, 1]]          # counter-clockwise
        det = np.abs(det)
        P = nodes[tris]
        self.nodes, self.tris, self.area = nodes, tris, 0.5 * det
        self.centroids = P.mean(axis=1)
        g = np.empty((len(tris), 3, 2))                       # g[m, i] = grad lambda_i (1/m)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            g[:, i, 0] = (P[:, j, 1] - P[:, k, 1]) / det
            g[:, i, 1] = (P[:, k, 0] - P[:, j, 0]) / det
        self.g = g
        e_all = np.sort(tris[:, _LOC].reshape(-1, 2), axis=1)
        self.edges, inv = np.unique(e_all, axis=0, return_inverse=True)
        self.tri_edges = inv.reshape(-1, 3)
        self.tri_sign = np.where(tris[:, _LOC[:, 0]] < tris[:, _LOC[:, 1]], 1.0, -1.0)
        M = len(tris)
        self.eps_r = np.broadcast_to(np.asarray(eps_r, complex), (M,)).copy()
        self.mu_r = np.broadcast_to(np.asarray(mu_r, complex), (M,)).copy()
        self.lossless = not (np.any(self.eps_r.imag != 0) or np.any(self.mu_r.imag != 0))

        lo, hi = nodes.min(axis=0), nodes.max(axis=0)
        self.size = float((hi - lo).max())                    # length scale L
        tol = 1e-9 * self.size
        mid = nodes[self.edges].mean(axis=1)
        boundary = np.bincount(inv, minlength=len(self.edges)) == 1
        as_pred = lambda s: s if callable(s) else on_segments(s, tol)
        is_pmc = boundary & as_pred(pmc)(mid) if pmc is not None else np.zeros_like(boundary)
        self.pec_edge = boundary & ~is_pmc
        if pec is not None:
            self.pec_edge |= as_pred(pec)(mid)
        self.pmc_edge = is_pmc
        pec_node = np.zeros(len(nodes), bool)
        pec_node[self.edges[self.pec_edge].ravel()] = True
        self.pec_node = pec_node
        self.free_e = np.flatnonzero(~self.pec_edge)
        self.free_n = np.flatnonzero(~pec_node)
        self._finder = None

    def conductor_weight(self, on_conductor):
        """Nodal weight for ``PortMode.current_weighted``: 1 on PEC nodes where the predicate
        ``on_conductor(points (K, 2)) -> bool`` holds, 0 elsewhere."""
        w = np.zeros(len(self.nodes))
        w[self.pec_node & on_conductor(self.nodes)] = 1.0
        return w

    # -- geometry helpers ---------------------------------------------------
    def locate(self, xy):
        """Triangle index and barycentric coordinates (K, 3) of points xy (K, 2); -1 if outside."""
        xy = np.atleast_2d(np.asarray(xy, float))
        if self._finder is None:
            import matplotlib.tri as mtri
            self._finder = mtri.Triangulation(self.nodes[:, 0], self.nodes[:, 1],
                                              self.tris).get_trifinder()
        t = np.asarray(self._finder(xy[:, 0], xy[:, 1]), int)
        for k in np.flatnonzero(t < 0):                       # points on the boundary: brute force
            lam = 1 / 3 + np.einsum("mid,md->mi", self.g, xy[k] - self.centroids)
            m = np.argmax(lam.min(axis=1))
            if lam[m].min() > -1e-8:
                t[k] = m
        lam = 1 / 3 + np.einsum("kid,kd->ki", self.g[t], xy - self.centroids[t])
        return t, lam

    def quad_midpoints(self):
        """Edge-midpoint rule on every triangle: (tri (3M,), bary (3M, 3), weights (3M,) in m^2)."""
        M = len(self.tris)
        t = np.repeat(np.arange(M), 3)
        lam = np.tile(_MID_BARY, (M, 1))
        w = np.repeat(self.area, 3) * np.tile(_MID_W, M)
        return t, lam, w

    def basis(self, t, lam):
        """Signed Whitney functions of the 3 edges of triangle t at barycentric lam: (K, 3, 2)."""
        g = self.g[t]
        i, j = _LOC[:, 0], _LOC[:, 1]
        N = lam[:, i, None] * g[:, j] - lam[:, j, None] * g[:, i]
        return N * self.tri_sign[t][:, :, None]

    def segment_pieces(self, p0, p1):
        """Split the segment p0 -> p1 at its crossings with mesh edges.

        Returns (tri, bary, dl) at the midpoint of each piece, dl = piece vector (m). The fields are
        linear inside a triangle, so sum F(mid).dl is the exact line integral of the discrete F."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        A = self.nodes[self.edges[:, 0]]
        e = self.nodes[self.edges[:, 1]] - A
        r = A - p0
        det = -d[0] * e[:, 1] + d[1] * e[:, 0]
        ok = np.abs(det) > 1e-14 * np.hypot(*d) * np.hypot(*e.T)
        s = np.where(ok, (-r[:, 0] * e[:, 1] + r[:, 1] * e[:, 0]) / np.where(ok, det, 1), -1)
        u = np.where(ok, (d[0] * r[:, 1] - d[1] * r[:, 0]) / np.where(ok, det, 1), -1)
        hit = ok & (s >= 0) & (s <= 1) & (u >= -1e-12) & (u <= 1 + 1e-12)
        ss = np.unique(np.r_[0.0, s[hit], 1.0])
        ss = ss[np.r_[True, np.diff(ss) > 1e-12]]
        if ss[-1] < 1:
            ss[-1] = 1.0
        mids = p0 + 0.5 * (ss[:-1] + ss[1:])[:, None] * d
        t, lam = self.locate(mids)
        if np.any(t < 0):
            raise ValueError("integration path leaves the port mesh")
        return t, lam, np.diff(ss)[:, None] * d


# ---------------------------------------------------------------------------
def _assemble(mesh, k0s):
    """Lee-Sun-Cendes pencil on coordinates scaled by L = mesh.size (k0s = k0 L).

    Returns A, B restricted to free unknowns, with A x = beta_s^2 B x, beta_s = beta L."""
    L = mesh.size
    A_, g = mesh.area / L**2, mesh.g * L
    M = len(mesh.tris)
    sgn = mesh.tri_sign
    inv_mu, eps = 1 / mesh.mu_r, mesh.eps_r
    Ml = A_[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None] / 12       # int L_m L_n
    dot = lambda u, v: u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1]
    gi, gj = g[:, _LOC[:, 0]], g[:, _LOC[:, 1]]
    ii, jj = _LOC[:, 0], _LOC[:, 1]
    # int N_a . N_b (unsigned), N_a = L_i grad L_j - L_j grad L_i
    T0 = (dot(gj[:, :, None], gj[:, None, :]) * Ml[:, ii][:, :, ii]
          - dot(gj[:, :, None], gi[:, None, :]) * Ml[:, ii][:, :, jj]
          - dot(gi[:, :, None], gj[:, None, :]) * Ml[:, jj][:, :, ii]
          + dot(gi[:, :, None], gi[:, None, :]) * Ml[:, jj][:, :, jj]) * sgn[:, :, None] * sgn[:, None, :]
    curl = 2 * (gi[..., 0] * gj[..., 1] - gi[..., 1] * gj[..., 0]) * sgn      # curl N_a, (M, 3)
    K = (A_ * inv_mu)[:, None, None] * curl[:, :, None] * curl[:, None, :]
    G = (A_ / 3 * inv_mu)[:, None, None] * dot((gj - gi)[:, :, None], g[:, None, :]) * sgn[:, :, None]
    S = (A_ * inv_mu)[:, None, None] * dot(g[:, :, None], g[:, None, :])
    E, N = mesh.tri_edges, mesh.tris
    ne, nn = len(mesh.edges), len(mesh.nodes)

    def asm(blocks, R, Cc, nr, nc):
        r = np.repeat(R, 3, axis=1).reshape(M, 3, 3)
        c = np.tile(Cc, 3).reshape(M, 3, 3)
        return sps.coo_matrix((blocks.ravel(), (r.ravel(), c.ravel())), shape=(nr, nc)).tocsr()

    Att = asm(K - k0s**2 * eps[:, None, None] * T0, E, E, ne, ne)
    Btt = asm(inv_mu[:, None, None] * T0, E, E, ne, ne)
    Btz = asm(G, E, N, ne, nn)
    Bzz = asm(S - k0s**2 * eps[:, None, None] * Ml, N, N, nn, nn)
    fe, fn = mesh.free_e, mesh.free_n
    Att, Btt, Btz, Bzz = Att[fe][:, fe], Btt[fe][:, fe], Btz[fe][:, fn], Bzz[fn][:, fn]
    Z = sps.csr_matrix((len(fn), len(fn)))
    A = sps.bmat([[Att, None], [None, Z]], format="csc")
    B = -sps.bmat([[Btt, -Btz], [-Btz.T, Bzz]], format="csc")
    return A, B


def solve_modes(mesh, freq, n_modes=1, n_eff=None, beta2=None, vline=None):
    """Port modes of ``mesh`` at frequency ``freq`` (Hz), power-normalised.

    Parameters
    ----------
    n_modes : number of modes returned (nearest to the shift, then sorted by decreasing Re beta^2).
    n_eff : shift beta^2 = (k0 n_eff)^2; default 1.001 sqrt(max Re eps_r mu_r) (fundamental first).
    beta2 : shift given directly in rad^2/m^2 (negative to reach evanescent modes); overrides n_eff.
    vline : integration line ((x0, y0), (x1, y1)) in m; fixes the phase (V real positive) and is
        kept as the default voltage line of the modes.
    A ``portmodes2.PortMesh2`` (second-order elements) is handed to ``portmodes2.solve_modes2``.

    Returns a list of ``PortMode``.
    """
    if mesh.order == 2:                                       # second-order port mesh
        from sifem.portmodes2 import solve_modes2
        return solve_modes2(mesh, freq, n_modes=n_modes, n_eff=n_eff, beta2=beta2, vline=vline)
    k0 = 2 * np.pi * freq / C0
    L = mesh.size
    if beta2 is None:
        if n_eff is None:
            n_eff = 1.001 * np.sqrt(np.max((mesh.eps_r * mesh.mu_r).real))
        beta2 = (k0 * n_eff) ** 2
    sigma = beta2 * L**2
    A, B = _assemble(mesh, k0 * L)
    lu = spla.splu((A - sigma * B).tocsc())
    n = A.shape[0]
    op = spla.LinearOperator((n, n), matvec=lambda x: lu.solve(B @ x), dtype=complex)
    v0 = np.random.default_rng(0).standard_normal(n) + 0j
    k = min(n - 2, n_modes + 6)
    mu, vecs = spla.eigs(op, k=k, which="LM", tol=1e-13, v0=v0, maxiter=10000)
    lam = sigma + 1 / mu
    ne = len(mesh.free_e)
    keep = []
    for i, l in enumerate(lam):
        x = vecs[:, i]
        if np.linalg.norm(x[:ne]) < 1e-8 * np.linalg.norm(x):
            continue                                          # trivial beta^2 = 0 family (E = 0)
        if mesh.lossless and abs(l.imag) > 1e-8 * abs(l):
            continue
        keep.append(i)
    keep = sorted(keep, key=lambda i: abs(lam[i] - sigma))[:n_modes]
    modes = []
    for i in sorted(keep, key=lambda i: -lam[i].real):
        l = lam[i] / L**2
        if mesh.lossless:
            l = complex(l.real)
        beta = np.sqrt(complex(l))
        if beta.imag > 0 or (beta.imag == 0 and beta.real < 0):
            beta = -beta                                      # Im beta <= 0: decays towards +z
        e = np.zeros(len(mesh.edges), complex)
        phi = np.zeros(len(mesh.nodes), complex)
        e[mesh.free_e], phi[mesh.free_n] = vecs[:ne, i], vecs[ne:, i]
        m = PortMode(mesh=mesh, freq=freq, beta=beta, e=e, phi=phi, vline=vline)
        m.normalize(vline)
        modes.append(m)
    return modes


# ---------------------------------------------------------------------------
@dataclass
class PortMode:
    """One port mode. Arrays: ``e`` edge DOFs (V, see PortMesh edge convention), ``phi`` nodal
    potential with E_z = -j beta phi (V). Fields are evaluated at (triangle, barycentric) pairs."""
    mesh: PortMesh
    freq: float
    beta: complex
    e: np.ndarray
    phi: np.ndarray
    vline: tuple = None
    normalisation: str = field(default="power")

    # -- scalars --------------------------------------------------------------
    @property
    def omega(self):
        return 2 * np.pi * self.freq

    @property
    def k0(self):
        return self.omega / C0

    @property
    def gamma(self):
        """Propagation constant gamma = j beta = alpha + j beta_r (1/m)."""
        return 1j * self.beta

    @property
    def n_eff(self):
        return self.beta / self.k0

    @property
    def ez(self):
        """Nodal E_z (V/m)."""
        return -1j * self.beta * self.phi

    # -- fields at (tri, bary) --------------------------------------------------
    def E_t(self, t, lam):
        ce = self.e[self.mesh.tri_edges[t]]
        return np.einsum("ka,kad->kd", ce, self.mesh.basis(t, lam))

    def E_z(self, t, lam):
        return -1j * self.beta * np.einsum("kn,kn->k", self.phi[self.mesh.tris[t]], lam)

    def _grad_phi(self, t):
        return np.einsum("kn,knd->kd", self.phi[self.mesh.tris[t]], self.mesh.g[t])

    def H_t(self, t, lam):
        W = self.E_t(t, lam) - self._grad_phi(t)
        f = self.beta / (self.omega * MU0 * self.mesh.mu_r[t])
        return f[:, None] * np.c_[-W[:, 1], W[:, 0]]           # z_hat x W

    def H_z(self, t, lam):
        g, sgn = self.mesh.g[t], self.mesh.tri_sign[t]
        gi, gj = g[:, _LOC[:, 0]], g[:, _LOC[:, 1]]
        curl = 2 * (gi[..., 0] * gj[..., 1] - gi[..., 1] * gj[..., 0]) * sgn
        c = np.einsum("ka,ka->k", self.e[self.mesh.tri_edges[t]], curl)
        return 1j * c / (self.omega * MU0 * self.mesh.mu_r[t])

    def fields_at(self, xy):
        """E, H (K, 3) at points xy (K, 2) in m (NaN outside the mesh)."""
        t, lam = self.mesh.locate(xy)
        inside = t >= 0
        E = np.full((len(t), 3), np.nan, complex)
        H = np.full((len(t), 3), np.nan, complex)
        ti, li = t[inside], lam[inside]
        E[inside] = np.c_[self.E_t(ti, li), self.E_z(ti, li)]
        H[inside] = np.c_[self.H_t(ti, li), self.H_z(ti, li)]
        return E, H

    # -- integrals --------------------------------------------------------------
    def complex_power(self):
        """P = (1/2) int (E_t x H_t^*).z dA (W), exact for the discrete fields."""
        t, lam, w = self.mesh.quad_midpoints()
        E, H = self.E_t(t, lam), np.conj(self.H_t(t, lam))
        return 0.5 * np.sum(w * (E[:, 0] * H[:, 1] - E[:, 1] * H[:, 0]))

    def power(self):
        return self.complex_power().real

    def cross_norm(self):
        """N = int (E_t x H_t).z dA (unconjugated); N = 2 for a lossless propagating mode."""
        t, lam, w = self.mesh.quad_midpoints()
        E, H = self.E_t(t, lam), self.H_t(t, lam)
        return np.sum(w * (E[:, 0] * H[:, 1] - E[:, 1] * H[:, 0]))

    def _path_integral(self, F, path, closed=False):
        path = np.asarray(path, float)
        if closed:
            path = np.vstack([path, path[:1]])
        total = 0j
        for p0, p1 in zip(path[:-1], path[1:]):
            t, lam, dl = self.mesh.segment_pieces(p0, p1)
            total += np.sum(F(t, lam) * dl)
        return total

    def voltage(self, line=None):
        """V = int E_t . dl along a polyline (default: the mode's integration line), volts."""
        line = self.vline if line is None else line
        if line is None:
            raise ValueError("no integration line")
        return self._path_integral(self.E_t, line)

    def current(self, path, closed=False):
        """I = int H_t . dl along a polyline (closed: back to the start), amperes.

        A loop counter-clockwise (seen from +z) around a conductor gives its current towards +z."""
        return self._path_integral(self.H_t, path, closed)

    def current_weighted(self, w):
        """Conductor current from Ampere's law averaged over loops (A); w = nodal P1 weight.

        w = 1 on the conductor's boundary nodes and 0 on every other conductor (``conductor_weight``).
        Averaging oint_{w=s} H.dl over s in [0, 1] (coarea formula) and removing the displacement
        current through each loop gives
            I = - int H_t . (z_hat x grad w) dA - j w eps0 int eps_r E_z w dA .
        Unlike a single loop, this area integral converges like the power (O(h^2)): for the discrete
        TEM mode it is exactly the discrete charge times v, so Z_pi = Z_pv to round-off."""
        t, lam, wq = self.mesh.quad_midpoints()
        gw = np.einsum("kn,knd->kd", w[self.mesh.tris[t]], self.mesh.g[t])
        H = self.H_t(t, lam)
        zxg = np.c_[-gw[:, 1], gw[:, 0]]
        wv = np.einsum("kn,kn->k", w[self.mesh.tris[t]], lam)
        disp = 1j * self.omega * EPS0 * self.mesh.eps_r[t] * self.E_z(t, lam) * wv
        return np.sum(wq * (-(H[:, 0] * zxg[:, 0] + H[:, 1] * zxg[:, 1]) - disp))

    def normalize(self, vline=None):
        """Scale to Re P = 1 W (or |N| = 2 if not propagating) and fix the phase (see docstring)."""
        P, N = self.power(), self.cross_norm()
        if abs(P) > 1e-6 * abs(N):
            s = 1 / np.sqrt(abs(P))
            self.normalisation = "power"
        else:
            s = np.sqrt(2 / abs(N))
            self.normalisation = "cross"
        self.e *= s
        self.phi *= s
        V = self.voltage(vline) if vline is not None else 0.0
        if abs(V) > 1e-6 * np.abs(self.e).sum():
            rot = np.conj(V) / abs(V)
        else:                       # no line, or the mode has no voltage on it (e.g. TE20, centre line)
            if vline is not None:
                warnings.warn("mode has ~zero voltage on the integration line; phase fixed by the "
                              "largest edge DOF instead")
            k = np.argmax(abs(self.e))
            rot = np.conj(self.e[k]) / abs(self.e[k])
        self.e *= rot
        self.phi *= rot
        return self

    def impedances(self, vline=None, ipath=None, closed=False, iweight=None, multiplier=1.0):
        """Z_pv, Z_pi, Z_vi (Ohm, complex), times the impedance multiplier (symmetry planes).

        Z_pv = V V*/(2 P*), Z_pi = 2 P/(I I*), Z_vi = sqrt(Z_pv Z_pi). The current comes from the
        nodal weight ``iweight`` (``current_weighted``, recommended) or else from the path ``ipath``
        (``current``). Entries needing a missing line or current are None."""
        P = self.complex_power()
        out = {"P": P, "V": None, "I": None, "Z_pv": None, "Z_pi": None, "Z_vi": None}
        if vline is not None or self.vline is not None:
            V = self.voltage(vline)
            out["V"] = V
            out["Z_pv"] = multiplier * V * np.conj(V) / (2 * np.conj(P))
        if iweight is not None or ipath is not None:
            I = self.current_weighted(iweight) if iweight is not None else self.current(ipath, closed)
            out["I"] = I
            out["Z_pi"] = multiplier * 2 * P / (I * np.conj(I))
        if out["Z_pv"] is not None and out["Z_pi"] is not None:
            out["Z_vi"] = np.sqrt(out["Z_pv"] * out["Z_pi"])
        return out

    # -- what M3 uses -------------------------------------------------------------
    def u_vector(self):
        """u_k = int (N_k x h).z dA over the port, one entry per port-mesh edge (A).

        The modal amplitude of a port field with edge DOFs x is (u . x) / N (see docstring Sec. 7)."""
        t, lam, w = self.mesh.quad_midpoints()
        Nk = self.mesh.basis(t, lam)                          # (K, 3, 2)
        H = self.H_t(t, lam)
        val = w[:, None] * (Nk[..., 0] * H[:, None, 1] - Nk[..., 1] * H[:, None, 0])
        idx = self.mesh.tri_edges[t].ravel()
        ne = len(self.mesh.edges)
        return (np.bincount(idx, val.real.ravel(), ne) + 1j * np.bincount(idx, val.imag.ravel(), ne))

    def amplitude(self, x):
        """Modal amplitude of a port field given by edge DOFs x: (u . x) / N; equals 1 for x = e."""
        return self.u_vector() @ x / self.cross_norm()
