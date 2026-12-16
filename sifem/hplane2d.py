r"""Exact 2D reduction of H-plane waveguide devices, high-order Lagrange FEM with modal ports.

Used as an independent, near-exact reference for the 20 GHz WR42 combiner (M3b, check 17). No reused
code: the 3D solver ``sifem.fem3d`` is not used, and nothing comes from ``~/dev/helmholtz-waveguide``.
Conventions: e^{+j w t}, SI units at every interface, a wave travelling along +xi is exp(-j beta xi).

1. Why the 3D problem is exactly a 2D scalar Helmholtz problem (PEC walls)
--------------------------------------------------------------------------
The device is a right prism: an outline Omega in the (x, y) plane extruded over 0 <= z <= b, with
PEC side walls, a PEC floor z = 0 and a PEC lid z = b (the lid is the mid-height symmetry plane of
the real 2b-high device, see ``sifem.combiner``). Try E = E_z(x, y) z_hat. Then
    curl E = (d_y E_z, -d_x E_z, 0),   curl curl E = -(Laplacian_xy E_z) z_hat,
so Maxwell's curl-curl equation curl curl E - k0^2 E = 0 becomes
    Laplacian_xy E_z + k0^2 E_z = 0  in Omega,                                           (1)
and div E = d_z E_z = 0 holds. Boundary conditions: on the floor and lid n = +-z_hat and E is parallel
to n, so n x E = 0 automatically; on the side walls E_z is tangential, so E_z = 0 there. At each port
the incident TE10 mode is E_z = sin(pi s / a) (s across the arm), also z-independent. So the field (1)
satisfies every equation and boundary condition of the 3D problem, and by uniqueness of the 3D
solution (no resonance: the ports absorb) it IS the 3D solution. This is why higher z-varying modes
are not excited: the excitation and the geometry are both invariant in z, and the z-invariant solution
already satisfies everything; any z-varying part would be a source-free solution, i.e. zero. (Modes
with z-variation, TE_mn/TM_mn with n >= 1, have cut-off above 34.7 GHz for the full WR42 height
anyway, but the argument does not need this.) The S-parameters on power-normalised TE10 modes do
not depend on b: the power of a mode is b times the power per unit height, the same factor at all
ports, and it cancels in b_i / a_j.

2. Lossy walls (finite conductivity, Leontovich) — still 2D, to first order in Z_s / eta0
------------------------------------------------------------------------------------------
HFSS puts a finite-conductivity boundary on the floor and the side walls (aluminium, sigma = 3.8e7
S/m) and a perfect-E plane on the lid. The Leontovich condition is E_tan = Z_s n_m x H on a wall,
n_m pointing out of the metal into the air, Z_s = (1 + j) sqrt(w mu0 / (2 sigma)) (e^{+jwt}: the wall
is inductive, Im Z_s > 0). Seek the field as a TM_z mode of the parallel-plate region,
    E_z = psi(x, y) cos(p (z - b)),   Laplacian_xy psi + kappa^2 psi = 0,   kappa^2 = k0^2 - p^2,
for which (standard TM_z relations, d_z -> derivative of cos) H_z = 0,
    H_t = (j w eps0 / kappa^2) grad_t E_z x z_hat,   E_t = (1 / kappa^2) grad_t d_z E_z.
  * Lid z = b (perfect E): E_t ~ sin(0) = 0. Satisfied.
  * Floor z = 0, n_m = +z_hat: z_hat x (grad_t E_z x z_hat) = grad_t E_z, so Leontovich reads
    (1/kappa^2) grad_t d_z E_z = Z_s (j w eps0 / kappa^2) grad_t E_z, i.e. d_z E_z = j w eps0 Z_s E_z
    = j (k0 Z_s / eta0) E_z at z = 0. With E_z = cos(p (z - b)) this is the exact (within
    Leontovich) transcendental equation
        p tan(p b) = j k0 Z_s / eta0,     first order: p^2 = j k0 Z_s / (eta0 b),          (2)
    solved by Newton from the first-order root. Z_s -> 0 gives p = 0, kappa = k0 (PEC).
  * Side walls, outward normal nu (into the metal, n_m = -nu): the z-component of Leontovich is
    E_z = Z_s (-nu x H)_z = Z_s (j w eps0 / kappa^2) d_nu E_z, i.e. a Robin condition
        d_nu psi = -j Q psi,   Q = kappa^2 eta0 / (k0 Z_s)   (|Q| ~ 2.4e6 1/m at 20 GHz).      (3)
    Z_s -> 0 gives psi = 0 (PEC). Power check: for Re Z_s > 0 the wall absorbs 1/2 R_s |H_tan|^2.
The separable ansatz is not exact: the horizontal tangential component on the side walls,
E_t . tau = (1/kappa^2) d_tau d_z E_z = O(p^2 / kappa^2) = O(Z_s / eta0) relative, should equal
Z_s (n_m x H) . tau = -Z_s H_z = 0 and does not. The residual is a TE_z correction of relative size
O(|Z_s| / eta0) ~ 1.2e-4 that changes the dissipated power (itself O(Z_s / eta0)) only at second
order. So (1) with kappa^2 from (2) and the Robin condition (3) reproduces the HFSS model with a
relative error ~ |Z_s| / eta0 on the loss, i.e. ~1e-4 x 0.03 dB: negligible. Leontovich itself also
fails within a few skin depths (0.6 um) of an edge; that is HFSS's model too. Check: in a straight
lossy WR42 arm (2)-(3) reproduce Pozar's TE10 attenuation alpha_c (both terms) to first order.

3. Weak form and discretisation
-------------------------------
Multiply (1) (kappa^2 in place of k0^2) by a test function v and integrate by parts over Omega:
    int grad psi . grad v - kappa^2 psi v + j Q int_{walls} psi v - sum_ports int_Gamma d_n psi v = 0,
(the wall term only with lossy walls; with PEC walls psi = v = 0 on the walls, Dirichlet). No complex
conjugate: the bilinear form is complex SYMMETRIC (reciprocity S = S^T). Discretisation: Lagrange
triangles of degree p = 2 or 3 on straight-sided Gmsh triangles (the outline is a polygon, so the
geometry is exact), equispaced nodes; element matrices from reference matrices, K_e = |J| sum_ab G_ab
Khat_ab with G = J^-1 J^-T, M_e = |J| Mhat; sparse direct solve (SuperLU).

4. Modal (Dirichlet-to-Neumann) port condition
----------------------------------------------
A port is a straight segment Gamma of width a closing a straight arm, outward normal n (pointing down
the semi-infinite arm, coordinate xi >= 0 there), s in [0, a] across it. Transverse modes:
phi_m(s) with phi_m'' + t_m^2 phi_m = 0 and the side-wall condition: PEC phi_m = sqrt(2/a)
sin(m pi s / a), t_m = m pi / a; lossy: phi_m = cos(t_m (s - a/2)) (m odd) or sin(t_m (s - a/2))
(m even), with the Robin condition (3) at s = 0, a giving t tan(t a/2) = j Q (m odd) and
t cot(t a/2) = -j Q (m even), solved by Newton from m pi / a. In both cases int phi_m phi_n ds =
delta_mn (unconjugated: the 1D Robin problem is complex symmetric), normalised so, with phi_1 > 0
(E_z > 0, i.e. the integration line along +z) in the middle of the port. In the arm
    psi = sum_m [a_m exp(+j beta_m xi) + b_m exp(-j beta_m xi)] phi_m(s),
    beta_m = sqrt(kappa^2 - t_m^2), branch Im beta_m <= 0 (outgoing waves decay or propagate away;
    evanescent: beta_m = -j |..|).
a_m: incident amplitude (travelling towards the device, -xi), b_m: outgoing. At xi = 0, with
c_m = a_m + b_m = int_Gamma psi phi_m ds (orthonormality),
    d_n psi = sum_m j beta_m (a_m - b_m) phi_m = sum_m j beta_m (2 a_m - c_m) phi_m.
Inserting into the weak form, with P_m[i] = int_Gamma phi_m N_i ds and d_m = j beta_m:
    (K - kappa^2 M + jQ M_w + sum_m d_m P_m P_m^T) u = sum_m 2 d_m a_m P_m.
The port term is a complex-symmetric rank-M update; we keep the matrix sparse by adding one unknown
w_m = d_m P_m^T u per mode (augmented symmetric system [[A, P], [P^T, -diag(1/d)]]). The condition is
exact for the continuous problem when M -> infinity; with M modes the higher modes see a Neumann-like
(reflecting) condition, so M = 1 (like the 3D single-mode waveports) carries a truncation error
~ exp(-2 |beta_2| L_arm) that M = 5-10 removes. Extraction: drive a_1 = 1 at port j (all other a = 0),
then S_ij = c_1^(i) - delta_ij. Power normalisation: a TE10 amplitude A carries power
|A|^2 Re(beta) b / (2 w mu0) (PEC), the same factor at all four ports since all are WR42, so S on the
amplitudes c equals S on power-normalised modes. With lossy walls the mode normalisation is again
the same at every port and cancels in b_i / a_j. Reference planes: the port segments. Sign test: the
e^{-jwt} convention (or a sign error in d_m) gives conj(S); the phase of S21 = exp(-j beta L) in a
straight guide (check 17.1) and the sign of phase(S12) - phase(S14) detect it.

5. Corner singularities and the graded meshes
---------------------------------------------
Near a corner of interior angle alpha the Dirichlet solution behaves like r^lam sin(lam theta),
lam = pi / alpha: lam = 2/3 at the 270 deg corners (septum tips, the iris), lam in (1, 2) at obtuse
convex corners (second derivatives singular), lam = 2 (a polynomial) at 90 deg. On a quasi-uniform
mesh the energy error is then O(h^lam) and S (a quadratic, self-adjoint functional) O(h^{2 lam}) =
O(h^{4/3}), whatever p. Grading restores the smooth rate: element size h(r) = h (r/R)^mu within R of
the corner, mu = 1 - lam/(p+1). Reason: on an element of size s at distance r the local
interpolation error squared is ~ s^{2p+2} |D^{p+1} u|^2 ~ s^{2p+2} r^{2(lam-p-1)}; equidistributing
it at the smooth-region value h^{2p+2} gives s = h (r/R)^{1 - lam/(p+1)}; the element count stays
O(h^-2) (the integral of r / s^2 converges since 2 mu < 2), the innermost element size is
s0 = R (h/R)^{1/(1-mu)}. Then the energy error is O(h^p) and S converges at O(h^{2p}): h^4 for P2,
h^6 for P3 (pollution included: k h is small). The size function is a Gmsh callback (the minimum over
corners with alpha not in {90, 180} deg, each with its own lam), and all sizes scale with h, so the
meshes form a one-parameter family and Richardson extrapolation in h applies.

6. A known answer with the same corner type: the thick inductive iris by mode matching
--------------------------------------------------------------------------------------
``iris_mode_matching``: a symmetric iris (aperture d centred in width a, thickness t). Junction a -> d
at a plane: E continuity projected on the a-modes, a + b = X^T (c + e), H continuity projected on the
d-modes, X D (a - b) = D' (c - e), with X_nm = int psi_n phi_m over the aperture, D = diag(beta),
D' = diag(beta'). Hence S21 = (D' + X D X^T)^-1 2 X D, S22 = (D' + X D X^T)^-1 (D' - X D X^T),
S11 = X^T S21 - I, S12 = X^T (S22 + I); cascade with the iris section (diag exp(-j beta' t)) and the
mirror junction by Redheffer star products. N modes in a, N d / a in d (relative convergence);
the edge singularity makes the convergence algebraic in N, so N = 100 ... 1600 are extrapolated.
"""
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.constants import c as C0, epsilon_0, mu_0

ETA0 = math.sqrt(mu_0 / epsilon_0)
MIL = 25.4e-6
HALF_OUTLINE_MIL = np.array([
    (0, 0), (0, -53), (-147, -53), (-474, -367), (-474, -710), (-944, -710), (-944, -1130),
    (-369, -1130), (-27, -792), (-27, -467), (83, -467), (146, -433), (255, -433), (337, -411),
    (427, -411), (506, -523), (682, -523), (915, -683), (1562, -683), (1562, -263), (1073, -263),
    (858, -53), (612, -53), (612, 0)], float)
# Ansys tutorial numbering (verified from its screenshots): label -> port segment end points (mil)
PORTS_MIL = {1: ((-944, -710), (-944, -1130)), 2: ((1562, -683), (1562, -263)),
             3: ((-944, 1130), (-944, 710)), 4: ((1562, 263), (1562, 683))}
WR42_A = 420 * MIL                      # 10.668 mm
HEIGHT = 85 * MIL                       # half model (lid = symmetry plane)
SIGMA_AL = 3.8e7


def combiner_outline():
    """Full outline (44, 2) in metres: vertices 2..23 of the half outline, then their mirror images
    in reverse order; the segment (0, 0)-(612, 0) mil becomes interior (the coupling slot)."""
    low = HALF_OUTLINE_MIL[1:23]
    up = low[::-1] * np.array([1.0, -1.0])
    return np.vstack([low, up]) * MIL


def combiner_port_segments(poly):
    """Indices k (segment poly[k] -> poly[k+1]) of the four ports, in label order 1..4."""
    n, out = len(poly), []
    for lab in (1, 2, 3, 4):
        A, B = (np.array(P) * MIL for P in PORTS_MIL[lab])
        for k in range(n):
            P0, P1 = poly[k], poly[(k + 1) % n]
            if ((np.allclose(P0, A) and np.allclose(P1, B)) or (np.allclose(P0, B) and np.allclose(P1, A))):
                out.append(k)
                break
        else:
            raise ValueError(f"port {lab} not found in the outline")
    return out


def corner_angles(poly):
    """Interior angle (deg) at every vertex of a simple polygon (either orientation)."""
    P = np.asarray(poly, float)
    area2 = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    sgn = np.sign(area2)
    u = P - np.roll(P, 1, axis=0)
    v = np.roll(P, -1, axis=0) - P
    turn = np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], np.sum(u * v, axis=1)))
    return 180.0 - sgn * turn


def grading_corners(poly, p):
    """(x, y, mu) for every corner whose singular exponent lam = 180/alpha is not an integer and is
    below p + 1 (those limit the rate); mu = 1 - lam / (p + 1) (module docstring, section 5)."""
    out = []
    for (x, y), al in zip(np.asarray(poly), corner_angles(poly)):
        lam = 180.0 / al
        if abs(lam - round(lam)) < 1e-6 or lam >= p + 1:
            continue
        out.append((float(x), float(y), 1.0 - lam / (p + 1)))
    return out


# ------------------------------------------------------------------------------------------ mesh
class PolyMesh:
    """Linear triangle mesh of a polygon: nodes (N, 2), tris (T, 3) counter-clockwise, and segs[k]
    (E_k, 2): the boundary edges on polygon side k, oriented from poly[k] to poly[k+1]."""

    def __init__(self, nodes, tris, segs):
        self.nodes, self.tris, self.segs = nodes, tris, segs


def mesh_polygon(poly, h, p=2, R=1.5e-3, s_min=None, verbose=False):
    """Gmsh mesh of the polygon with size h, graded at the corners as h (r/R)^mu (section 5).
    s_min: lower bound on the element size (default R * 1e-5)."""
    import gmsh
    poly = np.asarray(poly, float)
    n = len(poly)
    corners = grading_corners(poly, p)
    s_min = R * 1e-5 if s_min is None else s_min
    floors = [max(R * (h / R) ** (1.0 / (1.0 - mu)), s_min) for _, _, mu in corners]

    def size(dim, tag, x, y, z, lc):
        s = h
        for (cx, cy, mu), fl in zip(corners, floors):
            r = math.hypot(x - cx, y - cy)
            if r < R:
                s = min(s, max(h * (r / R) ** mu, fl))
        return s

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("hplane")
        geo = gmsh.model.geo
        pts = [geo.addPoint(x, y, 0.0) for x, y in poly]
        lines = [geo.addLine(pts[k], pts[(k + 1) % n]) for k in range(n)]
        surf = geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        for name, val in [("Mesh.MeshSizeFromPoints", 0), ("Mesh.MeshSizeFromCurvature", 0),
                          ("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeMax", h),
                          ("Mesh.MeshSizeMin", 0.0), ("Mesh.Algorithm", 6)]:
            gmsh.option.setNumber(name, val)
        gmsh.model.mesh.setSizeCallback(size)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        tags = tags.astype(np.int64)
        index = np.full(tags.max() + 1, -1, np.int64)
        index[tags] = np.arange(len(tags))
        nodes = xyz.reshape(-1, 3)[:, :2].copy()
        et, _, conn = gmsh.model.mesh.getElements(2, surf)
        tris = index[conn[list(et).index(2)].astype(np.int64)].reshape(-1, 3)
        segs = []
        for k, ln in enumerate(lines):
            et, _, conn = gmsh.model.mesh.getElements(1, ln)
            e = index[conn[list(et).index(1)].astype(np.int64)].reshape(-1, 2)
            # orient from poly[k] to poly[k+1]
            d = poly[(k + 1) % n] - poly[k]
            e = np.where((((nodes[e[:, 1]] - nodes[e[:, 0]]) @ d) < 0)[:, None], e[:, ::-1], e)
            segs.append(e)
    finally:
        gmsh.finalize()
    x0, x1, x2 = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x1[:, 1] - x0[:, 1]) * (x2[:, 0] - x0[:, 0])
    tris[det < 0] = tris[det < 0][:, [0, 2, 1]]
    return PolyMesh(nodes, tris, segs)


# ------------------------------------------------------------------------------- Lagrange spaces
def _tri_quadrature(n):
    """Collapsed (Duffy) Gauss rule on the reference triangle, exact for degree <= 2n - 2."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1) / 2, w / 2
    U, V = np.meshgrid(g, g, indexing="ij")
    WU, WV = np.meshgrid(w, w, indexing="ij")
    x = U.ravel()
    y = (V * (1 - U)).ravel()
    return np.c_[x, y], (WU * WV * (1 - U)).ravel()


def reference_nodes(p):
    """Equispaced nodes of the reference triangle: vertices, edge nodes (edge k from vertex k to
    vertex k+1, p-1 each, in that direction), interior nodes."""
    V = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    pts = list(V)
    for k in range(3):
        A, B = np.array(V[k]), np.array(V[(k + 1) % 3])
        for i in range(1, p):
            pts.append(tuple(A + (B - A) * i / p))
    for j in range(1, p):
        for i in range(1, p - j):
            pts.append((i / p, j / p))
    return np.array(pts)


class Lagrange:
    """Reference P_p element: basis values and reference matrices."""

    def __init__(self, p):
        self.p = p
        self.xi = reference_nodes(p)
        self.exps = [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]
        V = self._mono(self.xi)
        self.coef = np.linalg.inv(V)
        q, w = _tri_quadrature(p + 3)
        N, Nx, Ny = self.eval(q)
        self.M = np.einsum("q,qi,qj->ij", w, N, N)
        D = [Nx, Ny]
        self.K = [[np.einsum("q,qi,qj->ij", w, D[a], D[b]) for b in range(2)] for a in range(2)]
        # 1D: equispaced Lagrange on [0, 1], nodes ordered (0, interior..., 1)
        self.s1 = np.r_[0.0, np.arange(1, p) / p, 1.0]
        self.c1 = np.linalg.inv(np.vander(self.s1, p + 1, increasing=True))
        g, wg = np.polynomial.legendre.leggauss(p + 3)
        g, wg = (g + 1) / 2, wg / 2
        L = self.eval1(g)
        self.M1 = np.einsum("q,qi,qj->ij", wg, L, L)

    def _mono(self, x):
        return np.stack([x[:, 0] ** a * x[:, 1] ** b for a, b in self.exps], axis=1)

    def eval(self, x):
        x = np.atleast_2d(x)
        def pw(v, e):
            return v ** e if e >= 0 else np.zeros_like(v)
        m = self._mono(x)
        mx = np.stack([a * pw(x[:, 0], a - 1) * x[:, 1] ** b for a, b in self.exps], axis=1)
        my = np.stack([b * x[:, 0] ** a * pw(x[:, 1], b - 1) for a, b in self.exps], axis=1)
        return m @ self.coef, mx @ self.coef, my @ self.coef

    def eval1(self, s):
        return np.vander(np.asarray(s, float), self.p + 1, increasing=True) @ self.c1


class Space:
    """Global P_p Lagrange numbering on a PolyMesh: dofs per triangle (T, n_loc), per boundary
    segment (E, p+1) ordered along the segment, and dof coordinates."""

    def __init__(self, mesh, p):
        self.mesh, self.p = mesh, p
        self.el = el = Lagrange(p)
        nodes, tris = mesh.nodes, mesh.tris
        nv, T = len(nodes), len(tris)
        loc = [(0, 1), (1, 2), (2, 0)]
        a = np.stack([tris[:, i] for i, _ in loc], axis=1)           # (T, 3)
        b = np.stack([tris[:, j] for _, j in loc], axis=1)
        keys = np.minimum(a, b) * nv + np.maximum(a, b)
        self.edge_keys, inv = np.unique(keys.ravel(), return_inverse=True)
        g = inv.reshape(T, 3)
        ne = len(self.edge_keys)
        nint = (p - 1) * (p - 2) // 2
        self.ndof = nv + ne * (p - 1) + T * nint
        cols = [tris]
        for k in range(3):
            fwd = a[:, k] < b[:, k]
            for i in range(1, p):
                pos = np.where(fwd, i, p - i)
                cols.append((nv + g[:, k] * (p - 1) + pos - 1)[:, None])
        if nint:
            cols.append(nv + ne * (p - 1) + np.arange(T)[:, None] * nint + np.arange(nint)[None, :])
        self.dofs = np.hstack(cols).astype(np.int64)
        X = np.zeros((self.ndof, 2))
        x0 = nodes[tris[:, 0]]
        J = np.stack([nodes[tris[:, 1]] - x0, nodes[tris[:, 2]] - x0], axis=2)   # (T, 2, 2) cols
        X[self.dofs] = x0[:, None, :] + np.einsum("tij,lj->tli", J, el.xi)
        self.X, self.x0, self.J = X, x0, J
        self.det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        self.seg_dofs = [self._edge_dofs(e) for e in mesh.segs]

    def _edge_dofs(self, e):
        p, nv = self.p, len(self.mesh.nodes)
        n0, n1 = e[:, 0], e[:, 1]
        k = np.searchsorted(self.edge_keys, np.minimum(n0, n1) * nv + np.maximum(n0, n1))
        fwd = n0 < n1
        cols = [n0[:, None]]
        for i in range(1, p):
            pos = np.where(fwd, i, p - i)
            cols.append((nv + k * (p - 1) + pos - 1)[:, None])
        cols.append(n1[:, None])
        return np.hstack(cols)

    def assemble(self, chunk=200000):
        """Stiffness K and mass M (real, CSR)."""
        el, T = self.el, len(self.dofs)
        Ji = np.linalg.inv(self.J)                                    # (T, 2, 2)
        G = np.einsum("tai,tbi->tab", Ji, Ji)                         # J^-1 J^-T
        K = sp.csr_matrix((self.ndof, self.ndof))
        M = sp.csr_matrix((self.ndof, self.ndof))
        nl = el.M.shape[0]
        for s in range(0, T, chunk):
            sl = slice(s, min(T, s + chunk))
            d = self.dofs[sl]
            rows = np.repeat(d, nl, axis=1).ravel()
            cols = np.tile(d, (1, nl)).ravel()
            det = self.det[sl][:, None, None]
            Ke = det * sum(G[sl, a, b][:, None, None] * el.K[a][b][None] for a in range(2) for b in range(2))
            Me = det * el.M[None]
            K = K + sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=K.shape)
            M = M + sp.csr_matrix((Me.ravel(), (rows, cols)), shape=M.shape)
        return K, M

    def edge_mass(self, sides):
        """Boundary mass matrix int u v ds on the polygon sides listed."""
        el = self.el
        rows, cols, vals = [], [], []
        for k in sides:
            e, d = self.mesh.segs[k], self.seg_dofs[k]
            L = np.linalg.norm(self.mesh.nodes[e[:, 1]] - self.mesh.nodes[e[:, 0]], axis=1)
            rows.append(np.repeat(d, d.shape[1], axis=1).ravel())
            cols.append(np.tile(d, (1, d.shape[1])).ravel())
            vals.append((L[:, None, None] * el.M1[None]).ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.ndof, self.ndof))

    def edge_quadrature(self, k, nq=None):
        """Quadrature on side k: (dofs (E, p+1), values (nq, p+1), points (E, nq, 2), weights (E, nq))."""
        nq = self.p + 8 if nq is None else nq
        g, w = np.polynomial.legendre.leggauss(nq)
        g, w = (g + 1) / 2, w / 2
        e = self.mesh.segs[k]
        A, B = self.mesh.nodes[e[:, 0]], self.mesh.nodes[e[:, 1]]
        L = np.linalg.norm(B - A, axis=1)
        pts = A[:, None, :] + g[None, :, None] * (B - A)[:, None, :]
        return self.seg_dofs[k], self.el.eval1(g), pts, L[:, None] * w[None, :]


# ------------------------------------------------------------------------------- physics helpers
def surface_impedance(f, sigma):
    """Z_s = (1 + j) sqrt(w mu0 / (2 sigma)) (e^{+jwt}, good conductor)."""
    return (1 + 1j) * np.sqrt(2 * np.pi * f * mu_0 / (2 * sigma))


def floor_wavenumber(f, sigma, b):
    """(kappa^2, p) for the z-profile cos(p (z - b)) with an impedance floor at z = 0 and a perfect-E
    lid at z = b: p tan(p b) = j k0 Z_s / eta0 (equation (2)), by Newton from the first-order root."""
    k0 = 2 * np.pi * f / C0
    rhs = 1j * k0 * surface_impedance(f, sigma) / ETA0
    p = np.sqrt(rhs / b)
    for _ in range(50):
        F = p * np.tan(p * b) - rhs
        dF = np.tan(p * b) + p * b / np.cos(p * b) ** 2
        dp = F / dF
        p -= dp
        if abs(dp) < 1e-15 * abs(p):
            break
    return k0 ** 2 - p ** 2, p


def transverse_modes(a, M, Q=None):
    """Transverse wavenumbers t_m and normalised mode functions (callables of s in [0, a]).
    Q = None: PEC side walls. Otherwise the Robin condition d_nu phi = -j Q phi at s = 0 and s = a."""
    ts, funs = [], []
    for m in range(1, M + 1):
        if Q is None:
            t = m * np.pi / a
        else:
            t = m * np.pi / a + 0j
            for _ in range(100):
                x = t * a / 2
                if m % 2:                       # cos-type: t sin x - jQ cos x = 0
                    F = t * np.sin(x) - 1j * Q * np.cos(x)
                    dF = np.sin(x) + t * (a / 2) * np.cos(x) + 1j * Q * (a / 2) * np.sin(x)
                else:                           # sin-type: t cos x + jQ sin x = 0
                    F = t * np.cos(x) + 1j * Q * np.sin(x)
                    dF = np.cos(x) - t * (a / 2) * np.sin(x) + 1j * Q * (a / 2) * np.cos(x)
                dt = F / dF
                t = t - dt
                if abs(dt) < 1e-15 * abs(t):
                    break
        if m % 2:
            nrm = a / 2 + np.sin(t * a) / (2 * t)
            sc = 1 / np.sqrt(nrm + 0j)
            funs.append(lambda s, t=t, sc=sc: sc * np.cos(t * (s - a / 2)))
        else:
            nrm = a / 2 - np.sin(t * a) / (2 * t)
            sc = 1 / np.sqrt(nrm + 0j)
            funs.append(lambda s, t=t, sc=sc: sc * np.sin(t * (s - a / 2)))
        ts.append(t)
    return np.array(ts), funs


def branch(beta2):
    """sqrt with Im <= 0 (e^{+jwt}: exp(-j beta xi) propagates or decays along +xi)."""
    b = np.sqrt(np.asarray(beta2, complex))
    return np.where(b.imag > 0, -b, b)


def pozar_alpha_te10(f, a, b_full, sigma):
    """Pozar's TE10 conductor attenuation (Np/m), first order in R_s."""
    k0 = 2 * np.pi * f / C0
    Rs = surface_impedance(f, sigma).real
    fc = C0 / (2 * a)
    beta = np.sqrt(k0 ** 2 - (np.pi / a) ** 2)
    return Rs / (a ** 3 * b_full * beta * k0 * ETA0) * (2 * b_full * np.pi ** 2 + a ** 3 * k0 ** 2)


# -------------------------------------------------------------------------------------- solver
class HPlane:
    """2D H-plane problem on a polygon with modal ports.

    poly : (n, 2) vertices (m); port_sides : polygon side indices k (segment poly[k] -> poly[k+1])
    that are ports, in port-label order; p : Lagrange degree; nmodes : modes per port (DtN rank);
    walls : None (PEC) or dict(sigma=..., height=...) for Leontovich side walls and floor."""

    def __init__(self, poly, port_sides, h, p=2, nmodes=1, walls=None, R=1.5e-3, mesh=None, verbose=False):
        self.poly = np.asarray(poly, float)
        self.port_sides = list(port_sides)
        self.p, self.nmodes, self.walls, self.h = p, nmodes, walls, h
        self.mesh = mesh if mesh is not None else mesh_polygon(self.poly, h, p, R, verbose=verbose)
        self.V = V = Space(self.mesh, p)
        self.K, self.M = V.assemble()
        n = len(self.poly)
        self.wall_sides = [k for k in range(n) if k not in self.port_sides]
        if walls is None:
            fixed = np.unique(np.concatenate([V.seg_dofs[k].ravel() for k in self.wall_sides]))
            self.free = np.setdiff1d(np.arange(V.ndof), fixed)
            self.Mw = None
        else:
            self.free = np.arange(V.ndof)
            self.Mw = V.edge_mass(self.wall_sides)
        self.width = [np.linalg.norm(self.poly[(k + 1) % n] - self.poly[k]) for k in self.port_sides]
        self._edge_q = [V.edge_quadrature(k) for k in self.port_sides]
        self.ndof = V.ndof

    def _port_vectors(self, Q):
        """P (ndof, nports * nmodes) and the t_m per port."""
        rows, cols, vals, T = [], [], [], []
        n = len(self.poly)
        for ip, k in enumerate(self.port_sides):
            a = self.width[ip]
            t, funs = transverse_modes(a, self.nmodes, Q)
            T.append(t)
            d, Lv, pts, w = self._edge_q[ip]
            s = np.einsum("eqi,i->eq", pts - self.poly[k][None, None, :],
                          (self.poly[(k + 1) % n] - self.poly[k]) / a)
            for m, fn in enumerate(funs):
                v = np.einsum("eq,qi->ei", w * fn(s), Lv)          # (E, p+1)
                rows.append(d.ravel())
                cols.append(np.full(d.size, ip * self.nmodes + m))
                vals.append(v.ravel())
        P = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.ndof, len(self.port_sides) * self.nmodes))
        return P, np.array(T)

    def solve(self, f, fields=False):
        """S (nports x nports) on the fundamental mode at frequency f (Hz); with fields=True also the
        dof vectors u (ndof, nports) for a_1 = 1 at each port."""
        k0 = 2 * np.pi * f / C0
        if self.walls is None:
            kap2, Q = k0 ** 2 + 0j, None
        else:
            kap2, _ = floor_wavenumber(f, self.walls["sigma"], self.walls["height"])
            Q = kap2 * ETA0 / (k0 * surface_impedance(f, self.walls["sigma"]))
        A = (self.K - kap2 * self.M).astype(complex)
        if Q is not None:
            A = A + 1j * Q * self.Mw
        P, T = self._port_vectors(Q)
        beta = branch(kap2 - T ** 2)                                   # (nports, nmodes)
        dm = (1j * beta).ravel()
        fr = self.free
        Af, Pf = A[fr][:, fr], P[fr]
        nm = Pf.shape[1]
        Aug = sp.bmat([[Af, Pf], [Pf.T, sp.diags(-1.0 / dm)]], format="csc")
        lu = spla.splu(Aug, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.1,
                       options=dict(SymmetricMode=True))
        npt = len(self.port_sides)
        rhs = np.zeros((len(fr) + nm, npt), complex)
        for j in range(npt):
            col = j * self.nmodes
            rhs[:len(fr), j] = 2 * dm[col] * Pf[:, col].toarray().ravel()
        X = lu.solve(rhs)
        cfun = (Pf.T @ X[:len(fr)])                                   # (nm, npt): c_m^(i) for each drive
        S = np.array([[cfun[i * self.nmodes, j] for j in range(npt)] for i in range(npt)]) - np.eye(npt)
        self.last = dict(nnz_L=lu.L.nnz, nnz_U=lu.U.nnz, beta=beta, kappa2=kap2)
        if fields:
            u = np.zeros((self.ndof, npt), complex)
            u[fr] = X[:len(fr)]
            return S, u
        return S


# ---------------------------------------------------------------------------- mode matching iris
def iris_mode_matching(a, d, t, f, N):
    """Fundamental-mode S11, S21 of a symmetric thick iris (aperture d centred in width a, thickness
    t, PEC) by mode matching with N modes in the guide and round(N d / a) in the aperture. Reference
    planes: the two faces of the iris. Returns (S11, S21)."""
    k0 = 2 * np.pi * f / C0
    Nd = max(1, int(round(N * d / a)))
    c = (a - d) / 2
    m = np.arange(1, N + 1)
    n = np.arange(1, Nd + 1)
    beta = branch(k0 ** 2 - (m * np.pi / a) ** 2)
    betad = branch(k0 ** 2 - (n * np.pi / d) ** 2)
    # X_nm = int_c^{c+d} sqrt(2/d) sin(n pi (s-c)/d) sqrt(2/a) sin(m pi s/a) ds  (closed form)
    A_ = (n * np.pi / d)[:, None]
    B_ = (m * np.pi / a)[None, :]
    def I(Kc, Ks):
        # int_0^d sin(Kc u) sin(Ks (u + c)) du, elementwise, Kc != +-Ks handled separately
        def cosint(k, ph):     # int_0^d cos(k u + ph) du
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (np.sin(k * d + ph) - np.sin(ph)) / k
            return np.where(np.abs(k) < 1e-12, d * np.cos(ph), r)
        return 0.5 * (cosint(Kc - Ks, -Ks * c) - cosint(Kc + Ks, Ks * c))
    X = np.sqrt(2 / d) * np.sqrt(2 / a) * I(A_ * np.ones_like(B_), B_ * np.ones_like(A_))
    D, Dp = np.diag(beta), np.diag(betad)
    W = np.linalg.inv(Dp + X @ D @ X.T)
    S21 = W @ (2 * X @ D)
    S22 = W @ (Dp - X @ D @ X.T)
    S11 = X.T @ S21 - np.eye(N)
    S12 = X.T @ (S22 + np.eye(Nd))
    # cascade: junction a->d, section of length t, junction d->a (mirror: swap 1 and 2)
    Pd = np.diag(np.exp(-1j * betad * t))
    A = (S11, S12, S21, S22)
    B = (np.zeros((Nd, Nd)), Pd, Pd, np.zeros((Nd, Nd)))
    def star(A, B):
        A11, A12, A21, A22 = A
        B11, B12, B21, B22 = B
        I1 = np.eye(A22.shape[0])
        F = np.linalg.inv(I1 - B11 @ A22)
        G = np.linalg.inv(I1 - A22 @ B11)
        return (A11 + A12 @ B11 @ G @ A21, A12 @ F @ B12, B21 @ G @ A21, B22 + B21 @ A22 @ F @ B12)
    T = star(star(A, B), (S22, S21, S12, S11))
    return T[0][0, 0], T[2][0, 0]


def iris_polygon(a, d, t, L):
    """Polygon of a guide of width a with a centred iris (aperture d, thickness t on 0 <= x <= t) and
    ports at x = -L (side index 11) and x = t + L (side index 5); returns (poly, [port1, port2])."""
    c = (a - d) / 2
    poly = np.array([(-L, 0), (0, 0), (0, c), (t, c), (t, 0), (t + L, 0), (t + L, a), (t, a),
                     (t, c + d), (0, c + d), (0, a), (-L, a)], float)
    return poly, [11, 5]


def straight_polygon(a, L):
    """Straight guide 0 <= x <= L, 0 <= y <= a; ports at x = 0 (side 3) and x = L (side 1)."""
    return np.array([(0, 0), (L, 0), (L, a), (0, a)], float), [3, 1]


if __name__ == "__main__":       # cost probe: python -m sifem.hplane2d h p
    import sys
    import time
    import resource
    h, p = float(sys.argv[1]), int(sys.argv[2])
    t0 = time.perf_counter()
    poly = combiner_outline()
    pr = HPlane(poly, combiner_port_segments(poly), h, p=p, nmodes=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    t1 = time.perf_counter()
    S = pr.solve(20e9)
    t2 = time.perf_counter()
    print(f"h={h} p={p} tris={len(pr.mesh.tris)} ndof={pr.ndof} mesh+asm={t1-t0:.1f}s solve={t2-t1:.1f}s "
          f"nnzLU={pr.last['nnz_L']+pr.last['nnz_U']} rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB")
    print(np.round(np.abs(S), 5))
    print("unitarity", np.abs(S.conj().T @ S - np.eye(4)).max(), "sym", np.abs(S - S.T).max())
