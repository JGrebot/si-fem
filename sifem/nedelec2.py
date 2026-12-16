r"""Second-order Nedelec (edge) elements on tetrahedra for the 3D FEM (order = 2 option of ``fem3d``).

Conventions as in ``sifem.fem3d``: e^{+j w t}, SI units, bilinear (unconjugated) forms. This module
holds the element (basis, element matrices, global DOF numbering, discrete gradient) and the
second-order set-up used by ``fem3d.Problem(..., order=2)`` (``setup_order2``), which reuses
everything of ``fem3d`` that does not depend on the element (ports, materials, impedance walls,
the bordered system, the S-matrix). The port modes come from
``sifem.portmodes2`` (the matching 2D second-order elements). No reused code from elsewhere; the
hierarchical basis is the classical one of J. P. Webb, "Hierarchal vector basis functions of
arbitrary order for triangular and tetrahedral finite elements", IEEE Trans. AP 47 (1999) 1244,
rederived below.

1. Why higher order, and which family
-------------------------------------
With lowest-order (Whitney) elements the S-parameter error is O(h^2) (fem3d section 7): the
discrete wavenumber has a relative dispersion error ~ (beta h)^2, and the phase error after a
length L is ~ beta L (beta h)^2. Going to degree p turns this into (beta h)^{2p}: at p = 2 halving h
divides the error by 16 instead of 4, and the same accuracy needs far fewer unknowns.

Two families of degree 2 exist on a tetrahedron (both are H(curl)-conforming: only the tangential
trace is continuous):
  * Nedelec FIRST kind, degree 2 ("incomplete", "mixed order", Webb's LT/QN: linear tangential,
    quadratic normal): the space R_2 = P_1^3 + { x times q : q homogeneous linear vector }. It
    contains every linear vector field but only the "rotational" part of the quadratics.
    dim = 20 = 2 per edge (6 edges) + 2 per face (4 faces).
  * Nedelec SECOND kind, degree 2 ("complete order 2", full P_2^3): dim = 30 = 3 per edge + 3 per
    face.
Both have their curl in the full space of linear fields (divergence-free part), so the curl, and
hence H, is approximated to O(h^2) in both. The second kind approximates E itself one order better
in L^2 (O(h^3) against O(h^2)), but the error in the energy norm ||curl e|| + k0 ||e|| is
O(h^2) for both, because the curl term limits it. What the S-parameters see is the energy norm:
S (like an eigenvalue) is a stationary value of the bilinear form, so its error is the SQUARE of the
energy-norm error, O(h^4) for both families. The extra 10 DOFs per tetrahedron of the second kind
buy nothing for S, so we use the first kind, degree 2 (20 DOFs). For comparison the order-1 code
is the first kind of degree 1 (Whitney, 6 DOFs, energy error O(h), S error O(h^2)).
"Complete vs incomplete order" is exactly this distinction: the complete space has all
polynomials of degree p, the incomplete one only those needed to make the curl complete of
degree p - 1; the incomplete space is the one in which E and curl E are approximated in balance.

2. The basis (hierarchical) and why it is tangentially continuous
------------------------------------------------------------------
lambda_0..3 are the barycentric coordinates of the tetrahedron, g_i = grad lambda_i (constant).
With the tetrahedron's nodes in increasing global order (``mesh3d``: every row of ``tets`` sorted),
the 20 functions are, for each edge (i, j), i < j, and each face (a, b, c), a < b < c:

    edge, Whitney:      W_ij  = lambda_i g_j - lambda_j g_i                          (6)
    edge, gradient:     G_ij  = grad(lambda_i lambda_j) = lambda_i g_j + lambda_j g_i  (6)
    face:               F1_abc = lambda_c W_ab,    F2_abc = lambda_b W_ac             (8)

Local order: the 6 W on ``TET_EDGES``, the 6 G on the same edges, then F1, F2 for face k =
``TET_FACES[k]`` (the face opposite node k), k = 0..3.

They span R_2: the 12 edge functions span the linear fields of the space (W: constant tangential
part along its edge; G: linear tangential part with zero mean), the face functions add the
quadratic rotational part; 20 independent functions in a space of dimension 20. (The third cyclic
face function is dependent: lambda_c W_ab + lambda_a W_bc + lambda_b W_ca = 0.) check_18 verifies
the span numerically (exact reproduction of every field of R_2, not of a full quadratic).

Tangential traces (what makes the global space H(curl)-conforming). On a face, the barycentric
coordinate of the opposite node vanishes, and its gradient has no tangential component there
(lambda is constant, 0, on that face). Hence:
  * W_ij and G_ij have zero tangential trace on every face not containing edge (i, j); on a face
    containing it, their trace is the same formula with the face's 2D barycentrics;
  * F1, F2 of face (a, b, c) have zero tangential trace on the other three faces (each misses one of
    a, b, c, which kills either the factor lambda or the W), and on (a, b, c) itself their trace is
    the 2D formula of that face.
So the tangential trace on a face depends only on the 8 DOFs of that face (its 3 edges x 2 and its
own 2), through formulas that use only the face's 3 global node numbers. Two tetrahedra sharing a
face see the same 8 global DOFs and compute the same trace, provided both name the functions the
same way. That is the orientation question, and the sorted-vertex convention answers it:
  * edge DOFs: W_ij with i < j (global order) is the function oriented from the smaller to the
    larger global node, the same in every tetrahedron; G_ij is symmetric in i, j (no orientation);
  * face DOFs: F1 = lambda_c W_ab and F2 = lambda_b W_ac are defined with (a, b, c) the face's
    nodes in INCREASING GLOBAL order. Both tetrahedra sharing the face sort its nodes the same way,
    so they build the same two functions: no sign and no permutation bookkeeping, for the same
    reason as for the edges.

DOF meaning. Along edge (i, j) the tangential component of W_ij is constant with line integral 1,
and G_ij integrates to lambda_i lambda_j |_{ends} = 0; every other function has zero tangential
component on that edge. So the W-coefficient is still the line integral of E along the edge (volts),
and the restriction of the space to the W functions is exactly the order-1 Whitney space: the
basis is hierarchical (order 1 is a subspace, the first block of DOFs).

Global numbering (``Dofs2``): n_e edges, n_f faces (all faces of the mesh, interior included):
    DOF e          : W of global edge e                 (0 <= e < n_e)
    DOF n_e + e    : G of global edge e
    DOF 2 n_e + 2 f, 2 n_e + 2 f + 1 : F1, F2 of global face f (rows of ``Dofs2.faces``, sorted)
n_dofs = 2 n_e + 2 n_f, about 5-6 times the edge count.

3. Gradients are in the space (exact sequence), and the discrete gradient matrix
---------------------------------------------------------------------------------
Take the scalar quadratic (P2) space with the hierarchical basis lambda_v (vertices) and
lambda_i lambda_j (edges). Since sum_v lambda_v = 1, grad lambda_v = sum over edges (i, j) at v of
+-W_ij (+ if v = j, the head; - if v = i); and grad(lambda_i lambda_j) = G_ij by definition. So
grad P2 is contained in the edge space, with the integer matrix D (``Dofs2.gradient``):

    (D phi)_e = phi_head(e) - phi_tail(e)       (W block: the incidence matrix, as in order 1)
    (D phi)_{n_e + e} = phi_edge(e)             (G block: identity)

and curl(D phi) = 0. On a simply connected domain these are all the curl-free fields of the space
(the sequence P2 -> R_2 -> RT_2 -> P1 is exact). This matters as for order 1 (fem3d section 5): the
null space of the discrete curl-curl matrix is exactly the discrete gradients, so no spurious modes;
with k0 > 0 they only see the mass term. check_18 tests K D = 0 to round-off.

4. Element matrices (exact integration)
---------------------------------------
Every basis function is a sum of terms coef * lambda^alpha * g_c (alpha a multi-index of degree
<= 2, g_c one of the four gradients). On a d-simplex of measure V the exact integral of a monomial
in the barycentrics is

    int lambda_0^a0 ... lambda_d^ad dV = V d! a0! ... ad! / (a0 + ... + ad + d)!,

so with the Gram matrix GG_cd = g_c . g_d (geometry) the mass matrix is

    T_ab = int phi_a . phi_b dV = V sum_{c,d} Q_ab,cd GG_cd,
    Q_ab,cd = sum over terms (s of a, t of b, with g_{c_s} = g_c, g_{c_t} = g_d) coef_s coef_t
              I(alpha_s + alpha_t) / V,

a 20 x 20 x 4 x 4 reference tensor that depends on nothing geometric: it is computed once from the
formula above (exact, no quadrature). For the curl, curl(f g_c) = grad f x g_c and
grad lambda^alpha = sum_e alpha_e lambda^{alpha - 1_e} g_e, so curl phi_a is a sum of
coef * lambda^beta * (g_e x g_c) over the 6 node pairs e < c; with
W_pq = (g_e x g_c) . (g_f x g_d) for pairs p = (e, c), q = (f, d),

    K_ab = int curl phi_a . curl phi_b dV = V sum_{p,q} R_ab,pq W_pq,

R again a reference tensor (20 x 20 x 6 x 6). The integrands are of degree 4 (mass) and 2 (curl),
integrated exactly. check_18 compares T and K against an independent high-order quadrature with
pointwise evaluation and a finite-difference curl. As for order 1, K_r and T_r are assembled once
per region; a frequency sweep only forms A0 = sum_r mu_r^-1 K_r - k0^2 eps_r T_r.

5. Boundary conditions
----------------------
  * PEC (n x E = 0, essential): every DOF whose function has a nonzero tangential trace on a PEC
    face is removed: both DOFs of every edge of a PEC face, and both DOFs of the PEC face itself.
    (A face whose three edges are PEC but which is not itself PEC keeps its two face DOFs: its face
    functions vanish tangentially on the edges.) Interior PEC sheets (``pec_surfaces``): same, with
    their triangles as faces.
  * PMC (n x H = 0): natural, nothing to do.
  * Surface impedance (fem3d section 9): + (j w mu0 / Z_s) int E_t . F_t dS. On a wall triangle the
    trace of the 3D basis is the 2D second-order basis of the triangle (section 2), so the wall
    term is an 8 x 8 face mass matrix per triangle, M = A sum Q2_ab,cd GG_cd with the 2D reference
    tensor (degree-4 integrand, exact) and in-plane gradients (``face_mass_matrices2``).

6. Ports
--------
On a port face the trace of the 3D space is the 2D first-kind degree-2 edge space of the port
triangles (section 2), with 8 DOFs per triangle numbered by the same rules (edge (lo, hi) in
increasing global order, face functions on the sorted triple). ``portmodes2`` solves the
Lee-Sun-Cendes eigenproblem in exactly that space (E_t second-order edge, phi quadratic), and
because the port mesh numbers its nodes in increasing global order, its edge and face functions are
the traces of the 3D ones, DOF for DOF, with sign +1. The port term of fem3d section 3 is derived
from linearity alone: the 3D field's trace is E_t = sum_k x_k phi_k (k over the port's trace DOFs),
its modal amplitude is c = int (E_t x h_m).z dA / N_m = (u . x) / N_m with
u_k = int (phi_k x h_m).z dA, and the boundary term -j w mu0 oint (n x H).F dS with H_t = (2a - c) h_m
gives the same rank-one block + (j w mu0 / N_m) (u.x)(u.y) and right side 2 j w mu0 a (u.y). Nothing
in it depends on the element; only u now has one entry per port trace DOF (edge W, edge G, face F1,
F2), computed by ``PortMode2.u_vector`` with a quadrature exact for its degree-4 integrand. The
bordered system, reciprocity S = S^T and the energy identities (fem3d section 6 and 9) carry over
unchanged (complex symmetric matrices, same algebra).

7. Expected convergence
-----------------------
Smooth fields: energy-norm error O(h^2); port beta O(h^4) (check 19); S-parameters, including the
phase of a travelling wave, O(h^4) (the dispersion error of second-order edge elements is
(beta h)^4). Pollution: the phase error still grows with the electrical length, but much more
slowly. Field singularities (re-entrant corners, field ~ r^{lambda - 1}, lambda = 2/3 at 270 deg)
cap the rate on quasi-uniform meshes at O(h^{2 lambda}) for S whatever p; restoring O(h^4) needs a
mesh graded towards the singular edges (``sifem.hplane2d`` section 5).

8. Cost
-------
About 2 n_e + 2 n_f ~ 6.5 x n_tets unknowns (order 1: ~1.2 x n_tets) and 20 x 20 element
matrices: per unknown the matrix has ~2-3 times more nonzeros than order 1, so at EQUAL h the LU
is much larger. The point is equal accuracy: at h_2 ~ 2 h_1 or more, order 2 has fewer unknowns and
a smaller LU for a better answer. ``fem3d.Problem.solve`` reports the same statistics.
"""
import time
from math import factorial

import numpy as np
import scipy.sparse as sps

from sifem.fem3d import Problem, _PortGeometry, _material
from sifem.mesh3d import TET_EDGES, TET_FACES

TRI_EDGES = np.array([[0, 1], [0, 2], [1, 2]])
TRI_FACES = np.array([[0, 1, 2]])


# ---------------------------------------------------------------------------------------------
# symbolic basis: each function = list of terms (coef, alpha (nv,), c)  ->  coef lambda^alpha g_c
def _unit(i, nv):
    u = np.zeros(nv, int)
    u[i] = 1
    return u


def basis_terms(nv):
    """The second-order (first kind) basis on a simplex with nv = 4 (tet) or 3 (triangle) vertices,
    in local order: W on the edges, G on the edges, (F1, F2) per face (section 2)."""
    edges, faces = (TET_EDGES, TET_FACES) if nv == 4 else (TRI_EDGES, TRI_FACES)
    u = lambda i: _unit(i, nv)
    out = []
    for i, j in edges:                                  # W_ij = l_i g_j - l_j g_i
        out.append([(1.0, u(i), j), (-1.0, u(j), i)])
    for i, j in edges:                                  # G_ij = l_i g_j + l_j g_i
        out.append([(1.0, u(i), j), (1.0, u(j), i)])
    for a, b, c in faces:                               # F1 = l_c W_ab, F2 = l_b W_ac
        out.append([(1.0, u(c) + u(a), b), (-1.0, u(c) + u(b), a)])
        out.append([(1.0, u(b) + u(a), c), (-1.0, u(b) + u(c), a)])
    return out


def scalar_p2_terms(nv):
    """Hierarchical P2 basis: lambda_v (vertices), then lambda_i lambda_j (edges): (coef, alpha)."""
    edges = TET_EDGES if nv == 4 else TRI_EDGES
    out = [[(1.0, _unit(v, nv))] for v in range(nv)]
    out += [[(1.0, _unit(i, nv) + _unit(j, nv))] for i, j in edges]
    return out


def mono_integral(alpha):
    """int lambda^alpha over a simplex of dimension d = len(alpha) - 1, divided by its measure."""
    d = len(alpha) - 1
    return factorial(d) * np.prod([factorial(int(a)) for a in alpha]) / factorial(int(sum(alpha)) + d)


def _pairs(nv):
    """Node pairs (e, c), e < c, indexing the cross products g_e x g_c."""
    return TET_EDGES if nv == 4 else TRI_EDGES


def curl_terms(terms, nv):
    """curl of a basis function as terms (coef, beta, pair index): curl(l^a g_c) = sum_e a_e
    l^(a - 1_e) g_e x g_c, with g_e x g_c = +-(cross of the sorted pair)."""
    P = {tuple(p): k for k, p in enumerate(_pairs(nv))}
    out = []
    for coef, alpha, c in terms:
        for e in range(nv):
            if alpha[e] == 0 or e == c:
                continue
            sgn = 1.0 if e < c else -1.0
            out.append((coef * alpha[e] * sgn, alpha - _unit(e, nv), P[(min(e, c), max(e, c))]))
    return out


def reference_tensors(nv):
    """Q (nb, nb, nv, nv) and R (nb, nb, np, np): T = V Q:GG, K = V R:W (section 4); and the P2
    scalar mass (nphi, nphi)/V."""
    B = basis_terms(nv)
    nb, npair = len(B), len(_pairs(nv))
    Q = np.zeros((nb, nb, nv, nv))
    R = np.zeros((nb, nb, npair, npair))
    C = [curl_terms(t, nv) for t in B]
    for a in range(nb):
        for b in range(nb):
            for ca, aa, ga in B[a]:
                for cb, ab, gb in B[b]:
                    Q[a, b, ga, gb] += ca * cb * mono_integral(aa + ab)
            for ca, aa, pa in C[a]:
                for cb, ab, pb in C[b]:
                    R[a, b, pa, pb] += ca * cb * mono_integral(aa + ab)
    S = scalar_p2_terms(nv)
    Mphi = np.array([[sum(c1 * c2 * mono_integral(a1 + a2) for c1, a1 in s for c2, a2 in t)
                      for t in S] for s in S])
    return Q, R, Mphi


_REF = {}


def ref(nv):
    if nv not in _REF:
        _REF[nv] = reference_tensors(nv)
    return _REF[nv]


class _Evaluator:
    """Pointwise values of the basis: phi_a(lambda) = sum_c B[a, c](lambda) g_c and
    curl phi_a = sum_p CB[a, p](lambda) (g_e x g_c)_p, vectorised over points."""

    def __init__(self, nv):
        self.nv = nv
        B = basis_terms(nv)
        self.nb = len(B)
        self.terms = [(a, coef, alpha, c) for a, t in enumerate(B) for coef, alpha, c in t]
        self.cterms = [(a, coef, alpha, p) for a, t in enumerate(B)
                       for coef, alpha, p in curl_terms(t, nv)]

    @staticmethod
    def _mono(lam, alpha):
        out = np.ones(len(lam))
        for v, k in enumerate(alpha):
            if k:
                out = out * lam[:, v] ** k
        return out

    def coeffs(self, lam):
        """B (K, nb, nv)."""
        lam = np.atleast_2d(lam)
        out = np.zeros((len(lam), self.nb, self.nv))
        for a, coef, alpha, c in self.terms:
            out[:, a, c] += coef * self._mono(lam, alpha)
        return out

    def curl_coeffs(self, lam):
        """CB (K, nb, npairs)."""
        lam = np.atleast_2d(lam)
        out = np.zeros((len(lam), self.nb, len(_pairs(self.nv))))
        for a, coef, alpha, p in self.cterms:
            out[:, a, p] += coef * self._mono(lam, alpha)
        return out


EVAL3 = _Evaluator(4)
EVAL2 = _Evaluator(3)


# ---------------------------------------------------------------------------------------------
# geometry
def tet_gradients(P):
    """Volumes (M,) and barycentric gradients g (M, 4, 3) of tetrahedra with vertices P (M, 4, 3)."""
    D = P[:, 1:] - P[:, :1]
    vol = np.abs(np.linalg.det(D)) / 6.0
    if np.any(vol <= 0):
        raise ValueError("degenerate tetrahedron")
    g = np.empty_like(P)
    g[:, 1:] = np.transpose(np.linalg.inv(D), (0, 2, 1))
    g[:, 0] = -g[:, 1:].sum(axis=1)
    return vol, g


def tri_gradients_3d(P):
    """Areas (K,), unit normals (K, 3) and in-plane barycentric gradients (K, 3, 3) of triangles
    P (K, 3, 3) embedded in 3D."""
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    if np.any(area <= 0):
        raise ValueError("degenerate triangle")
    nh = nrm / (2 * area)[:, None]
    g = np.empty_like(P)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        g[:, i] = np.cross(nh, P[:, k] - P[:, j]) / (2 * area)[:, None]
    return area, nh, g


def pair_cross(g, nv):
    """Cross products g_e x g_c for the sorted node pairs: (M, npairs, 3)."""
    p = _pairs(nv)
    return np.cross(g[:, p[:, 0]], g[:, p[:, 1]])


def element_matrices2(P):
    """Curl-curl K (M, 20, 20) and mass T (M, 20, 20) of tetrahedra with vertices P (M, 4, 3)
    (sorted global order), without material factors; volumes (M,)."""
    Q, R, _ = ref(4)
    vol, g = tet_gradients(P)
    GG = np.einsum("mcd,mkd->mck", g, g).reshape(len(P), 16)
    X = pair_cross(g, 4)
    W = np.einsum("mpd,mqd->mpq", X, X).reshape(len(P), 36)
    T = (GG @ Q.reshape(400, 16).T).reshape(-1, 20, 20) * vol[:, None, None]
    K = (W @ R.reshape(400, 36).T).reshape(-1, 20, 20) * vol[:, None, None]
    return K, T, vol


def face_mass_matrices2(P):
    """Second-order tangential face mass matrices (K, 8, 8) of triangles P (K, 3, 3) (sorted global
    vertex order), and their areas: int phi_a . phi_b dA of the 2D traces (section 5)."""
    Q, _, _ = ref(3)
    area, _, g = tri_gradients_3d(P)
    GG = np.einsum("mcd,mkd->mck", g, g).reshape(len(P), 9)
    return (GG @ Q.reshape(64, 9).T).reshape(-1, 8, 8) * area[:, None, None], area


# ---------------------------------------------------------------------------------------------
# global DOFs
class Dofs2:
    """Global DOF numbering of the second-order space on a Mesh3D (section 2)."""

    def __init__(self, mesh):
        self.mesh = mesh
        n = len(mesh.nodes)
        self.n_nodes = n
        faces = mesh.tets[:, TET_FACES].reshape(-1, 3)          # sorted rows
        key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
        self.face_key, inv = np.unique(key, return_inverse=True)
        self.faces = np.c_[self.face_key // (n * n), (self.face_key // n) % n, self.face_key % n]
        self.tet_faces = inv.reshape(-1, 4)
        ne, nf = mesh.n_edges, len(self.faces)
        self.n_edges, self.n_faces = ne, nf
        self.n_dofs = 2 * ne + 2 * nf
        te = mesh.tet_edges
        fd = 2 * ne + 2 * self.tet_faces                          # (M, 4)
        self.tet_dofs = np.c_[te, ne + te, np.stack([fd, fd + 1], axis=2).reshape(-1, 8)]

    def face_index(self, tris):
        """Global face numbers of triangles (K, 3) (any vertex order); raises if not a mesh face."""
        n = self.n_nodes
        t = np.sort(np.asarray(tris, np.int64), axis=1)
        k = (t[:, 0] * n + t[:, 1]) * n + t[:, 2]
        i = np.minimum(np.searchsorted(self.face_key, k), len(self.face_key) - 1)
        if np.any(self.face_key[i] != k):
            raise ValueError("triangle is not a face of the mesh")
        return i

    def tri_dofs(self, tris):
        """Global DOFs (K, 8) of the trace on triangles (K, 3), in the local triangle order of
        ``basis_terms(3)``: W on edges (0,1), (0,2), (1,2) of the sorted triangle, G on the same,
        F1, F2."""
        t = np.sort(np.asarray(tris, np.int64), axis=1)
        e = self.mesh.edge_index(t[:, TRI_EDGES].reshape(-1, 2)).reshape(-1, 3)
        if np.any(e < 0):
            raise RuntimeError("triangle edge not found in the mesh")
        f = self.face_index(t)
        ne = self.n_edges
        return np.c_[e, ne + e, 2 * ne + 2 * f, 2 * ne + 2 * f + 1]

    def edge_dofs(self, edges):
        """Both DOFs (W, G) of global edges: (K, 2)."""
        e = np.asarray(edges, np.int64)
        return np.c_[e, self.n_edges + e]

    def face_dofs(self, faces):
        f = np.asarray(faces, np.int64)
        return np.c_[2 * self.n_edges + 2 * f, 2 * self.n_edges + 2 * f + 1]

    def gradient(self):
        """Discrete gradient D (n_dofs x (n_nodes + n_edges)) from hierarchical P2 coefficients
        (vertex values, then edge-bubble coefficients of lambda_i lambda_j) (section 3)."""
        E = self.mesh.edges
        ne, n = self.n_edges, self.n_nodes
        r = np.r_[np.arange(ne), np.arange(ne), ne + np.arange(ne)]
        c = np.r_[E[:, 1], E[:, 0], n + np.arange(ne)]
        v = np.r_[np.ones(ne), -np.ones(ne), np.ones(ne)]
        return sps.csr_matrix((v, (r, c)), shape=(self.n_dofs, n + ne))


def assemble_regions2(mesh, dofs, chunk=20000):
    """Real symmetric K_r, T_r (CSR, n_dofs x n_dofs) per region, assembled in chunks of tets."""
    nd = dofs.n_dofs
    out = {}
    for r, name in enumerate(mesh.regions):
        sel = np.flatnonzero(mesh.tet_region == r)
        Kr = sps.csr_matrix((nd, nd))
        Tr = sps.csr_matrix((nd, nd))
        for s in range(0, len(sel), chunk):
            idx = sel[s:s + chunk]
            K, T, _ = element_matrices2(mesh.nodes[mesh.tets[idx]])
            D = dofs.tet_dofs[idx]
            rows = np.repeat(D, 20, axis=1).ravel()
            cols = np.tile(D, 20).ravel()
            Kr = Kr + sps.coo_matrix((K.ravel(), (rows, cols)), shape=(nd, nd)).tocsr()
            Tr = Tr + sps.coo_matrix((T.ravel(), (rows, cols)), shape=(nd, nd)).tocsr()
        out[name] = (Kr, Tr)
    return out


def wall_matrix2(mesh, dofs, faces):
    """Assembled second-order wall mass matrix (n_dofs x n_dofs) of boundary faces (indices into
    ``mesh.bfaces``) and the DOFs it touches."""
    F = mesh.bfaces[np.asarray(faces, np.int64)]
    M, _ = face_mass_matrices2(mesh.nodes[F])
    D = dofs.tri_dofs(F)
    rows = np.repeat(D, 8, axis=1).ravel()
    cols = np.tile(D, 8).ravel()
    nd = dofs.n_dofs
    return sps.coo_matrix((M.ravel(), (rows, cols)), shape=(nd, nd)).tocsr(), D


# ---------------------------------------------------------------------------------------------
# ports
class _PortGeometry2(_PortGeometry):
    """fem3d's port geometry plus the map from the 2D second-order port DOFs to 3D DOFs.

    After construction ``gedges`` holds the GLOBAL 3D DOF of every 2D port DOF, in the 2D order of
    ``portmodes2.PortMesh2`` (W on port edges, G on port edges, F1/F2 per port triangle), so that
    ``fem3d.Problem.system`` places u_vector entries unchanged. ``gedges1`` keeps the edge numbers."""

    def __init__(self, mesh, port, pec_edge, dofs):
        super().__init__(mesh, port, pec_edge)
        self.gedges1 = self.gedges
        gtris = self.gnodes[self.tris]                       # port triangles, global nodes
        gface = dofs.face_index(gtris)
        ne = dofs.n_edges
        self.gedges = np.r_[self.gedges1, ne + self.gedges1,
                            np.c_[2 * ne + 2 * gface, 2 * ne + 2 * gface + 1].ravel()]

    def port_mesh(self, mesh, eps_spec, mu_spec, freq):
        from sifem.portmodes2 import PortMesh2
        reg = mesh.tet_region[self.tet]
        eps = np.array([_material(eps_spec, mesh.regions[r], freq) for r in reg])
        mu = np.array([_material(mu_spec, mesh.regions[r], freq) for r in reg])
        pm = PortMesh2(self.xy, self.tris, eps_r=eps, mu_r=mu, pmc=self.pmc_pred, pec=self.pec_pred)
        if not np.array_equal(pm.edges, self.pedges):
            raise RuntimeError("port mesh edge numbering differs from the 3D mapping")
        if pm.n_dofs != len(self.gedges):
            raise RuntimeError("port DOF count differs from the 3D mapping")
        return pm


# ---------------------------------------------------------------------------------------------
def setup_order2(pr, kind, pec_surfaces):
    """Second-order part of the problem set-up (section 5): DOF numbering, PEC elimination, wall
    matrices, port geometries, region matrices. ``kind`` classifies ``mesh.bfaces`` (0 PEC, 1 port,
    2 PMC, 3 impedance wall), as computed by the caller; sets the attributes fem3d.Problem uses."""
    mesh = pr.mesh
    t = time.perf_counter()
    pr.dofs = dofs = Dofs2(mesh)
    pec_tris = [mesh.bfaces[kind == 0]] + [mesh.surface(n) for n in pec_surfaces]
    pec_tris = np.vstack(pec_tris) if pec_tris else np.zeros((0, 3), np.int64)
    pec_edge = np.zeros(mesh.n_edges, bool)
    pec_edge[mesh.edge_index(pec_tris[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2))] = True
    pec_dof = np.zeros(dofs.n_dofs, bool)
    pec_dof[dofs.edge_dofs(np.flatnonzero(pec_edge)).ravel()] = True
    if len(pec_tris):
        pec_dof[dofs.face_dofs(dofs.face_index(pec_tris)).ravel()] = True
    pr.pec_edge, pr.pec_dof = pec_edge, pec_dof
    pr.free = np.flatnonzero(~pec_dof)
    pr.free_index = np.full(dofs.n_dofs, -1)
    pr.free_index[pr.free] = np.arange(len(pr.free))
    rim_edge = pec_edge
    pr.M_walls = []
    if pr.walls:
        rim_edge = pec_edge.copy()
        for wall in pr.walls:
            Mw, _ = wall_matrix2(mesh, dofs, wall.faces)
            F = mesh.bfaces[np.asarray(wall.faces, np.int64)]
            rim_edge[mesh.edge_index(F[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2))] = True
            pr.M_walls.append(Mw)
    pr.geo = [_PortGeometry2(mesh, p, rim_edge, dofs) for p in pr.ports]
    pr.KT = assemble_regions2(mesh, dofs)
    pr.t_assemble = time.perf_counter() - t
    pr._locator = None


class Problem2(Problem):
    """``fem3d.Problem(..., order=2)``, kept as a name for the checks written before the integration."""

    def __init__(self, *args, **kw):
        super().__init__(*args, order=2, **kw)


def field_at2(problem, x, points):
    """E (K, 3) at points from the n_dofs coefficients x of a second-order Problem; NaN outside."""
    from scipy.spatial import cKDTree
    mesh, dofs = problem.mesh, problem.dofs
    points = np.atleast_2d(np.asarray(points, float))
    if problem._locator is None:
        P = mesh.nodes[mesh.tets]
        problem._locator = (cKDTree(P.mean(axis=1)), P[:, 0], np.linalg.inv(P[:, 1:] - P[:, :1]))
    tree, p0, Dinv = problem._locator
    _, cand = tree.query(points, k=min(32, len(mesh.tets)))
    out = np.full((len(points), 3), np.nan, complex)
    for q in range(len(points)):
        for t in cand[q]:
            xi = (points[q] - p0[t]) @ Dinv[t]
            lam = np.r_[1 - xi.sum(), xi]
            if lam.min() > -1e-9:
                out[q] = eval_field(mesh.nodes[mesh.tets[t]][None], lam[None], x[dofs.tet_dofs[t]][None])[0]
                break
    return out


def eval_field(P, lam, coef):
    """E = sum_a coef_a phi_a at barycentric points lam (K, 4) of tets P (K, 4, 3); coef (K, 20)."""
    _, g = tet_gradients(P)
    B = EVAL3.coeffs(lam)                                   # (K, 20, 4)
    return np.einsum("ka,kac,kcd->kd", coef, B, g)


def eval_curl(P, lam, coef):
    """curl E at barycentric points lam (K, 4) of tets P (K, 4, 3); coef (K, 20)."""
    _, g = tet_gradients(P)
    CB = EVAL3.curl_coeffs(lam)                             # (K, 20, 6)
    return np.einsum("ka,kap,kpd->kd", coef, CB, pair_cross(g, 4))
