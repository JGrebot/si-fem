r"""Second-order waveport modes (2D), the port solver matching the 3D second-order elements.

Conventions and formulation exactly as ``sifem.portmodes`` (e^{+j w t}, exp(-j beta z), SI units,
bilinear forms, Lee-Sun-Cendes substitution E_z = -j beta phi, 1 W normalisation, phase from an
integration line, u-vector for the 3D port term). Only the discrete spaces change; this module
derives what changes. No reused code beyond ``sifem.portmodes`` (subclassed: mesh bookkeeping,
boundary-condition predicates, point location, path integrals, normalisation, impedances).

1. Spaces
---------
The 3D second-order space (``sifem.nedelec2``, Nedelec first kind of degree 2) has, on every face, a
tangential trace in the 2D first-kind degree-2 edge space of that triangle. So the port mode must be
expanded in that 2D space, with the same functions, or the 3D field and the port modes would not
match DOF for DOF. On a triangle with barycentrics lambda_0..2 (vertices in increasing global
order), g_i = grad lambda_i, the 8 functions are

    W_ij = lambda_i g_j - lambda_j g_i,   G_ij = grad(lambda_i lambda_j)  on edges (0,1), (0,2), (1,2),
    F1 = lambda_2 W_01,   F2 = lambda_1 W_02                                  (face of the triangle),

tangentially continuous across triangle edges for the same reason as in 3D (``nedelec2`` section 2:
an edge's functions use only its two global node numbers, in increasing order; the face functions
vanish tangentially on all three edges). Global 2D DOFs: W of edge k (k < n_e), G of edge k
(n_e + k), F1, F2 of triangle m (2 n_e + 2 m, 2 n_e + 2 m + 1). Edges are numbered as in
``portmodes.PortMesh`` (np.unique of sorted node pairs), so the 3D map of fem3d carries over.

The potential phi (E_z = -j beta phi) is taken in the quadratic space P2 with the hierarchical basis
lambda_v (vertex v), lambda_i lambda_j (edge (i, j)): n_nodes + n_e unknowns. P2 is the right
partner because grad P2 is contained in the edge space, exactly (discrete gradient D: on edge
(lo, hi) the W-coefficient of grad phi is phi_hi - phi_lo and the G-coefficient is the edge-bubble
coefficient of phi; ``nedelec2`` section 3). This is the 2D exact sequence P2 -> NED1_2 -> P1, which
is what keeps the spectrum free of spurious modes (``portmodes`` section 3, same argument).

2. The pencil
-------------
With T_w = int w W_a . W_b, K = int mu^-1 curl W_a curl W_b (now for the 8 edge-type functions),
M_eps = int eps L_m L_n (P2), the Lee-Sun-Cendes form of ``portmodes`` section 2 gives

    [ K - k0^2 T_eps   0 ] [e  ]            [ T_mu        -T_mu D                   ] [e  ]
    [ 0                0 ] [phi]  = beta^2 (-[ -D^T T_mu   D^T T_mu D - k0^2 M_eps   ]) [phi]

because int mu^-1 W_a . grad L_n = (T_mu D)_an and int mu^-1 grad L_m . grad L_n = (D^T T_mu D)_mn
EXACTLY: grad L_n is the edge-space field D[:, n] pointwise. Element integrals by the exact simplex
monomial formula (``nedelec2`` section 4; integrands of degree 4 at most). PEC (rim) edges remove
both edge DOFs (W, G) and the phi unknowns of their vertices and of the edge itself (E_z, tangential
to the wall, vanishes there); face DOFs are never PEC. PMC: natural. Solved by shift-invert Arnoldi
as in ``portmodes``.

3. Fields and integrals
-----------------------
E_t = sum e_a phi_a, E_z = -j beta phi, H_t = (beta / (w mu0 mu_r)) z x (E_t - grad phi),
H_z = (j / (w mu0 mu_r)) curl_t E_t, all quadratic (or lower) on each triangle. Power, cross norm and
the u-vector u_k = int (phi_k x h).z dA have integrands of degree 4: they use the 7-point Dunavant
rule (degree 5, exact). Line integrals (voltage, phase reference): E_t is quadratic along a straight
piece of path inside a triangle, so 2-point Gauss on every piece is exact.

4. Expected convergence
-----------------------
beta^2 (and beta) O(h^4) on smooth problems (the eigenvalue error is the square of the energy-norm
error, O(h^2)); power-type integrals O(h^4); fields O(h^2). A curved boundary replaced by its
inscribed polygon (coax) adds an O(h^2) geometric error, which then dominates: straight-sided
second-order elements do not cure the geometry (check_19 shows it).
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.constants import c as C0, epsilon_0 as EPS0, mu_0 as MU0

from sifem.nedelec2 import EVAL2, TRI_EDGES, ref
from sifem.portmodes import PortMesh, PortMode

_s15 = np.sqrt(15.0)
_pa, _pb = (6 - _s15) / 21, (6 + _s15) / 21
D7 = np.array([[1 / 3, 1 / 3, 1 / 3, 9 / 40],
               *[[*np.roll([1 - 2 * _pa, _pa, _pa], k), (155 - _s15) / 1200] for k in range(3)],
               *[[*np.roll([1 - 2 * _pb, _pb, _pb], k), (155 + _s15) / 1200] for k in range(3)]])
_G2 = 0.5 / np.sqrt(3.0)                                   # 2-point Gauss offsets (fraction of piece)


def _cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


class PortMesh2(PortMesh):
    """``PortMesh`` with the second-order DOF structure (section 1). Same arguments.

    Added: ``stris`` (triangles with sorted vertices, the basis convention), ``sg`` (their
    barycentric gradients), ``tri_dofs`` (M, 8), ``tri_phi`` (M, 6), ``n_dofs``, ``n_phi``, the
    gradient matrix ``D``; ``free_e`` / ``free_n`` now index the second-order DOFs and phi unknowns.
    ``locate``, ``quad_midpoints`` and ``segment_pieces`` return barycentrics in the SORTED vertex
    order (``quad_midpoints`` is the 7-point rule, ``segment_pieces`` 2 Gauss points per piece)."""

    order = 2

    def __init__(self, nodes, tris, eps_r=1.0, mu_r=1.0, pmc=None, pec=None):
        super().__init__(nodes, tris, eps_r=eps_r, mu_r=mu_r, pmc=pmc, pec=pec)
        self.perm = np.argsort(self.tris, axis=1)
        self.stris = np.take_along_axis(self.tris, self.perm, axis=1)
        P = self.nodes[self.stris]
        Dm = P[:, 1:] - P[:, :1]                              # (M, 2, 2) rows p1 - p0, p2 - p0
        g = np.empty((len(P), 3, 2))
        g[:, 1:] = np.transpose(np.linalg.inv(Dm), (0, 2, 1))
        g[:, 0] = -g[:, 1:].sum(axis=1)
        self.sg = g
        nn, ne, M = len(self.nodes), len(self.edges), len(self.tris)
        key = self.edges[:, 0] * nn + self.edges[:, 1]
        pairs = self.stris[:, TRI_EDGES]                      # (M, 3, 2), sorted pairs
        self.stri_edges = np.searchsorted(key, pairs[..., 0] * nn + pairs[..., 1])
        self.n_dofs = 2 * ne + 2 * M
        self.n_phi = nn + ne
        fd = 2 * ne + 2 * np.arange(M)
        self.tri_dofs = np.c_[self.stri_edges, ne + self.stri_edges, fd, fd + 1]
        self.tri_phi = np.c_[self.stris, nn + self.stri_edges]
        pec_dof = np.zeros(self.n_dofs, bool)
        pec_dof[np.flatnonzero(self.pec_edge)] = True
        pec_dof[ne + np.flatnonzero(self.pec_edge)] = True
        pec_phi = np.r_[self.pec_node, self.pec_edge]
        self.pec_dof, self.pec_phi = pec_dof, pec_phi
        self.free_e = np.flatnonzero(~pec_dof)
        self.free_n = np.flatnonzero(~pec_phi)
        E = self.edges
        r = np.r_[np.arange(ne), np.arange(ne), ne + np.arange(ne)]
        c = np.r_[E[:, 1], E[:, 0], nn + np.arange(ne)]
        v = np.r_[np.ones(ne), -np.ones(ne), np.ones(ne)]
        self.D = sps.csr_matrix((v, (r, c)), shape=(self.n_dofs, self.n_phi))

    # -- geometry helpers (sorted barycentrics) -----------------------------------------
    def locate(self, xy):
        t, lam = super().locate(xy)
        ok = t >= 0
        out = lam.copy()
        out[ok] = np.take_along_axis(lam[ok], self.perm[t[ok]], axis=1)
        return t, out

    def quad_midpoints(self):
        """7-point degree-5 rule on every triangle: (tri, sorted bary, weights in m^2)."""
        M = len(self.tris)
        t = np.repeat(np.arange(M), 7)
        lam = np.tile(D7[:, :3], (M, 1))
        w = np.repeat(self.area, 7) * np.tile(D7[:, 3], M)
        return t, lam, w

    def segment_pieces(self, p0, p1):
        """Pieces of p0 -> p1 between mesh-edge crossings, 2 Gauss points each: (tri, sorted bary,
        dl weighted) with sum F . dl the exact line integral of a quadratic field."""
        t, lam, dl = super().segment_pieces(p0, p1)
        mids = np.einsum("kn,knd->kd", lam, self.nodes[self.stris[t]])
        pts = np.r_[mids - _G2 * dl, mids + _G2 * dl]
        tq, lq = self.locate(pts)
        if np.any(tq < 0):
            raise ValueError("integration path leaves the port mesh")
        return tq, lq, np.r_[dl, dl] / 2

    def basis2(self, t, lam):
        """The 8 functions of triangle t at sorted barycentrics lam: (K, 8, 2)."""
        return np.einsum("kac,kcd->kad", EVAL2.coeffs(lam), self.sg[t])

    def curl2(self, t, lam):
        """Scalar curl of the 8 functions: (K, 8)."""
        g = self.sg[t]
        cz = _cross2(g[:, TRI_EDGES[:, 0]], g[:, TRI_EDGES[:, 1]])      # (K, 3)
        return np.einsum("kap,kp->ka", EVAL2.curl_coeffs(lam), cz)

    @staticmethod
    def p2_values(lam):
        """Hierarchical P2 functions at lam: (K, 6)."""
        e = TRI_EDGES
        return np.c_[lam, lam[:, e[:, 0]] * lam[:, e[:, 1]]]

    def p2_gradients(self, t, lam):
        """Gradients of the 6 P2 functions: (K, 6, 2)."""
        K = len(t)
        GL = np.zeros((K, 6, 3))
        GL[:, np.arange(3), np.arange(3)] = 1.0
        for k, (i, j) in enumerate(TRI_EDGES):
            GL[:, 3 + k, j] = lam[:, i]
            GL[:, 3 + k, i] = lam[:, j]
        return np.einsum("knc,kcd->knd", GL, self.sg[t])


# ---------------------------------------------------------------------------------------------
def _assemble2(mesh, k0s):
    """Second-order Lee-Sun-Cendes pencil on coordinates scaled by L (section 2)."""
    L = mesh.size
    A_, g = mesh.area / L**2, mesh.sg * L
    M = len(mesh.tris)
    Q, R, Mphi = ref(3)
    GG = np.einsum("mcd,mkd->mck", g, g).reshape(M, 9)
    T0 = (GG @ Q.reshape(64, 9).T).reshape(M, 8, 8) * A_[:, None, None]
    cz = _cross2(g[:, TRI_EDGES[:, 0]], g[:, TRI_EDGES[:, 1]])
    W = (cz[:, :, None] * cz[:, None, :]).reshape(M, 9)
    K0 = (W @ R.reshape(64, 9).T).reshape(M, 8, 8) * A_[:, None, None]
    Ml = Mphi[None] * A_[:, None, None]
    inv_mu, eps = 1 / mesh.mu_r, mesh.eps_r

    def asm(blocks, R_, nr):
        k = R_.shape[1]
        r = np.repeat(R_, k, axis=1).ravel()
        c = np.tile(R_, k).ravel()
        return sps.coo_matrix((blocks.ravel(), (r, c)), shape=(nr, nr)).tocsr()

    nd, nph = mesh.n_dofs, mesh.n_phi
    Att = asm(inv_mu[:, None, None] * K0 - k0s**2 * eps[:, None, None] * T0, mesh.tri_dofs, nd)
    Btt = asm(inv_mu[:, None, None] * T0, mesh.tri_dofs, nd)
    Meps = asm(eps[:, None, None] * Ml, mesh.tri_phi, nph)
    D = mesh.D
    Btz = (Btt @ D).tocsr()
    Bzz = (D.T @ Btt @ D - k0s**2 * Meps).tocsr()
    fe, fn = mesh.free_e, mesh.free_n
    Att, Btt, Btz, Bzz = Att[fe][:, fe], Btt[fe][:, fe], Btz[fe][:, fn], Bzz[fn][:, fn]
    Z = sps.csr_matrix((len(fn), len(fn)))
    A = sps.bmat([[Att, None], [None, Z]], format="csc")
    B = -sps.bmat([[Btt, -Btz], [-Btz.T, Bzz]], format="csc")
    return A, B


def solve_modes2(mesh, freq, n_modes=1, n_eff=None, beta2=None, vline=None):
    """Second-order port modes of a ``PortMesh2`` (arguments and results as
    ``portmodes.solve_modes``; returns ``PortMode2`` objects)."""
    k0 = 2 * np.pi * freq / C0
    L = mesh.size
    if beta2 is None:
        if n_eff is None:
            n_eff = 1.001 * np.sqrt(np.max((mesh.eps_r * mesh.mu_r).real))
        beta2 = (k0 * n_eff) ** 2
    sigma = beta2 * L**2
    A, B = _assemble2(mesh, k0 * L)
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
            beta = -beta
        e = np.zeros(mesh.n_dofs, complex)
        phi = np.zeros(mesh.n_phi, complex)
        e[mesh.free_e], phi[mesh.free_n] = vecs[:ne, i], vecs[ne:, i]
        m = PortMode2(mesh=mesh, freq=freq, beta=beta, e=e, phi=phi, vline=vline)
        m.normalize(vline)
        modes.append(m)
    return modes


class PortMode2(PortMode):
    """A second-order port mode: ``e`` (n_dofs) edge/face coefficients, ``phi`` (n_phi) P2
    coefficients of the potential, E_z = -j beta phi. Same interface as ``PortMode``."""

    @property
    def ez(self):
        raise AttributeError("order 2: phi is hierarchical P2; use E_z(t, lam)")

    def E_t(self, t, lam):
        return np.einsum("ka,kad->kd", self.e[self.mesh.tri_dofs[t]], self.mesh.basis2(t, lam))

    def phi_at(self, t, lam):
        return np.einsum("kn,kn->k", self.phi[self.mesh.tri_phi[t]], self.mesh.p2_values(lam))

    def E_z(self, t, lam):
        return -1j * self.beta * self.phi_at(t, lam)

    def grad_phi(self, t, lam):
        return np.einsum("kn,knd->kd", self.phi[self.mesh.tri_phi[t]], self.mesh.p2_gradients(t, lam))

    def H_t(self, t, lam):
        Wv = self.E_t(t, lam) - self.grad_phi(t, lam)
        f = self.beta / (self.omega * MU0 * self.mesh.mu_r[t])
        return f[:, None] * np.c_[-Wv[:, 1], Wv[:, 0]]

    def H_z(self, t, lam):
        c = np.einsum("ka,ka->k", self.e[self.mesh.tri_dofs[t]], self.mesh.curl2(t, lam))
        return 1j * c / (self.omega * MU0 * self.mesh.mu_r[t])

    def current_weighted(self, w):
        """As ``PortMode.current_weighted`` with a P1 nodal weight w (vertex values)."""
        t, lam, wq = self.mesh.quad_midpoints()
        ws = w[self.mesh.stris[t]]
        gw = np.einsum("kn,knd->kd", ws, self.mesh.sg[t])
        H = self.H_t(t, lam)
        wv = np.einsum("kn,kn->k", ws, lam)
        disp = 1j * self.omega * EPS0 * self.mesh.eps_r[t] * self.E_z(t, lam) * wv
        return np.sum(wq * (-(H[:, 0] * -gw[:, 1] + H[:, 1] * gw[:, 0]) - disp))

    def u_vector(self):
        """u_k = int (phi_k x h).z dA for every 2D DOF k (A): (n_dofs,)."""
        t, lam, w = self.mesh.quad_midpoints()
        Nk = self.mesh.basis2(t, lam)                         # (K, 8, 2)
        H = self.H_t(t, lam)
        val = w[:, None] * (Nk[..., 0] * H[:, None, 1] - Nk[..., 1] * H[:, None, 0])
        idx = self.mesh.tri_dofs[t].ravel()
        nd = self.mesh.n_dofs
        return np.bincount(idx, val.real.ravel(), nd) + 1j * np.bincount(idx, val.imag.ravel(), nd)
