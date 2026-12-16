r"""3D frequency-domain FEM with waveports (milestone M3): curl-curl for E, Nedelec elements, S-matrix.

Conventions: time dependence e^{+j w t} (a wave towards +z is exp(-j beta z)); SI units at every
public interface; constants from scipy.constants. Lossy media: eps_r = eps'(1 - j tan d), which
gives Im eps_r < 0. No reused code (the port modes come from ``sifem.portmodes``, M2; the element
matrices are the 3D analogue of the 2D Whitney matrices there, rederived below).

1. Strong form
--------------
Source-free Maxwell with e^{jwt}: curl E = -j w mu0 mu_r H, curl H = j w eps0 eps_r E. Eliminating H,

    curl( mu_r^{-1} curl E ) - k0^2 eps_r E = 0   in the volume Omega,   k0 = w / c,

with, on the boundary,
  * PEC walls (metal):           n x E = 0           (tangential E vanishes),
  * PMC faces (symmetry planes): n x H = 0           (tangential H vanishes),
  * impedance walls (imperfect metal, M5): n x E = Z_s H_t, the Leontovich condition (section 9),
  * waveports: on a port face, the tangential field is a superposition of the port's modes, an
    incident wave of known amplitude a plus an unknown reflected wave b (sections 3-4).
eps_r and mu_r are piecewise constant (one value per region, frequency dependence allowed), complex
when lossy.

2. Weak form
------------
Multiply by a test field F (no complex conjugate: we use the bilinear form, see section 6) and
integrate by parts with div(A x F) = F.curl A - A.curl F, A = mu_r^{-1} curl E = -j w mu0 H:

    int_Omega [ mu_r^{-1} curl E . curl F - k0^2 eps_r E . F ] dV  -  j w mu0 oint (n x H) . F dS = 0,

n the outward normal. On PEC walls we take E and F in the space of fields with zero tangential trace
(an essential condition: the term vanishes because the test function does). On PMC faces n x H = 0
(a natural condition: nothing to do, the unknowns there stay free). Only the ports contribute, and
the impedance walls of section 9 when there are any.

3. The port boundary term (derived in ``sifem.portmodes``, section 7)
--------------------------------------------------------------------
Each port has a local frame with z_hat pointing INTO the device; outward n = -z_hat. With one mode
(e_m, h_m) power-normalised to Re P = 1 W, the port field is E_t = (a + b) e_m, H_t = (a - b) h_m.
The modal amplitude of any tangential field is read with the unconjugated cross product, which makes
the modes orthogonal: c(E) = int (E_t x h_m).z dA / N_m, N_m = int (e_m x h_m).z dA (= 2 for a
lossless propagating 1 W mode). With E = sum_k x_k N_k (edge DOFs x) this is c = (u . x) / N_m,
u_k = int (N_k x h_m).z dA. Then b = c - a, H_t = (2a - c) h_m, and

    - j w mu0 oint (n x H).F dS = - j w mu0 (2a - c) (u . y)          (y = DOFs of F)

so the discrete system gets   + (j w mu0 / N_m) (u . x)(u . y)   on the left (a symmetric rank-one
block on the port edges) and   + 2 j w mu0 a (u . y)   on the right. Several ports (and modes) add
one such term each. The term is exact only if the field reaching the port face is a single mode:
evanescent higher modes created by a discontinuity must have decayed, so ports sit a distance from
discontinuities (TE20 in WR42 at 20 GHz decays by e^{-1} every 2.4 mm).

Implementation as a bordered system. Instead of adding the dense block (u u^T couples every pair of
port edges), we keep the amplitude c_m as an extra unknown with its own equation:

    [ A0               j w mu0 U       ] [x]   [ 2 j w mu0 U a ]
    [ j w mu0 U^T     -j w mu0 diag(N) ] [c] = [ 0             ]

(U = columns u_m, A0 = curl-curl minus mass). The second row says c = U^T x / N; substituting it
into the first gives back exactly the dense form. The bordered matrix is sparse except for one row
and column per port mode, is still complex symmetric, and hands back the amplitudes c directly.

4. S-parameters
---------------
Drive port mode q with a_q = 1 (all other a = 0), solve, read the amplitudes c_m; then

    S_mq = c_m - delta_mq .

One LU factorisation per frequency serves all ports: the excitations are the columns of a
multiple right-hand side. Because every mode carries 1 W (Re P = 1), these are power-wave
S-parameters referenced to each mode's own impedance (renormalise to 50 Ohm with
``sifem.sparams.renormalize`` if a line impedance is defined). The phase of S_mq depends on the
phase reference of each mode, which ``portmodes`` fixes by making the voltage on a user-given
integration line real positive; for two ports of the same guide with lines in the same global
direction, an empty guide of length L gives S21 = exp(-j beta L). Reference planes can be moved with
``sifem.sparams.deembed`` (factor exp(+j beta d) per port).

5. Discretisation: why lowest-order Nedelec (Whitney) elements
-------------------------------------------------------------
On a tetrahedron with barycentric coordinates lambda_0..3, the function of edge (i, j) is

    N_ij = lambda_i grad lambda_j - lambda_j grad lambda_i,     curl N_ij = 2 grad lambda_i x grad lambda_j.

Its tangential component is constant along edge (i, j), its line integral along that edge is 1 and
along the other five edges 0; so the DOF x_e = int_e E . dl (volts) and the field is
E = sum_e x_e N_e. Why these and not nodal (Lagrange) vectors:
  * only the tangential component is continuous between elements, exactly what Maxwell requires: at
    a dielectric interface the normal component of E jumps (eps1 E_n1 = eps2 E_n2), which nodal
    elements forbid;
  * PEC is imposed by deleting the DOFs of edges on the wall (n x E = 0 is a condition on the
    tangential trace only), and the trace on a face is the 2D Whitney field of the same edges, which
    is exactly the space of the port modes (portmodes.PortMesh), so the 3D field and the port modes
    match edge by edge;
  * the curl-curl operator has the huge null space of gradients (curl grad phi = 0). The Whitney
    space contains exactly the gradients of the P1 nodal space (the discrete de Rham sequence
    P1 -> Nedelec -> Raviart-Thomas -> P0 is exact, like grad -> curl -> div), so the discrete null
    space is the discrete gradients and nothing else. Nodal elements break this and produce spurious
    solutions polluting the spectrum. With k0 > 0, gradient fields only see the mass term -k0^2 eps
    and are not resonant; they do make the matrix ill-conditioned as k0 -> 0 (the low-frequency
    breakdown: A0 ~ K, singular on gradients; a direct solver copes down to a few % of the first
    cavity resonance in practice; see M5).

Orientation. Each tetrahedron's nodes are stored in increasing global order, so its local edge
(i, j), i < j, runs from the smaller to the larger global node, which is the global edge orientation
(``Mesh3D.edges``): no sign bookkeeping. The port mesh numbers its nodes in the same increasing
order, so its edge (lo, hi) is the same oriented edge: the 3D-to-port sign is always +1.

Element matrices (V = volume, g_i = grad lambda_i constant, int lambda_a lambda_b dV =
V (1 + delta_ab) / 20, exact):

    K_ef = V mu_r^{-1} curl N_e . curl N_f,
    T_ef = int N_e . N_f = V/20 [ (g_j.g_l)(1+d_ik) - (g_j.g_k)(1+d_il) - (g_i.g_l)(1+d_jk) + (g_i.g_k)(1+d_jl) ]

for e = (i, j), f = (k, l). Region by region we assemble K_r = sum int curl N_e . curl N_f and
T_r = sum int N_e . N_f once; at each frequency A0 = sum_r mu_r^{-1}(f) K_r - k0^2 sum_r eps_r(f) T_r
on the free (non-PEC) edges, so a sweep re-assembles nothing (frequency-dependent eps_r costs a
sparse sum).

6. Why the matrix is complex symmetric, and what follows
-------------------------------------------------------
We used the bilinear form (E, F) -> int E . F, not the Hermitian int E . F^*. Every block is then
symmetric: K_r and T_r are real symmetric; eps_r, mu_r multiply them as complex scalars (lossy media
give a complex matrix, still symmetric); the port block (j w mu0 / N) u u^T is symmetric. So
A^T = A but A^H != A (not Hermitian, not positive: the curl-curl minus k0^2 mass is indefinite above
the first cavity resonance). Hence a general sparse LU (SuperLU via scipy splu) rather than Cholesky.

Reciprocity S = S^T. With a_q = 1 the solution is x_q = A^{-1} (2 j w mu0 u_q), so
S_mq + delta_mq = c_m(x_q) = u_m^T A^{-1} u_q (2 j w mu0 / N_m). A^{-1} is symmetric when A is, so
S_mq = S_qm whenever N_m = N_q (= 2 for lossless propagating 1 W modes). This holds on every mesh,
to round-off, also for lossy dielectrics: it is the discrete Lorentz reciprocity theorem. (check 7)

Energy conservation for lossless structures. If eps_r, mu_r are real and the port modes are lossless
and propagating (u real, N = 2), take the discrete equation A x = r and multiply by x^H. The volume
part x^H A0 x is real; the port part gives j w mu0 sum_m |u_m . x|^2 / N_m = j w mu0 sum_m N_m |c_m|^2.
The right side gives 2 j w mu0 sum_m a_m N_m conj(c_m). Imaginary parts: sum |c|^2 = 2 Re sum a conj(c),
and with b = c - a this is exactly sum |b_m|^2 = sum |a_m|^2: the outgoing power equals the incoming
power, so S is unitary (S^H S = I), on every mesh, up to round-off. Checks of unitarity (check 7) are
therefore a test of the implementation (port term, symmetry, solver accuracy), not of accuracy;
accuracy is tested against exact answers (checks 6 and 8).

What unitarity and reciprocity cannot see: the time convention. Flipping the sign of the port term
(writing it for e^{-jwt}) gives exactly conj(S): still unitary, still symmetric, same |S|. Only the
PHASE of S distinguishes the two, so the tests of the e^{+jwt} convention are the complex comparisons
of check 6 (S21 against exp(-j beta L), error |S21 - exp(-j beta L)|) and check 8 (complex S11, S21
against the transmission-line formulas); conj(S) would fail them by O(1) (e.g. 1.88 instead of 8e-3
on a WR42 guide with an eps 2.5 section at 20 GHz, cross-checked against an independent 2D (x, z)
implementation of the same port term). Lossy ports: if a port's medium is lossy, N is complex and the
modes are not power-orthogonal, so S is a pseudo-wave S-matrix (Marks and Williams); reciprocity
still holds, but passivity/unitarity statements apply to lossless ports only.

7. Expected convergence
-----------------------
Whitney elements approximate E with O(h) error in the H(curl) norm. The quantity that matters for S
is the phase of a travelling wave: the discrete wavenumber has a dispersion error
beta_h = beta (1 + C (beta h)^2 + ...), so after a length L the phase error is beta L C (beta h)^2,
O(h^2) but growing with the electrical length ("pollution": a longer device needs a finer mesh for
the same S accuracy). The port modes have an O(h^2) error of their own (check 5), and the small
mismatch between the 2D port mode and the 3D discrete guide gives a spurious reflection, also
O(h^2). Expected: |S - S_exact| = O(h^2) on smooth problems (observed orders on unstructured meshes
scatter around 2).

8. Cost
-------
Unknowns: about one per edge, ~1.2 x (number of tets) ~ 7 x (number of nodes). Each row couples an
edge to the edges of the tets around it, ~15-25 nonzeros. The sparse LU of a 3D problem has fill
growing like n^{4/3} (nested dissection) and work like n^2; for a long thin guide (fixed cross-section
of s edges, increasing length) fill grows like n s instead. One complex LU entry is 16 bytes plus
indices; ``Solution.stats`` reports the measured fill (SuperLU storage of L + U), factorisation time
and a memory estimate. Port eigenproblems are 2D and cheap. Measured on the desktop (one core,
check 6, empty WR42 of 30 mm; one frequency, both excitations):

    edges     unknowns   LU entries   ~LU memory   factorisation   peak RSS
     9 983       6 782     1.1e6         22 MB         0.1 s        185 MB
    27 072      20 338     6.9e6        137 MB         1.1 s        346 MB
    68 970      56 112     3.8e7        749 MB        12 s          984 MB
   128 029     108 305     1.1e8        2.3 GB        62 s          3.2 GB

so fill ~ n^1.8 and time ~ n^2.3 for this elongated domain; a compact domain fills faster (37k
edges of a 9 mm WR42 section: 3.1e7 entries, 16 s). Under a 6 GB cap the practical limit is about
150k edges for a guide and fewer for a compact box (a 94k-edge compact box, 9.8e7 entries,
exceeded 6 GB in a first version that also copied the factors to count them).

9. Imperfect metal walls: the surface-impedance (Leontovich) condition (M5)
--------------------------------------------------------------------------
Why. A real metal wall (aluminium, copper) carries its current in a skin layer of thickness
delta = sqrt(2 / (w mu0 sigma)) (0.47 um for copper at 20 GHz). Meshing it is out of question; but
inside that layer the field is always the same 1D wave going straight into the metal, so it can be
solved once and replaced by a relation between tangential E and H on the surface.

The 1D wave in the metal (e^{+jwt}, sigma >> w eps). Ampere's law in the metal is
curl H = (sigma + j w eps) E ~ sigma E, so the wave number is k_m = sqrt(-j w mu0 sigma) =
(1 - j)/delta (the root that decays into the metal: exp(-j k_m d) = exp(-j d/delta) exp(-d/delta) at
depth d) and the wave impedance is

    eta_m = w mu0 / k_m = (1 + j) sqrt(w mu0 / (2 sigma)) = (1 + j) / (sigma delta) = (1 + j) R_s =: Z_s.

(With e^{-iwt} it would be (1 - i) R_s: the sign of Im Z_s is a convention test; Z_s here is
inductive, Im Z_s > 0, as a surface inductance j w L_s must be.) For aluminium at 20 GHz,
R_s = 0.046 Ohm; |Z_s| / eta0 ~ 2e-4, so the wall is almost a perfect conductor.

The boundary relation, with the normal convention of this module. Let n be the OUTWARD normal of
the air domain Omega, i.e. pointing INTO the metal, the direction in which the 1D wave travels. For
a plane wave travelling along n, H = (1/eta_m) n x E, so n x H = (1/Z_s) n x (n x E) = -E_t / Z_s,
equivalently

    n x E = Z_s H_t ,   or   n x E = -Z_s n x (n x H)       (n out of the air, into the metal).

With the normal n_m = -n pointing out of the metal into the air (the usual textbook statement),
the same relation reads E_t = Z_s n_m x H, i.e. n_m x E = Z_s n_m x (n_m x H): the sign flips with
the normal, nothing else. Read as E_t = Z_s J_s with J_s = n_m x H the surface current, it is an
Ohm's law for the wall, and the time-averaged power the wall absorbs per unit area is
(1/2) Re(E_t x H^*) . n = (1/2) R_s |H_t|^2 = (1/2) R_s |E_t|^2 / |Z_s|^2.

Weak form. The boundary term of section 2 is - j w mu0 oint (n x H) . F dS. On an impedance wall
substitute n x H = -E_t / Z_s:

    - j w mu0 oint (n x H) . F dS  =  + (j w mu0 / Z_s) oint_walls E_t . F_t dS
                                   =  + (j k0 eta0 / Z_s) oint_walls (n x E) . (n x F) dS ,

with j w mu0 = j k0 eta0 and (n x E) . (n x F) = E_t . F_t. The condition is natural (like PMC, it
enters through the boundary integral, not through the function space): the tangential DOFs on an
impedance face stay FREE. An edge shared with a PEC face (e.g. the edge where a lossy wall meets a
PEC symmetry plane) is PEC: n x E = 0 there is imposed exactly and wins.

Discretisation. On a boundary triangle, the tangential trace of the 3D Whitney function of one of
its three edges is the 2D Whitney function of that edge on the triangle (same formula with the
triangle's barycentric coordinates); the other edges of the owning tetrahedron have zero tangential
trace on the face. So the wall term is a 3 x 3 edge mass matrix per wall triangle (area A, in-plane
gradients g_i, int lambda_a lambda_b dA = A (1 + delta_ab) / 12):

    M_ef = A/12 [ (g_j.g_l)(1+d_ik) - (g_j.g_k)(1+d_il) - (g_i.g_l)(1+d_jk) + (g_i.g_k)(1+d_jl) ],

assembled once per wall into a real symmetric M_w; at each frequency A0 += (j w mu0 / Z_s(f)) M_w.
The matrix stays complex symmetric (A^T = A), so reciprocity S = S^T still holds on every mesh.
Size: (w mu0 / |Z_s|) h ~ 1e3 for h = 0.5 mm, i.e. the wall term dominates the curl-curl entries of
the wall edges: it acts as a penalty that keeps E_t small (E_t = Z_s H_t), and as Z_s -> 0 it
recovers PEC. A direct solver does not mind.

Energy balance (passivity). Repeat the computation of section 6 with the wall term: x^H M_w x is
real and >= 0, and Im(j w mu0 / Z_s) = w mu0 R_s / |Z_s|^2, so the imaginary part of x^H A x = x^H r
gives, for lossless dielectrics and lossless port modes,

    sum_m |a_m|^2 - sum_m |b_m|^2  =  (R_s / (2 |Z_s|^2)) x^H M_w x  =  (1/2) R_s oint |E_t / Z_s|^2 dS ,

the discrete form of "incident minus outgoing power = power absorbed by the walls" (a in sqrt(W)).
It holds to round-off on every mesh (``Solution.wall_loss`` evaluates the right side; check 16 tests
the identity), and it proves passivity, sigma_max(S) <= 1. S is no longer unitary.

Port modes on a lossy guide. A port whose rim touches an impedance wall keeps the PEC port mode (the
2D mode solve treats the rim edges as PEC; in 3D those rim edges are free). This is a first-order
approximation: the exact mode of the lossy guide has gamma = alpha_c + j (beta + alpha_c) (section
of check 16) and a field that differs from the PEC mode by O(|Z_s| / eta0) ~ 1e-4 near the walls.
Neglected effects: a spurious reflection |S11| = O(1e-4), power O(1e-8), against a wall loss of
order 1e-3 to 1e-2; the reference impedance of the power waves is that of the PEC mode. S then means
power waves on the PEC modes, the standard convention for metal waveguide ports.

Perturbation estimate (power-loss method). Without solving the lossy problem, the wall loss can be
estimated from a PEC solution: P_loss ~ (1/2) R_s oint_walls |n x H|^2 dS, with
H = j curl E / (w mu0 mu_r) constant in each tetrahedron (curl of a Whitney field is constant per
tet), evaluated in the tetrahedron that owns each wall triangle (``Solution.wall_loss_perturbation``).
It is first order in R_s (it ignores the change of the field caused by the loss, O(|Z_s|/eta0)) and
H is only O(h) accurate pointwise, so it agrees with the lossy solve to a few percent, not to
round-off; check 13 (combiner) uses it as its reference.

10. Second-order elements (option ``order=2``)
---------------------------------------------
``Problem(..., order=2)`` uses the Nedelec first-kind elements of degree 2 (20 DOFs per tetrahedron:
2 per edge, 2 per face; ``sifem.nedelec2``, derived there) and second-order port modes
(``sifem.portmodes2``). Everything above that does not depend on the element is unchanged: the weak
form, the port term and bordered system (u now has one entry per port trace DOF), the S extraction,
reciprocity and the energy identities. Expected S error O(h^4) instead of O(h^2) on smooth problems.
Solution.x then holds the ``Problem.dofs`` coefficients (n_dofs, not n_edges). ``order=1`` (default)
runs exactly the code of sections 1-9 (checked bit-identical, checks 05-08, 11-13, 16).
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.constants import c as C0, mu_0 as MU0

from sifem.mesh3d import TET_EDGES
from sifem.portmodes import PortMesh, solve_modes


# ---------------------------------------------------------------------------------------------
# element matrices and assembly
def element_matrices(mesh):
    """Per-tet curl-curl K (M, 6, 6), mass T (M, 6, 6) (without material factors), volumes (M,)."""
    P = mesh.nodes[mesh.tets]                               # (M, 4, 3)
    D = P[:, 1:] - P[:, :1]                                 # rows p_k - p_0
    det = np.linalg.det(D)
    vol = np.abs(det) / 6.0
    if np.any(vol <= 0):
        raise ValueError("degenerate tetrahedron")
    g = np.empty_like(P)
    g[:, 1:] = np.transpose(np.linalg.inv(D), (0, 2, 1))   # grad lambda_1..3 = columns of D^-1
    g[:, 0] = -g[:, 1:].sum(axis=1)
    i, j = TET_EDGES[:, 0], TET_EDGES[:, 1]
    curl = 2 * np.cross(g[:, i], g[:, j])                   # (M, 6, 3)
    K = vol[:, None, None] * np.einsum("mad,mbd->mab", curl, curl)
    GG = np.einsum("mad,mbd->mab", g, g)                    # (M, 4, 4)
    C = (np.ones((4, 4)) + np.eye(4)) / 20.0
    ie, je = i[:, None], j[:, None]
    kf, lf = i[None, :], j[None, :]
    T = (GG[:, je, lf] * C[ie, kf] - GG[:, je, kf] * C[ie, lf]
         - GG[:, ie, lf] * C[je, kf] + GG[:, ie, kf] * C[je, lf]) * vol[:, None, None]
    return K, T, vol


def assemble_regions(mesh):
    """Real symmetric K_r, T_r (CSR, all edges) for every region r of the mesh."""
    K, T, _ = element_matrices(mesh)
    ne = mesh.n_edges
    out = {}
    for r, name in enumerate(mesh.regions):
        sel = np.flatnonzero(mesh.tet_region == r)
        E = mesh.tet_edges[sel]
        rows = np.repeat(E, 6, axis=1).ravel()
        cols = np.tile(E, 6).ravel()
        Kr = sps.coo_matrix((K[sel].ravel(), (rows, cols)), shape=(ne, ne)).tocsr()
        Tr = sps.coo_matrix((T[sel].ravel(), (rows, cols)), shape=(ne, ne)).tocsr()
        out[name] = (Kr, Tr)
    return out


def face_mass_matrices(mesh, faces):
    """Whitney edge mass matrices of boundary triangles (section 9).

    faces : indices into ``mesh.bfaces``. Returns M (K, 3, 3) = int N_e . N_f dA over each triangle
    (tangential traces, local edges (0,1), (0,2), (1,2) of the sorted triangle), the global edge
    numbers (K, 3) and the areas (K,)."""
    F = mesh.bfaces[np.asarray(faces, np.int64)]            # sorted rows: local edge (i, j) = global
    P = mesh.nodes[F]                                       # (K, 3, 3)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    if np.any(area <= 0):
        raise ValueError("degenerate boundary triangle")
    nh = nrm / (2 * area)[:, None]
    g = np.empty_like(P)                                    # in-plane grad lambda_i
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        g[:, i] = np.cross(nh, P[:, k] - P[:, j]) / (2 * area)[:, None]
    loc = np.array([[0, 1], [0, 2], [1, 2]])
    GG = np.einsum("mad,mbd->mab", g, g)
    C = (np.ones((3, 3)) + np.eye(3)) / 12.0
    ie, je = loc[:, 0][:, None], loc[:, 1][:, None]
    kf, lf = loc[:, 0][None, :], loc[:, 1][None, :]
    M = (GG[:, je, lf] * C[ie, kf] - GG[:, je, kf] * C[ie, lf]
         - GG[:, ie, lf] * C[je, kf] + GG[:, ie, kf] * C[je, lf]) * area[:, None, None]
    edges = mesh.edge_index(F[:, loc].reshape(-1, 2)).reshape(-1, 3)
    if np.any(edges < 0):
        raise RuntimeError("boundary triangle edge not found in the mesh")
    return M, edges, area


def surface_impedance(freq, sigma, mu_r=1.0):
    """Z_s = (1 + j) sqrt(w mu0 mu_r / (2 sigma)) (Ohm), e^{+jwt}; R_s = Re Z_s (section 9)."""
    w = 2 * np.pi * np.asarray(freq, float)
    return (1 + 1j) * np.sqrt(w * MU0 * mu_r / (2 * sigma))


@dataclass
class ImpedanceWall:
    """Boundary faces with a surface-impedance (Leontovich) condition n x E = Z_s H_t (section 9).

    faces : indices into ``mesh.bfaces``. Give either ``sigma`` (S/m; Z_s from ``surface_impedance``,
    with ``mu_r`` of the metal) or ``Zs`` (Ohm: complex value or callable(freq)). label : for reports.
    """
    faces: np.ndarray
    sigma: float = None
    Zs: object = None
    mu_r: float = 1.0
    label: str = ""

    def impedance(self, freq):
        if (self.sigma is None) == (self.Zs is None):
            raise ValueError("ImpedanceWall: give exactly one of sigma and Zs")
        if self.sigma is not None:
            return complex(surface_impedance(freq, self.sigma, self.mu_r))
        return complex(self.Zs(freq) if callable(self.Zs) else self.Zs)


def wall_faces(mesh, *exclude):
    """Indices of all boundary faces of ``mesh`` except those in the index arrays ``exclude`` (ports,
    symmetry planes, ...): convenient for "every metal wall is lossy"."""
    keep = np.ones(len(mesh.bfaces), bool)
    for f in exclude:
        keep[np.asarray(f, np.int64)] = False
    return np.flatnonzero(keep)


def _material(spec, name, freq):
    v = spec.get(name, 1.0) if isinstance(spec, dict) else spec
    return complex(v(freq) if callable(v) else v)


# ---------------------------------------------------------------------------------------------
# ports
@dataclass
class Port:
    """A waveport on a planar boundary face.

    faces : indices into ``mesh.bfaces`` (e.g. from ``Mesh3D.select_plane``).
    vline : integration line ((x0, y0, z0), (x1, y1, z1)) in global coordinates (m), in the port
        plane; fixes the phase of the mode (voltage real positive) and its sign. Give lines in a
        consistent global direction at all ports of a guide.
    n_modes : modes kept at this port (1 = fundamental). label : name for reports.
    multiplier : impedance multiplier for half models (2 for a PEC cut of TE10, see portmodes).
    """
    faces: np.ndarray
    vline: tuple = None
    n_modes: int = 1
    label: str = ""
    multiplier: float = 1.0


class _PortGeometry:
    """Local 2D frame and port mesh data of one Port (built once)."""

    def __init__(self, mesh, port, pec_edge):
        F = mesh.bfaces[port.faces]
        if len(F) == 0:
            raise ValueError(f"port {port.label!r} has no faces")
        X = mesh.nodes
        n = np.cross(X[F[0, 1]] - X[F[0, 0]], X[F[0, 2]] - X[F[0, 0]])
        n /= np.linalg.norm(n)
        # inward: towards the node of the owning tet that is not on the face
        if (X[mesh.bface_opp[port.faces[0]]] - X[F[0, 0]]) @ n < 0:
            n = -n
        size = np.ptp(X[F].reshape(-1, 3), axis=0).max()
        if np.abs((X[F].reshape(-1, 3) - X[F[0, 0]]) @ n).max() > 1e-6 * size:
            raise ValueError(f"port {port.label!r} is not planar")
        if port.vline is not None:
            p0, p1 = (np.asarray(p, float) for p in port.vline)
            d = (p1 - p0) - ((p1 - p0) @ n) * n
            ey = d / np.linalg.norm(d)
            origin = p0
        else:
            t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
            ey = t - (t @ n) * n
            ey /= np.linalg.norm(ey)
            origin = X[F[0, 0]]
        ex = np.cross(ey, n)                                # ex x ey = n (into the device)
        self.n, self.ex, self.ey, self.origin = n, ex, ey, origin
        self.gnodes = np.unique(F)                          # port node i = global node gnodes[i]
        loc = np.full(len(X), -1)
        loc[self.gnodes] = np.arange(len(self.gnodes))
        self.tris = loc[F]
        rel = X[self.gnodes] - origin
        self.xy = np.c_[rel @ ex, rel @ ey]
        self.vline_local = None
        if port.vline is not None:
            self.vline_local = tuple(tuple(((np.asarray(p, float) - origin) @ ex,
                                            (np.asarray(p, float) - origin) @ ey))
                                     for p in port.vline)
        self.tet = mesh.bface_tet[port.faces]               # owning tet of each port triangle
        # port edges in PortMesh order (np.unique of sorted local pairs) and their global numbers
        loc_pairs = np.sort(self.tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        self.pedges = np.unique(loc_pairs, axis=0)
        self.gedges = mesh.edge_index(self.gnodes[self.pedges])
        if np.any(self.gedges < 0):
            raise RuntimeError("port edge not found in the 3D mesh")
        self.is_pec = pec_edge[self.gedges]
        mid = self.xy[self.pedges].mean(axis=1)
        from scipy.spatial import cKDTree
        tree, tol = cKDTree(mid), 1e-9 * size

        def lookup(p):
            d, k = tree.query(p)
            if np.any(d > tol):
                raise RuntimeError("port edge midpoint lookup failed")
            return k
        self.pec_pred = lambda p: self.is_pec[lookup(p)]
        self.pmc_pred = lambda p: ~self.is_pec[lookup(p)]
        self.port = port

    def port_mesh(self, mesh, eps_spec, mu_spec, freq):
        reg = mesh.tet_region[self.tet]
        eps = np.array([_material(eps_spec, mesh.regions[r], freq) for r in reg])
        mu = np.array([_material(mu_spec, mesh.regions[r], freq) for r in reg])
        pm = PortMesh(self.xy, self.tris, eps_r=eps, mu_r=mu, pmc=self.pmc_pred, pec=self.pec_pred)
        if not np.array_equal(pm.edges, self.pedges):
            raise RuntimeError("port mesh edge numbering differs from the 3D mapping")
        return pm


# ---------------------------------------------------------------------------------------------
@dataclass
class Solution:
    """Result of one frequency: S (P x P over all port modes), modes (list per port), full edge
    DOFs x (n_edges, P) for each excitation (a_q = 1 W incident), and solver statistics."""
    freq: float
    S: np.ndarray
    modes: list
    x: np.ndarray
    stats: dict
    problem: object = field(repr=False, default=None)

    @property
    def beta(self):
        """beta of each port mode (1/m), in S order."""
        return np.array([m.beta for ms in self.modes for m in ms])

    def impedance(self, kind="Z_pv"):
        """Modal impedance of each port mode from its integration line (times the multiplier)."""
        out = []
        for port, ms in zip(self.problem.ports, self.modes):
            for m in ms:
                out.append(m.impedances(multiplier=port.multiplier)[kind])
        return np.array(out)

    def _x(self, weights):
        """Edge DOFs (n_edges, K): all excitations (weights None) or one mix (n_edges, 1)."""
        if self.x is None:
            raise ValueError("solve with keep_fields=True")
        if weights is None:
            return self.x
        return (self.x @ np.asarray(weights, complex))[:, None]

    def wall_loss(self, weights=None):
        """Power (W) absorbed by the impedance walls, (1/2) R_s oint |E_t / Z_s|^2 dS, for each
        excitation (1 W incident at one port mode; array (P,)) or for the mix of incident amplitudes
        ``weights`` (scalar). Equals 1 - sum_m |S_mq|^2 to round-off (section 9)."""
        X = self._x(weights)
        P = np.zeros(X.shape[1])
        for wall, M in zip(self.problem.walls, self.problem.M_walls):
            Zs = wall.impedance(self.freq)
            q = np.einsum("ek,ek->k", X.conj(), M @ X).real
            P += 0.5 * Zs.real / abs(Zs) ** 2 * q
        return P if weights is None else float(P[0])

    def tangential_H(self, faces, weights=None):
        """H_t (K, 3, n_exc) on boundary faces, H = j curl E / (w mu0 mu_r) in the owning tet."""
        return self.problem.tangential_H(self._x(weights), faces, self.freq)

    def wall_loss_perturbation(self, faces, Rs, weights=None):
        """Power-loss estimate (1/2) R_s sum_faces |H_t|^2 A (W) from this solution's field (meant
        for a PEC solution: first-order perturbation, section 9). Rs: Ohm, scalar or callable(freq).
        Per excitation (array (P,)) or for the mix ``weights`` (scalar)."""
        faces = np.asarray(faces, np.int64)
        Rs = float(Rs(self.freq) if callable(Rs) else Rs)
        Ht = self.tangential_H(faces, weights)
        X = self.problem.mesh.nodes[self.problem.mesh.bfaces[faces]]
        area = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
        P = 0.5 * Rs * np.einsum("f,fdk->k", area, np.abs(Ht) ** 2)
        return P if weights is None else float(P[0])

    def E_at(self, points, weights=None):
        """E (K, 3) complex at points (K, 3), for the excitation mix ``weights`` (P,) of incident
        amplitudes (default: port mode 0 alone). NaN outside the mesh."""
        if weights is None:
            weights = np.eye(self.x.shape[1])[0]
        return self.problem.field_at(self.x @ np.asarray(weights), points)


class Problem:
    """3D waveport problem: mesh, materials, boundary conditions, ports.

    eps_r, mu_r : dict region name -> value or callable(freq) -> value (default 1); complex allowed.
    ports : list of Port.
    pmc : list of face-index arrays (into ``mesh.bfaces``) that are PMC (natural condition).
    pec_surfaces : names of physical surfaces (``mesh.surfaces``) whose edges are PEC, e.g. a
        zero-thickness strip conductor embedded in the volume.
    impedance : list of ImpedanceWall (surface-impedance faces, section 9; default none). Their
        edges stay free unless they also belong to a PEC face; ports bordering them keep the PEC
        port mode (rim edges PEC in the 2D mode solve).
    Every boundary face that is neither port, PMC nor impedance wall is PEC.
    order : 1 (Whitney, default) or 2 (second-order elements, section 10).
    permc_spec : SuperLU column ordering. Default "MMD_AT_PLUS_A" with SymmetricMode and a diagonal
        pivot threshold 0.1: on a WR42 guide of 69k edges this gives half the fill of COLAMD and a
        3x faster factorisation (without SymmetricMode the same ordering is 40x slower).
    """

    def __init__(self, mesh, ports, eps_r=None, mu_r=None, pmc=(), pec_surfaces=(),
                 permc_spec="MMD_AT_PLUS_A", impedance=(), order=1):
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        self.order = order
        self.mesh, self.ports = mesh, list(ports)
        self.eps_r, self.mu_r = eps_r or {}, mu_r or {}
        self.permc_spec = permc_spec
        nb = len(mesh.bfaces)
        kind = np.zeros(nb, int)                            # 0 PEC, 1 port, 2 PMC
        for p in self.ports:
            if np.any(kind[p.faces] != 0):
                raise ValueError("a face is in two ports")
            kind[p.faces] = 1
        for f in pmc:
            if np.any(kind[np.asarray(f)] == 1):
                raise ValueError("a face is both port and PMC")
            kind[np.asarray(f)] = 2
        self.walls = list(impedance)
        for wall in self.walls:
            f = np.asarray(wall.faces, np.int64)
            if len(f) == 0:
                raise ValueError(f"impedance wall {wall.label!r} has no faces")
            if np.any(kind[f] != 0):
                raise ValueError(f"impedance wall {wall.label!r}: a face is also port, PMC or "
                                 "another impedance wall")
            kind[f] = 3
        if order == 2:
            from sifem.nedelec2 import setup_order2
            setup_order2(self, kind, pec_surfaces)
            return
        pec_edge = np.zeros(mesh.n_edges, bool)
        F = mesh.bfaces[kind == 0]
        pec_edge[mesh.edge_index(F[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2))] = True
        for name in pec_surfaces:
            S = mesh.surface(name)
            pec_edge[mesh.edge_index(S[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2))] = True
        self.pec_edge = pec_edge
        self.free = np.flatnonzero(~pec_edge)
        self.free_index = np.full(mesh.n_edges, -1)
        self.free_index[self.free] = np.arange(len(self.free))
        # port mode solve: metal rim = PEC or impedance-wall edges (PEC mode kept on lossy walls)
        rim_edge = pec_edge
        self.M_walls = []
        if self.walls:
            rim_edge = pec_edge.copy()
            for wall in self.walls:
                M, E, _ = face_mass_matrices(mesh, wall.faces)
                rim_edge[E.ravel()] = True
                rows = np.repeat(E, 3, axis=1).ravel()
                cols = np.tile(E, 3).ravel()
                self.M_walls.append(sps.coo_matrix((M.ravel(), (rows, cols)),
                                                   shape=(mesh.n_edges, mesh.n_edges)).tocsr())
        self.geo = [_PortGeometry(mesh, p, rim_edge) for p in self.ports]
        t = time.perf_counter()
        self.KT = assemble_regions(mesh)
        self.t_assemble = time.perf_counter() - t
        self._locator = None

    @property
    def n_dofs(self):
        """Number of global DOFs (edges for order 1)."""
        return self.mesh.n_edges if self.order == 1 else self.dofs.n_dofs

    # -- one frequency --------------------------------------------------------------------
    def port_modes(self, freq):
        out = []
        for g in self.geo:
            pm = g.port_mesh(self.mesh, self.eps_r, self.mu_r, freq)
            ms = solve_modes(pm, freq, n_modes=g.port.n_modes, vline=g.vline_local)
            if len(ms) < g.port.n_modes:
                raise RuntimeError(f"port {g.port.label!r}: found {len(ms)} modes")
            for m in ms:
                if m.normalisation != "power":
                    warnings.warn(f"port {g.port.label!r} at {freq:g} Hz: mode not propagating; "
                                  "its S entries are not power waves")
            out.append(ms)
        return out

    def system(self, freq, modes):
        """Bordered matrix (CSC) and right-hand sides (one column per port mode)."""
        w = 2 * np.pi * freq
        k0 = w / C0
        A0 = None
        for name, (Kr, Tr) in self.KT.items():
            blk = Kr / _material(self.mu_r, name, freq) - k0**2 * _material(self.eps_r, name, freq) * Tr
            A0 = blk if A0 is None else A0 + blk
        for wall, M in zip(self.walls, self.M_walls):      # surface impedance (section 9)
            A0 = A0 + (1j * w * MU0 / wall.impedance(freq)) * M
        A0 = A0[self.free][:, self.free]
        nf = len(self.free)
        cols, Ns = [], []
        for g, ms in zip(self.geo, modes):
            fi = self.free_index[g.gedges]
            keep = fi >= 0
            for m in ms:
                u = np.zeros(nf, complex)
                u[fi[keep]] = m.u_vector()[keep]
                cols.append(u)
                Ns.append(m.cross_norm())
        U = np.array(cols).T                                # (nf, P)
        jwm = 1j * w * MU0
        Us = sps.csc_matrix(U)
        A = sps.bmat([[A0, jwm * Us], [jwm * Us.T, sps.diags(-jwm * np.array(Ns))]], format="csc")
        rhs = np.vstack([2 * jwm * U, np.zeros((len(Ns), len(Ns)))])
        return A, rhs

    def solve(self, freq, keep_fields=True):
        t0 = time.perf_counter()
        modes = self.port_modes(freq)
        t1 = time.perf_counter()
        A, rhs = self.system(freq, modes)
        t2 = time.perf_counter()
        # symmetric pattern: minimum degree on A^T + A, prefer diagonal pivots (keeps the ordering)
        lu = spla.splu(A, permc_spec=self.permc_spec, diag_pivot_thresh=0.1,
                       options=dict(SymmetricMode=True))
        t3 = time.perf_counter()
        sol = lu.solve(rhs)
        t4 = time.perf_counter()
        nf, P = len(self.free), rhs.shape[1]
        c = sol[nf:, :]
        S = c - np.eye(P)
        x = None
        if keep_fields:
            x = np.zeros((self.n_dofs, P), complex)
            x[self.free] = sol[:nf]
        fill = lu.nnz                                       # L + U nonzeros (no copy of the factors)
        stats = dict(n_edges=self.mesh.n_edges, n_dofs=self.n_dofs, n_unknowns=A.shape[0], nnz_A=A.nnz, nnz_LU=fill,
                     lu_MB=fill * 20 / 1e6, t_modes=t1 - t0, t_system=t2 - t1, t_factor=t3 - t2,
                     t_solve=t4 - t3, t_assemble=self.t_assemble,
                     residual=float(np.abs(A @ sol - rhs).max() / np.abs(rhs).max()))
        return Solution(freq, S, modes, x, stats, problem=self)

    def sweep(self, freqs, keep_fields=False, verbose=False):
        """S (F, P, P), beta (F, P), and the last Solution, for a list of frequencies."""
        S, B, last = [], [], None
        for f in freqs:
            last = self.solve(f, keep_fields=keep_fields)
            S.append(last.S)
            B.append(last.beta)
            if verbose:
                print(f"  f = {f/1e9:.3f} GHz  factor {last.stats['t_factor']:.2f} s", flush=True)
        return np.array(S), np.array(B), last

    # -- fields -----------------------------------------------------------------------------
    def tangential_H(self, x, faces, freq):
        """H_t (K, 3, n) on boundary faces from full edge DOFs x (n_edges,) or (n_edges, n):
        H = j curl E / (w mu0 mu_r), constant in the tetrahedron owning each face (section 9)."""
        if self.order != 1:
            raise NotImplementedError("tangential_H: order 1 only (H varies inside a tet at order 2)")
        mesh = self.mesh
        faces = np.asarray(faces, np.int64)
        x = np.asarray(x)
        X = x[:, None] if x.ndim == 1 else x
        tet = mesh.bface_tet[faces]
        P = mesh.nodes[mesh.tets[tet]]
        D = P[:, 1:] - P[:, :1]
        g = np.empty_like(P)
        g[:, 1:] = np.transpose(np.linalg.inv(D), (0, 2, 1))
        g[:, 0] = -g[:, 1:].sum(axis=1)
        i, j = TET_EDGES[:, 0], TET_EDGES[:, 1]
        curlN = 2 * np.cross(g[:, i], g[:, j])              # (K, 6, 3)
        curlE = np.einsum("kad,kan->kdn", curlN, X[mesh.tet_edges[tet]])
        w = 2 * np.pi * freq
        mu = np.array([_material(self.mu_r, mesh.regions[r], freq) for r in mesh.tet_region[tet]])
        H = 1j * curlE / (w * MU0 * mu[:, None, None])
        F = mesh.nodes[mesh.bfaces[faces]]
        n = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        return H - n[:, :, None] * np.einsum("kd,kdn->kn", n, H)[:, None, :]

    def field_at(self, x, points):
        """E (K, 3) at points from full edge DOFs x (n_edges,) (or the n_dofs of order 2)."""
        if self.order == 2:
            from sifem.nedelec2 import field_at2
            return field_at2(self, x, points)
        from scipy.spatial import cKDTree
        mesh = self.mesh
        points = np.atleast_2d(np.asarray(points, float))
        if self._locator is None:
            P = mesh.nodes[mesh.tets]
            D = P[:, 1:] - P[:, :1]
            Dinv = np.linalg.inv(D)
            self._locator = (cKDTree(P.mean(axis=1)), P[:, 0], Dinv)
        tree, p0, Dinv = self._locator
        k = min(32, len(mesh.tets))
        _, cand = tree.query(points, k=k)
        out = np.full((len(points), 3), np.nan, complex)
        i, j = TET_EDGES[:, 0], TET_EDGES[:, 1]
        for q in range(len(points)):
            for t in cand[q]:
                xi = (points[q] - p0[t]) @ Dinv[t]          # lambda_1..3
                lam = np.r_[1 - xi.sum(), xi]
                if lam.min() > -1e-9:
                    g = np.empty((4, 3))
                    g[1:] = Dinv[t].T
                    g[0] = -g[1:].sum(axis=0)
                    N = lam[i, None] * g[j] - lam[j, None] * g[i]
                    out[q] = x[mesh.tet_edges[t]] @ N
                    break
        return out
