r"""Frequency-dependent series impedance Z(f) = R(f) + j omega L(f) of a 2D cross-section: eddy-current FEM.

Conventions: SI units, time dependence e^{+j omega t}, Z = R + j omega L per unit length, non-magnetic conductors
and dielectrics (mu = mu0 everywhere; the code accepts a relative permeability per region but checks only use 1).

1. Model: magneto-quasi-statics in a cross-section
--------------------------------------------------
A transmission line is long and uniform along z. At the frequencies of interest the cross-section is small compared
with the wavelength, and inside a metal the conduction current sigma E dwarfs the displacement current
j omega eps E (ratio sigma / (omega eps0) ~ 1e8 at 10 GHz for copper). So we drop displacement current
(magneto-quasi-static, MQS): curl H = J, div B = 0, curl E = -j omega B. The current flows along z only,
J = J_z(x, y) z, so a vector potential with only a z-component suffices: B = curl(A z) = (dA/dy, -dA/dx), and
div(A z) = dA/dz = 0 (the Coulomb gauge holds automatically). Ampere's law curl(mu^-1 curl A) = J becomes

    -div( nu grad A ) = J_z         in the whole cross-section,     nu = 1/mu.

Faraday's law gives E = -j omega A z - grad phi, and Ohm's law in conductor k (conductivity sigma_k) gives

    J_z = sigma_k ( -j omega A + u_k ),    u_k = -d phi / dz.

Why u_k is one number per conductor. In a z-invariant problem the current inside a conductor is purely axial, so
the transverse field E_t = -grad_t phi must vanish inside it (any transverse field would drive a transverse current;
the surface charges arrange exactly that). Then phi is constant over each cross-section of conductor k:
phi = phi_k(z), and u_k = -d phi_k / dz is uniform over the conductor's cross-section. It is the voltage drop per
unit length along conductor k: the "impressed field" that a generator at the line end applies. The total axial
field E_z = J_z / sigma is *not* uniform: its part -j omega A varies across the conductor, and that is the skin
effect (the induced field opposes the current in the middle of the conductor and pushes it to the surface). Each
conductor is a separate body, so the u_k of different conductors are independent unknowns.

Sources and constraints. We impose the net current of each conductor (a current-driven problem):

    integral_{Omega_k} sigma_k ( -j omega A + u_k ) dA = I_k,       k = 1..N_c.

Outside the conductors (air, dielectric) sigma = 0 and A is harmonic. Boundary: A = 0 on the outer boundary of the
mesh. Two settings are used:
- a return conductor in the model (the ground plane of a microstrip, with I_ground = -I_strip): the net current is
  zero, the field of the line decays like a 2D dipole (|B| ~ 1/r^2) and the truncation error of a far boundary is
  small (energy outside radius R ~ 1/R^2);
- a single wire with A = 0 on a circle r = b: this is exactly a return current -I spread uniformly on r = b (an
  ideal, lossless coax shield). The field between a and b is mu I/(2 pi r) at every frequency (by symmetry), so the
  external inductance mu/(2 pi) ln(b/a) is known in closed form and does not depend on the wire's skin effect.

2. Weak form and discrete (bordered) system
-------------------------------------------
Multiply by a test function v vanishing on the outer boundary, integrate by parts, use P1 triangles (`fem2d`):

    integral nu grad A . grad v + j omega integral sigma A v - sum_k u_k integral_{Omega_k} sigma_k v = 0.

With K the stiffness matrix (coefficient nu), M the mass matrix (coefficient sigma, non-zero in conductors only),
b_k the vector of integral_{Omega_k} sigma_k lambda_i (a load vector), G_k = sigma_k |Omega_k| (the DC conductance
per unit length, = sum of b_k), the unknowns are the nodal values of A and the N_c numbers u_k (a "bordered"
system: a sparse block with N_c extra rows and columns):

    [ K + j omega M      -B   ] [ A ]   [ 0 ]
    [ -j omega B^T     diag G ] [ u ] = [ I ],          B = [b_1 ... b_Nc].

The first block row is Ampere's law with the current written through Ohm's law; the second row is the net-current
constraint. The u_k act like Lagrange multipliers of the constraints (they are the "price", in volts per metre, of
forcing the current I_k). The border columns b_k are dense over the conductor's nodes, so factorising the whole
matrix creates much fill-in. Instead we eliminate A (block Gaussian elimination, a Schur complement): with
S = K + j omega M (sparse, complex symmetric, invertible because A = 0 on the boundary) and X = S^{-1} B (N_c
sparse solves with one LU factorisation),

    A = X u,      (diag G - j omega B^T X) u = I.

The small N_c x N_c matrix Y = diag G - j omega B^T S^{-1} B maps the voltage drops to the currents: it is the
admittance matrix of the conductors (per unit length, return at the outer boundary) and its inverse is the
impedance matrix. At omega = 0, Y = diag G: u_k = I_k / G_k and the current density is uniform, as it must be at
DC. S is scaled by mu0 (entries O(1)) before factorisation; the residuals of both block rows are reported.

3. Impedance from the solution, and the power identity
------------------------------------------------------
(a) From the voltage drops. For N signal conductors with a reference conductor g (the ground) that carries the
return current, excitation l is I = e_l - e_g (1 A on conductor l, back through g). The line voltage is
V_k = phi_k - phi_g, and the telegrapher equation -dV/dz = Z I gives

    Z_kl = u_k^{(l)} - u_g^{(l)}       (without a reference conductor: Z_kl = u_k^{(l)}, return at the boundary).

(b) From power and energy. Take the solution with current I (one excitation; conjugate v = A^*):
A^H (K + j omega M) A = A^H B u, and the constraint gives I^H u. Writing J = sigma (u_k - j omega A) in each
conductor and expanding integral |J|^2 / sigma, a few lines of algebra (all exact for the discrete system, because
the same B, G, M appear in both block rows) give

    sum_k u_k I_k^*  =  integral_cond |J|^2 / sigma   +   j omega  A^H K A
                     =  2 P_loss  +  4 j omega W_m,

with P_loss the time-averaged Joule loss and W_m the time-averaged magnetic energy per unit length (peak phasors:
P_loss = (1/2) integral |J|^2/sigma, W_m = (1/4) integral nu |B|^2, and A^H K A = integral nu |grad A|^2
= integral nu |B|^2). The steps: conjugate the constraint, sum_k u_k I_k^* = sum_k G_k |u_k|^2
+ j omega u^T B^T A^*; substitute B u from the first block row; expand integral sigma |u_k - j omega A|^2 with the
mass and load matrices; the cross terms cancel.

For a single line (I = 1 A on the signal, -1 A on the return) the left side is Z, so

    R = integral |J|^2 / sigma,     L = integral nu |grad A|^2 = integral |B|^2 / mu         (per A^2),

the continuous Poynting theorem: R is the Joule loss and L the magnetic energy (x 2). Both forms hold to round-off
for the discrete solution (check 3 prints the difference). For a matrix, the bilinear (unconjugated) version holds
entry by entry: Z_kl = integral J^{(k)} J^{(l)} / sigma + j omega (A^{(k)})^T K A^{(l)}; at omega = 0 we take
L_kl = (A^{(k)})^T K A^{(l)}, the magnetostatic energy matrix.

4. Internal and external inductance
-----------------------------------
The energy integral splits by region: L = L_int + L_ext with L_int = (1/|I|^2) integral_{conductor} nu |grad A|^2
(field inside the metal; it shrinks like delta as the current goes to the surface) and L_ext the energy in the air
and dielectric (frequency independent once delta << the conductor size; it then equals the perfect-conductor
inductance mu0 eps0 C0^{-1} of `rlgc_static`). For a round wire, Poynting's theorem through the surface r = a
(where E_z is uniform and H_phi = I/(2 pi a)) shows that "loss + j omega x energy inside the wire" is exactly the
classical internal impedance E_z(a)/I. So we get Z_int of an isolated wire without the log-divergent external
inductance: from the field inside the wire only. The alternative (total Z = u/I minus j omega mu/(2 pi) ln(b/a))
is also computed; it is less accurate because the subtracted external term is much larger than L_int at high
frequency, so its O(h^2) error is amplified.

5. Exact reference: round wire (Bessel)
---------------------------------------
Inside the wire, curl curl E = -j omega mu sigma E gives Laplace(E_z) + k^2 E_z = 0 with k^2 = -j omega mu sigma,
so E_z = C J0(k r). With delta = sqrt(2/(omega mu sigma)) (skin depth), k = (1 - j)/delta (any root works: J0 is
even and k / J1(k a) is even in k, so Z does not depend on the branch). Faraday, curl E = -j omega mu H, with
(curl(E_z z))_phi = -dE_z/dr and J0' = -J1, gives H_phi = (1/(j omega mu)) dE_z/dr = -C k J1(k r) / (j omega mu)
= sigma C J1(k r) / k (using j omega mu = -k^2 / sigma). DC check: J1(x) ~ x/2 gives H_phi = sigma C r / 2, which is
Ampere's law for the uniform current density sigma C. Ampere at r = a: I = 2 pi a H_phi(a); dividing,

    Z_int = E_z(a) / I = k J0(k a) / (2 pi a sigma J1(k a)).

Limits: J0(x)/J1(x) ~ 2/x as x -> 0 gives R0 = 1/(sigma pi a^2) and L_int(0) = mu/(8 pi) (next term of the series);
for |k a| -> infinity with Im(k a) < 0, J0/J1 -> j, so Z_int -> (1 + j)/(2 pi a sigma delta): R = omega L_int =
the DC resistance of a tube of thickness delta (hence R ~ sqrt(f)).

6. Mesh size versus skin depth, accuracy
----------------------------------------
Near the surface the current decays like exp(-(1 + j) d/delta) with depth d. P1 elements interpolate this with a
relative error ~ (h/delta)^2 in energy-type quantities (R and L are both energies, so their error is the square of
the O(h/delta) error of the field gradient): elements of a fraction of delta across the layer are needed, h ~ delta/4
for about 1e-2 and delta/10 for about 1e-3 (check 3 measures the constant), but only *across* the layer: along the
surface the field varies on the scale of the conductor. Hence the boundary-layer-graded round-wire mesh and the
anisotropic tensor grid for rectangles in `mesh2d`. Expected order: 2 in h (energy functionals), with the O(h^2)
polygonal approximation of curved boundaries adding a second O(h^2) term.

7. Floating point: a cancellation in the current constraint
-------------------------------------------------------------
At high frequency the current constraint I_k = G_k u_k - j omega b_k^T A is a small difference of large terms:
for the 35 um microstrip at 20 GHz, |G u| = |j omega B^T A| = 7.1e4 A on the strip (5.0e4 A on the ground) while
I = 1 A, so about five digits cancel (deep in the metal J = sigma (u - j omega A) is almost zero). Hand estimate:
G = sigma w t ~ 2 S m and u ~ omega L I ~ omega A ~ 3.5e4 V/m (the voltage drop is almost all inductive), so
G u ~ 7e4 A; on the strip the cancellation factor is about |Z| / R_dc and grows like omega. The float64 rounding
of the assembled B, K, M (relative 1e-16 per entry) is amplified by it, and refining the solve against those same
rounded matrices cannot remove it: check 4 measures about 1e-9 relative in Z. A second reason makes R look worse:
R is only about 1e-3 of |Z| at 20 GHz (R = 40 Ohm/m against omega L = 3.6e4 Ohm/m), so an error of 1e-9 |Z| is
about 1e-6 of R. Remedy (``solve(..., refine=n)``): mixed-precision iterative refinement, with residuals computed
in long double from the element matrices (never from the assembled float64 matrices), corrections from the
float64 LU. Two steps bring the power identity of section 3 from 1.2e-9 to the 1e-12 level (check 4). The
change in R is about 1e-6 relative, far below the discretisation error, so sweeps do not need it; it matters only
for verifying the identity to round-off.

Assumptions: MQS (no displacement current, no radiation), straight z-invariant conductors, linear isotropic
materials, current along z only. Written fresh for this project; no code reused.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla
from scipy.constants import mu_0
from scipy.special import jve

from . import fem2d


# ---------------------------------------------------------------------------------------------------------------------
# Exact reference: round wire
# ---------------------------------------------------------------------------------------------------------------------
def skin_depth(freq, sigma, mu=mu_0):
    """delta = sqrt(2 / (omega mu sigma)) in metres."""
    return np.sqrt(1.0 / (np.pi * np.asarray(freq, float) * mu * sigma))


def wire_internal_impedance(freq, a, sigma, mu=mu_0):
    """Exact internal impedance per unit length (Ohm/m) of a round wire: k J0(ka) / (2 pi a sigma J1(ka)),
    k = (1 - j)/delta; the DC value 1/(sigma pi a^2) + j*0 at freq = 0. Exponentially scaled Bessel functions
    (scipy jve) keep the ratio finite for large a/delta."""
    f = np.atleast_1d(np.asarray(freq, float))
    z = np.full(f.shape, 1.0 / (sigma * np.pi * a * a), complex)
    pos = f > 0
    k = (1 - 1j) / skin_depth(f[pos], sigma, mu)
    z[pos] = k * jve(0, k * a) / (2 * np.pi * a * sigma * jve(1, k * a))
    return z if np.ndim(freq) else z[0]


# ---------------------------------------------------------------------------------------------------------------------
# FEM
# ---------------------------------------------------------------------------------------------------------------------
def outer_boundary_nodes(mesh):
    """Nodes on the outer boundary of the triangulation (edges that belong to exactly one triangle)."""
    e = np.sort(mesh.tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, inv, cnt = np.unique(e[:, 0] * mesh.n_nodes + e[:, 1], return_inverse=True, return_counts=True)
    return np.unique(e[cnt[inv] == 1])


@dataclass
class EddySolution:
    freq: float
    A: np.ndarray        # (n_nodes, k) vector potential, Wb/m, one column per excitation
    u: np.ndarray        # (N_c, k) voltage drop per unit length of each conductor, V/m
    I: np.ndarray        # (N_c, k) imposed net currents, A
    residual: float      # relative residual of the bordered system
    A_ld: np.ndarray = None   # long-double copies after mixed-precision refinement (solve(..., refine > 0))
    u_ld: np.ndarray = None


class EddySolver:
    """Assembled eddy-current problem on a mesh with meshed conductor interiors.

    sigma: dict conductor region name -> conductivity (S/m); every conductor carries its own net-current
    constraint. mu_r: optional dict region -> relative permeability (default 1). A = 0 on the outer boundary."""

    def __init__(self, mesh, sigma, mu_r=None):
        self.mesh = mesh
        self.conductors = list(sigma)
        mu_r = mu_r or {}
        nu = np.full(len(mesh.tris), 1.0 / mu_0)
        sig = np.zeros(len(mesh.tris))
        for name, tag in mesh.regions.items():
            nu[mesh.region == tag] = 1.0 / (mu_0 * mu_r.get(name, 1.0))
        for name, s in sigma.items():
            sig[mesh.region == mesh.regions[name]] = s
        self.sigma_tri, self.nu_tri = sig, nu
        self.K = fem2d.stiffness(mesh.nodes, mesh.tris, nu)
        self.M = fem2d.mass(mesh.nodes, mesh.tris, sig)
        self.B = np.column_stack([fem2d.load(mesh.nodes, mesh.tris, sig * (mesh.region == mesh.regions[c]))
                                  for c in self.conductors])
        self.G = self.B.sum(axis=0)                     # sigma * area of each conductor
        self.area = self.G / np.array([sigma[c] for c in self.conductors])
        fixed = outer_boundary_nodes(mesh)
        if np.any(self.B[fixed] != 0):
            raise ValueError("a conductor touches the outer boundary (A = 0 there): enlarge the domain")
        self.free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
        self._Mk = [fem2d.mass(mesh.nodes, mesh.tris, sig * (mesh.region == mesh.regions[c]))
                    for c in self.conductors]

    def solve(self, freq, currents, refine=0):
        """Solve for currents (N_c,) or (N_c, k) imposed on the conductors. Returns an `EddySolution`.

        Block elimination (section 2): factorise S = (K + j omega M) on the free nodes (sparse, complex symmetric),
        X = S^{-1} B (one solve per conductor), then (diag G - j omega B^T X) u = I, and A = X u.

        refine > 0: that many steps of mixed-precision iterative refinement (section 7): residuals of both block
        rows computed in long double from the element matrices (never from the float64-assembled K, M, B),
        corrections from the float64 factorisation; long-double copies are kept in A_ld, u_ld."""
        I = np.asarray(currents, float).reshape(len(self.conductors), -1)
        w = 2 * np.pi * freq
        F = self.free
        S = ((self.K + 1j * w * self.M)[F][:, F] * mu_0).tocsc()
        lu = spla.splu(S, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        Bf = self.B[F]
        X = lu.solve(np.ascontiguousarray(Bf * mu_0, dtype=complex))
        Y = np.diag(self.G) - 1j * w * (Bf.T @ X)
        u = np.linalg.solve(Y, I.astype(complex))
        A = np.zeros((self.mesh.n_nodes, I.shape[1]), complex)
        A[F] = X @ u
        r1 = np.linalg.norm(S @ A[F] - mu_0 * (Bf @ u)) / np.linalg.norm(mu_0 * (Bf @ u))
        r2 = np.linalg.norm(self.G[:, None] * u - 1j * w * (Bf.T @ A[F]) - I) / np.linalg.norm(I)
        sol = EddySolution(freq=freq, A=A, u=u, I=I, residual=max(r1, r2))
        if refine > 0:
            e = self._element_ld()
            mu, wl = np.longdouble(mu_0), np.longdouble(w)
            Al, ul = A.astype(np.clongdouble), u.astype(np.clongdouble)
            Il = I.astype(np.longdouble)
            for _ in range(refine):
                r1 = mu * (self._apply_ld(e["K"], Al) + 1j * wl * self._apply_ld(e["M"], Al) - e["B"] @ ul)
                r2 = e["G"][:, None] * ul - 1j * wl * (e["B"].T @ Al) - Il
                z = lu.solve(np.ascontiguousarray(-r1[F].astype(complex)))
                du = np.linalg.solve(Y, (-r2 + 1j * wl * (e["B"][F].T @ z.astype(np.clongdouble))).astype(complex))
                Al[F] += z + X @ du
                ul += du
            r1 = mu * (self._apply_ld(e["K"], Al) + 1j * wl * self._apply_ld(e["M"], Al) - e["B"] @ ul)
            r2 = e["G"][:, None] * ul - 1j * wl * (e["B"].T @ Al) - Il
            res = max(float(np.linalg.norm(r1[F].astype(complex)) / np.linalg.norm(mu_0 * (Bf @ u))),
                      float(np.linalg.norm(r2.astype(complex)) / np.linalg.norm(I)))
            sol = EddySolution(freq=freq, A=Al.astype(complex), u=ul.astype(complex), I=I, residual=res,
                               A_ld=Al, u_ld=ul)
        return sol

    def _element_ld(self):
        """Long-double element data (cached): areas, barycentric gradients, element stiffness (nu) and mass (sigma)
        matrices, and the load vectors B (n_nodes, N_c) and G assembled in long double."""
        if getattr(self, "_eld", None) is None:
            mesh = self.mesh
            p = mesh.nodes.astype(np.longdouble)[mesh.tris]
            ed = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
            area = 0.5 * (ed[:, 1, 0] * ed[:, 2, 1] - ed[:, 1, 1] * ed[:, 2, 0])
            g = np.stack([ed[..., 1], -ed[..., 0]], axis=-1) / (2 * area[:, None, None])
            nu, sg = self.nu_tri.astype(np.longdouble), self.sigma_tri.astype(np.longdouble)
            ref = ((np.ones((3, 3)) + np.eye(3)) / 12).astype(np.longdouble)
            Bl = np.zeros((mesh.n_nodes, len(self.conductors)), np.longdouble)
            for k, c in enumerate(self.conductors):
                m = mesh.region == mesh.regions[c]
                np.add.at(Bl[:, k], mesh.tris[m].ravel(), np.repeat(sg[m] * area[m] / 3, 3))
            self._eld = dict(area=area, g=g, nu=nu, sigma=sg,
                             K=(nu * area)[:, None, None] * np.einsum("mid,mjd->mij", g, g),
                             M=(sg * area)[:, None, None] * ref[None], B=Bl, G=Bl.sum(axis=0))
        return self._eld

    def _apply_ld(self, Eloc, x):
        """sum over elements of E_T x_T, in long double; x (n_nodes, k) -> (n_nodes, k)."""
        y = np.zeros(x.shape, np.clongdouble)
        np.add.at(y, self.mesh.tris.ravel(), np.einsum("mij,mjk->mik", Eloc, x[self.mesh.tris]).reshape(-1, x.shape[1]))
        return y

    # --- post-processing -------------------------------------------------------------------------------------------
    def _drive(self, sol):
        """Nodal values of u_k - j omega A, one array per conductor (J = sigma * this inside conductor k)."""
        w = 2 * np.pi * sol.freq
        return [sol.u[k][None, :] - 1j * w * sol.A for k in range(len(self.conductors))]

    def current_density(self, sol):
        """Nodal J_z (n_nodes, k); a node shared by two conductors cannot occur (they would touch)."""
        J = np.zeros_like(sol.A)
        for k, (c, d) in enumerate(zip(self.conductors, self._drive(sol))):
            nodes = self.mesh.region_nodes(c)
            J[nodes] = self.sigma_tri[self.mesh.region == self.mesh.regions[c]][0] * d[nodes]
        return J

    def losses(self, sol):
        """(N_c, k) integral of |J|^2 / sigma over each conductor (exact for P1: J is linear per triangle)."""
        return np.array([np.real(np.einsum("ik,ik->k", d.conj(), Mk @ d))
                         for d, Mk in zip(self._drive(sol), self._Mk)])

    def energy_matrix(self, sol, regions=None, conjugate=True):
        """(k, k) matrix  A_i^H K_r A_j  (or A_i^T K_r A_j if not conjugate), K_r the stiffness matrix restricted
        to the triangles of `regions` (all if None): integral over those regions of nu grad A_i . grad A_j."""
        K = self.K
        if regions is not None:
            mask = np.isin(self.mesh.region, [self.mesh.regions[r] for r in regions])
            K = fem2d.stiffness(self.mesh.nodes, self.mesh.tris[mask], self.nu_tri[mask])
        A = sol.A
        return (A.conj() if conjugate else A).T @ (K @ A)

    def bilinear_impedance(self, sol):
        """(k, k) matrix from the unconjugated power identity, sum over conductors of integral J_i J_j / sigma
        + j omega A_i^T K A_j, for the excitation columns of sol (equal to I_i^T u_j)."""
        w = 2 * np.pi * sol.freq
        P = sum(d.T @ (Mk @ d) for d, Mk in zip(self._drive(sol), self._Mk))
        return P + 1j * w * (sol.A.T @ (self.K @ sol.A))

    def bilinear_impedance_elementwise(self, sol):
        """Same (k, k) matrix as `bilinear_impedance`, evaluated element by element in long double from the
        geometry (never through the float64-assembled K, M): on each triangle grad A = sum_a A_a grad lambda_a,
        energy nu |T| grad A_i . grad A_j, loss sigma |T|/12 (sum_a d_a e_a + (sum_a d_a)(sum_a e_a)) with
        d = u - j omega A (exact P1 mass form). Uses the long-double solution copies if the solve was refined."""
        e = self._element_ld()
        w = np.longdouble(2 * np.pi * sol.freq)
        A = sol.A_ld if sol.A_ld is not None else sol.A.astype(np.clongdouble)
        u = sol.u_ld if sol.u_ld is not None else sol.u.astype(np.clongdouble)
        cond = self.sigma_tri > 0
        cidx = np.zeros(len(self.mesh.tris), int)
        for m, c in enumerate(self.conductors):
            cidx[self.mesh.region == self.mesh.regions[c]] = m
        At = A[self.mesh.tris]                                           # (M, 3, k)
        gradA = np.einsum("mad,mak->mkd", e["g"], At)                    # (M, k, 2)
        D = u[cidx[cond]][:, None, :] - 1j * w * At[cond]               # (Mc, 3, k)
        k = A.shape[1]
        out = np.zeros((k, k), complex)
        for i in range(k):
            for j in range(k):
                en = (e["nu"] * e["area"] * np.einsum("md,md->m", gradA[:, i], gradA[:, j])).sum()
                di, dj = D[:, :, i], D[:, :, j]
                lo = (e["sigma"][cond] * e["area"][cond] / 12
                      * (np.sum(di * dj, axis=1) + di.sum(axis=1) * dj.sum(axis=1))).sum()
                out[i, j] = complex(lo + 1j * w * en)
        return out

    def impedance(self, freq, signals, reference=None, refine=0):
        """Per-unit-length impedance matrix of `signals` (conductor names) with return through `reference`
        (a conductor name) or, if None, through the outer boundary.

        Returns dict: Z (from voltage drops), Z_energy (unconjugated power identity, assembled matrices), Z_energy_el
        (the same, element by element), R_loss and L_energy (diagonal,
        conjugated power identity), L (H/m; Im Z / omega, or the energy matrix at f = 0), the solution and the
        excitation matrix."""
        idx = {c: k for k, c in enumerate(self.conductors)}
        n = len(signals)
        E = np.zeros((len(self.conductors), n))
        for l, s in enumerate(signals):
            E[idx[s], l] = 1.0
            if reference is not None:
                E[idx[reference], l] = -1.0
        sol = self.solve(freq, E, refine=refine)
        uu = sol.u_ld if sol.u_ld is not None else sol.u
        Z = uu[[idx[s] for s in signals]]
        if reference is not None:
            Z = Z - uu[idx[reference]][None, :]
        Z = Z.astype(complex)
        W = self.energy_matrix(sol, conjugate=False)
        Ze = self.bilinear_impedance(sol)
        Ze_el = self.bilinear_impedance_elementwise(sol)
        w = 2 * np.pi * freq
        L = W.real if freq == 0 else Z.imag / w
        R_loss = self.losses(sol).sum(axis=0)
        L_en = np.real(np.diagonal(self.energy_matrix(sol)))
        return dict(Z=Z, Z_energy=Ze, Z_energy_el=Ze_el, R=Z.real, L=L, R_loss=R_loss, L_energy=L_en, solution=sol, excitation=E)



# ---------------------------------------------------------------------------------------------------------------------
# Frequency sweep and the RLGC(f) table
# ---------------------------------------------------------------------------------------------------------------------
def rl_sweep(solver, freqs, signals, reference=None):
    """R(f), L(f) matrices (n_f, N, N) of `signals` with return through `reference` on a list of frequencies.
    Also returns the per-conductor losses (n_f, N_c, N) of each excitation (which conductor dissipates)."""
    R, L, loss = [], [], []
    for f in freqs:
        z = solver.impedance(f, signals, reference)
        R.append(z["R"])
        L.append(z["L"])
        loss.append(solver.losses(z["solution"]))
    return dict(freq=np.asarray(freqs, float), R=np.array(R), L=np.array(L), loss=np.array(loss),
                conductors=list(solver.conductors))


def rlgc_table(freqs, R, L, C, G_ref, f_ref):
    """Full per-unit-length RLGC(f) table: R, L from the eddy-current solve, C and G from `rlgc_static`
    (G scales linearly with f for a frequency-independent loss tangent: G(f) = G_ref f / f_ref).

    For a single line also Z0 = sqrt(Z/Y) (Re >= 0) and gamma = sqrt(Z Y) = alpha + j beta (alpha, beta >= 0)."""
    f = np.asarray(freqs, float)
    R, L = np.asarray(R), np.asarray(L)
    C = np.broadcast_to(np.asarray(C, float), R.shape)
    G = np.asarray(G_ref, float)[None] * (f / f_ref)[:, None, None]
    out = dict(freq=f, R=R, L=L, G=G, C=np.array(C))
    if R.shape[1:] == (1, 1):
        w = 2 * np.pi * f
        Z = R[:, 0, 0] + 1j * w * L[:, 0, 0]
        Y = G[:, 0, 0] + 1j * w * C[:, 0, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            z0 = np.sqrt(Z / Y)
        gam = np.sqrt(Z * Y)
        gam = np.where(gam.real < 0, -gam, gam)
        out.update(Z0=z0, gamma=gam)
    return out


def save_rlgc(path_stem, table):
    """Write the table to <path_stem>.npz (all arrays) and <path_stem>.csv (one row per frequency; matrix entries
    flattened as R11, R12, ...; for a single line also Z0 and gamma). SI units."""
    np.savez(f"{path_stem}.npz", **table)
    f = table["freq"]
    n = table["R"].shape[1]
    cols, data = ["freq_Hz"], [f]
    for q, unit in (("R", "Ohm_per_m"), ("L", "H_per_m"), ("G", "S_per_m"), ("C", "F_per_m")):
        for i in range(n):
            for j in range(n):
                cols.append(f"{q}{i + 1}{j + 1}_{unit}")
                data.append(table[q][:, i, j])
    if "Z0" in table:
        cols += ["ReZ0_Ohm", "ImZ0_Ohm", "alpha_Np_per_m", "beta_rad_per_m"]
        data += [table["Z0"].real, table["Z0"].imag, table["gamma"].real, table["gamma"].imag]
    np.savetxt(f"{path_stem}.csv", np.column_stack(data), delimiter=",", header=",".join(cols), comments="")
