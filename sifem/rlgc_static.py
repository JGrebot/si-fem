r"""Quasi-static per-unit-length C, G and external L of a 2D transmission-line cross-section (P1 FEM).

Conventions: SI units; time dependence e^{+j omega t}; Y = G + j omega C, Z = R + j omega L; a lossy dielectric is
eps = eps0 eps_r (1 - j tan_d).

1. Why a 2D Laplace problem gives the line parameters
-----------------------------------------------------
A line with N signal conductors and a ground carries, at low enough frequency (cross-section small compared with
the wavelength), a quasi-TEM wave: in each cross-section the transverse E field is the gradient of a potential that
satisfies the 2D Laplace equation, exactly as in electrostatics. The telegrapher equations then need only per-unit-
length matrices: C (charge per volt), L (flux per ampere), G (dielectric leakage), R (conductor loss, computed in
the eddy-current module, not here).

2. Strong form
--------------
In the dielectric region Omega (the cross-section minus the conductors):

    div( eps grad phi ) = 0          in Omega,
    phi = V_i                        on the surface of conductor i (i = 1..N),
    phi = 0                          on ground (coax shield, ground plane, grounded box walls),
    eps d phi / d nu = 0             on "open" walls if any (zero normal flux; the natural condition).

The charge per unit length on conductor i is the flux of D = eps E out of it,
Q_i = -integral_{surface i} eps d phi/dn ds, with n the normal pointing out of the conductor into the dielectric.
By linearity phi = sum_j V_j phi_j, where phi_j solves the problem with V = e_j (1 V on conductor j, 0 elsewhere),
and Q = C V with the (Maxwell) capacitance matrix

    C_ij = charge on conductor i when conductor j is at 1 V and every other conductor at 0 V.

C_ii > 0, C_ij <= 0 for i != j, and every row sum (the capacitance of conductor i to ground) is >= 0, so C is
diagonally dominant. The "mutual capacitance" of circuit simulators is -C_ij.

3. Energy and charge give the same matrix
-----------------------------------------
Green's formula with phi_i, phi_j (both harmonic, phi_i = delta_ik on conductor k, 0 on ground, zero flux on open
walls) gives

    integral_Omega eps grad phi_i . grad phi_j dA = sum_k phi_i|_k * (flux of eps grad phi_j out of Omega through
                                                    conductor k) = Q_i(phi_j) = C_ij,

so C is symmetric and positive definite and the stored energy per unit length is W = (1/2) V^T C V. (Positive
definite for real eps only; with a lossy, complex eps the same identity holds with the unconjugated bilinear form,
so the complex matrix C_c of section 5 is complex symmetric, not Hermitian, and has no definiteness.)

4. Weak form and discrete system
--------------------------------
Weak form: find phi with the Dirichlet values above such that a(phi, v) = integral eps grad phi . grad v dA = 0 for
every v vanishing on the conductors and the ground. With P1 triangles (`fem2d`), phi_h = sum_k Phi_k lambda_k,
and with K the stiffness matrix (coefficient eps, per triangle) the free rows of K Phi = 0 are solved with the
conductor and ground values fixed. One LU factorisation serves the N right-hand sides Phi_1..Phi_N.

Two discrete capacitances:

- energy:  C^E_ij = Phi_i^T K Phi_j = a(phi_i,h, phi_j,h);
- charge (weak flux, the "reaction" of the Dirichlet rows):  C^Q_ij = psi_i^T K Phi_j, with psi_i the vector equal
  to 1 at the nodes of conductor i and 0 elsewhere. For the exact solution this *is* the charge (Green's formula
  with any test function equal to 1 on conductor i and 0 on the other Dirichlet curves).

They agree to round-off: Phi_i - psi_i vanishes at every Dirichlet node, so it is a valid test vector and
(Phi_i - psi_i)^T K Phi_j = 0 because the free rows of K Phi_j are zero.

Convergence. With e = phi_h - phi, which vanishes on the Dirichlet boundary, a(phi, e) = 0 and therefore
C^E_ii = C_ii + a(e, e): its error is the *square* of the energy-norm error, O(h^2) for a smooth solution. For a
real eps, a(e, e) >= 0 and the discrete diagonal capacitance is an upper bound, C^E_ii >= C_ii. For a complex
(lossy) eps the identity still holds, because a(., .) is the unconjugated bilinear form, but a(e, e) is then a
complex number of either sign in its real and imaginary parts: still O(h^2), no longer a bound (neither for
C = Re C_c nor for G). The order drops to O(h^{2s}) near a corner or edge singularity phi ~ r^s (e.g. s = 1/2
at the edge of a thin strip), hence the graded meshes of `mesh2d`. The textbook alternative, integrating
-eps d phi_h/dn along the conductor surface using the constant gradient of the adjacent triangles (`flux_charge`),
inherits the O(h) error of the gradient and converges only at first order. check_01 shows both.

5. Dielectric loss: G
---------------------
With e^{+j omega t}, Ampere's law gives a total current density (sigma + j omega eps) E; a lossy dielectric is
eps = eps' - j eps'' with eps'' = eps' tan_d >= 0. The current leaving conductor i through the dielectric is
I_i = j omega Q_i, where Q_i is the flux of eps E computed with the complex eps (the Laplace equation with complex
eps is current conservation, div((j omega eps) grad phi) = 0, so it also gets the potential right when different
regions have different loss tangents). Solving the same FEM with complex eps gives a complex matrix
C_c = C' - j C'', and

    Y = j omega C_c = omega C'' + j omega C'     =>     C = Re C_c,   G = -omega Im C_c   (>= 0).

For a single homogeneous dielectric, G = omega tan_d C. The complex system is complex symmetric (no conjugation).

6. External inductance, Z0, eps_eff
-----------------------------------
For perfect conductors the magnetic field lives outside the conductors and, with non-magnetic dielectrics, does not
see eps at all. In a homogeneous medium a TEM line satisfies L C = mu eps I. Hence L is the same as for the line
filled with vacuum, whose capacitance matrix is C0:

    L = mu0 eps0 C0^{-1}          (the "external" inductance; the internal part comes from the eddy-current solve).

Single line: Z0 = sqrt(L/C) = 1/(c0 sqrt(C C0)); phase velocity v = 1/sqrt(L C) = c0 sqrt(C0/C), so the effective
permittivity is eps_eff = C / C0.

Symmetric coupled pair: C = [[Cs, Cm], [Cm, Cs]] and likewise L. The swap symmetry makes the even (1, 1) and odd
(1, -1) vectors eigenvectors of both, so they are the two propagating modes, with C_even = C11 + C12 and
C_odd = C11 - C12 (and the same for C0). Each mode is a single line: Z_even = 1/(c0 sqrt(C_e C0_e)),
Z_odd = 1/(c0 sqrt(C_o C0_o)). The differential impedance is 2 Z_odd, the common-mode impedance Z_even / 2.

Assumptions: quasi-static (cross-section << wavelength), perfect conductors for L, frequency-independent eps_r and
tan_d (so G grows linearly with f). Expected accuracy: O(h^2) for smooth geometries (coax), less near sharp edges
unless the mesh is graded there.

Written fresh with P1 FEM. The user's finite-volume code (``~/dev/helmholtz-waveguide/electrostatics.py``) gave the
idea of bracketing the open-domain answer between grounded (Dirichlet) and zero-flux (Neumann) box walls; no code is
reused.
"""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c as C0_LIGHT, epsilon_0, mu_0

from . import fem2d


def eps_per_triangle(mesh, eps_r):
    """Relative permittivity per triangle from a dict region name -> eps_r (complex allowed).

    Triangles of meshed conductor interiors get 1 (all their nodes are fixed, so the value never matters)."""
    out = np.ones(len(mesh.tris), complex if any(np.iscomplexobj(v) for v in eps_r.values()) else float)
    for name, tag in mesh.regions.items():
        if name in eps_r:
            out[mesh.region == tag] = eps_r[name]
        elif name not in mesh.conductors:
            raise KeyError(f"no permittivity given for region {name!r}")
    return out


def solve_potentials(mesh, eps_r, conductors, ground):
    """Unit-excitation potentials: column j is 1 V on conductor j, 0 V on the others and on ground.

    eps_r: dict region -> relative permittivity (complex for loss). conductors: list of conductor names.
    ground: list of curve names held at 0 V (curves not listed, e.g. open box walls, get zero normal flux). It may
    be empty: with N >= 2 conductors the conductors at 0 V then act as the reference (every row of C sums to zero);
    with a single conductor and no ground the potential is the constant 1 V and C = 0.
    Returns Phi (n_nodes, N) and the stiffness matrix K (coefficient eps0 * eps_r, in F/m)."""
    if not conductors:
        raise ValueError("no conductor given: at least one conductor is needed")
    K = fem2d.stiffness(mesh.nodes, mesh.tris, epsilon_0 * eps_per_triangle(mesh, eps_r))
    cnodes = [mesh.conductor_nodes(c) for c in conductors]
    for c, cn in zip(conductors, cnodes):
        if len(cn) == 0:
            raise ValueError(f"conductor {c!r} has no nodes in the mesh")
    gnodes = (np.unique(np.concatenate([mesh.curve_nodes(g) for g in ground])) if len(ground)
              else np.zeros(0, int))
    fixed = np.concatenate(cnodes + [gnodes])
    if len(np.unique(fixed)) != len(fixed):
        raise ValueError("conductors and ground share nodes (touching conductors?)")
    vals = np.zeros((len(fixed), len(conductors)))
    start = 0
    for j, cn in enumerate(cnodes):
        vals[start:start + len(cn), j] = 1.0
        start += len(cn)
    return fem2d.solve_dirichlet(K, fixed, vals), K


def flux_charge(mesh, eps_r, phi, conductor):
    """Charge per unit length on `conductor` by the surface integral -sum eps grad(phi_h).n |edge| over the
    triangles touching it (first-order accurate; for comparison with the energy/residual charge only)."""
    n = mesh.n_nodes
    edges = np.sort(mesh.curves[conductor], axis=1)
    ckeys = edges[:, 0] * n + edges[:, 1]
    # edge opposite vertex i of each triangle
    te = np.sort(mesh.tris[:, [[1, 2], [2, 0], [0, 1]]], axis=2).reshape(-1, 2)
    hit = np.nonzero(np.isin(te[:, 0] * n + te[:, 1], ckeys))[0]
    t, i = hit // 3, hit % 3
    _, g = fem2d.gradients(mesh.nodes, mesh.tris[t])
    grad = np.einsum("mid,mi->md", g, phi[mesh.tris[t]])
    pa, pb = mesh.nodes[te[hit, 0]], mesh.nodes[te[hit, 1]]
    d = pb - pa
    nrm = np.stack([d[:, 1], -d[:, 0]], axis=1)
    side = np.einsum("md,md->m", mesh.nodes[mesh.tris[t, i]] - pa, nrm)
    nrm *= np.sign(side)[:, None]                     # length |d|, pointing into the dielectric triangle
    eps = epsilon_0 * eps_per_triangle(mesh, eps_r)[t]
    return -np.sum(eps * np.einsum("md,md->m", grad, nrm))


def capacitance(mesh, eps_r, conductors, ground, with_flux=False):
    """Maxwell capacitance matrix (F/m). Returns dict with 'C' (energy form Phi^T K Phi), 'C_charge' (residual
    charges psi^T K Phi; equal to 'C' up to round-off), 'phi' (unit potentials) and, if with_flux, 'C_flux'
    (surface-integral charges, first order)."""
    phi, K = solve_potentials(mesh, eps_r, conductors, ground)
    KP = K @ phi
    C = phi.T @ KP
    psi = np.zeros((mesh.n_nodes, len(conductors)))
    for j, c in enumerate(conductors):
        psi[mesh.conductor_nodes(c), j] = 1.0
    out = {"C": C, "C_charge": psi.T @ KP, "phi": phi}
    if with_flux:
        out["C_flux"] = np.array([[flux_charge(mesh, eps_r, phi[:, j], ci) for j in range(len(conductors))]
                                  for ci in conductors])
    return out


@dataclass
class StaticRLGC:
    """Per-unit-length quasi-static line parameters (SI)."""
    freq: float
    C: np.ndarray        # F/m, Re of the complex capacitance
    G: np.ndarray        # S/m at freq
    L: np.ndarray        # H/m, external
    C0: np.ndarray       # F/m, air-filled
    phi: np.ndarray      # unit potentials (n_nodes, N), real part, with the actual dielectrics

    @property
    def eps_eff(self):
        """Single line: C / C0. Pair: even/odd values."""
        if self.C.shape == (1, 1):
            return self.C[0, 0] / self.C0[0, 0]
        return {"even": self._mode(self.C, +1) / self._mode(self.C0, +1),
                "odd": self._mode(self.C, -1) / self._mode(self.C0, -1)}

    @property
    def Z0(self):
        """Single line: 1/(c0 sqrt(C C0)) in Ohm."""
        if self.C.shape != (1, 1):
            raise ValueError("Z0 is for a single line; use Z_even_odd for a pair")
        return 1.0 / (C0_LIGHT * np.sqrt(self.C[0, 0] * self.C0[0, 0]))

    @staticmethod
    def _mode(M, s):
        return M[0, 0] + s * M[0, 1]

    @property
    def Z_even_odd(self):
        """Symmetric pair: (Z_even, Z_odd) in Ohm, from C_e/o = C11 +/- C12 and C0_e/o."""
        if self.C.shape != (2, 2):
            raise ValueError("even/odd impedances need exactly two conductors")
        return tuple(1.0 / (C0_LIGHT * np.sqrt(self._mode(self.C, s) * self._mode(self.C0, s))) for s in (+1, -1))


def rlgc_static(mesh, eps_r, conductors, ground, freq=1e9, tan_d=None):
    """C, G (at `freq`), external L and the air-filled C0 of a cross-section.

    eps_r: dict region -> real relative permittivity; tan_d: dict region -> loss tangent (missing: lossless).
    The complex permittivity eps_r (1 - j tan_d) is used for C and G (section 5 of the module docstring)."""
    tan_d = tan_d or {}
    eps_c = {k: v * (1 - 1j * tan_d.get(k, 0.0)) for k, v in eps_r.items()}
    res = capacitance(mesh, eps_c, conductors, ground)
    Cc = res["C"]
    C0 = capacitance(mesh, {k: 1.0 for k in eps_r}, conductors, ground)["C"]
    return StaticRLGC(freq=freq, C=Cc.real, G=-2 * np.pi * freq * Cc.imag, L=mu_0 * epsilon_0 * np.linalg.inv(C0),
                      C0=C0, phi=res["phi"].real)
