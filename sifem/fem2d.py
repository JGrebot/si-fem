r"""Linear (P1) finite elements on triangles: element matrices, sparse assembly, Dirichlet elimination.

Model problem
-------------
Find u with  -div(a grad u) + c u = f  in a 2D domain, u = g on the Dirichlet part of the boundary, and zero flux
a du/dn = 0 on the rest (the "natural" condition: it needs no code). The coefficients a, c are constant per
triangle and may be complex (a lossy permittivity, or i*omega*sigma in the eddy-current equation).

Weak form: multiply by a test function v that vanishes on the Dirichlet boundary and integrate by parts,

    integral( a grad u . grad v ) + integral( c u v ) = integral( f v )     for all such v.

No complex conjugate is taken on v: the bilinear form is complex *symmetric* (A = A^T), not Hermitian, which is the
right structure for a lossy but reciprocal medium.

P1 element
----------
On a triangle with vertices p_0, p_1, p_2 the basis functions are the barycentric coordinates lambda_i (linear,
1 at vertex i, 0 at the other two). Their gradients are constant:

    grad lambda_i = (e_y, -e_x) / (2 |T|),     e = p_{i+1} - p_{i-1}  (indices mod 3),

i.e. the opposite edge turned by -90 degrees: normal to that edge, pointing towards vertex i for a
counter-clockwise triangle, and of length 1/(height over that edge). |T| is the area. Hence the element matrices, exactly (no quadrature error for piecewise constant a, c):

    stiffness  K^T_ij = a_T |T| grad lambda_i . grad lambda_j
    mass       M^T_ij = c_T |T| (1 + delta_ij) / 12          (from integral lambda_i lambda_j = |T|(1+delta_ij)/12)

Assembly sums the 3x3 element matrices into the global sparse matrix (COO triplets, duplicates summed by scipy).
Everything is vectorised over triangles with numpy; there is no Python loop over elements.

Dirichlet elimination
---------------------
Split the unknowns into free (F) and fixed (D) nodes, u = (u_F, u_D) with u_D = g known. The equations of the free
rows read  A_FF u_F = f_F - A_FD g.  We solve that reduced system with a sparse LU factorisation (SuperLU, scipy
`splu`); one factorisation serves several right-hand sides (one per conductor in `rlgc_static`). The rows of the
fixed nodes are not solved; their residual  r_D = (A u - f)_D  is the discrete "reaction", i.e. the flux through
the Dirichlet boundary, which `rlgc_static` uses as conductor charge.

Accuracy (smooth solution): O(h) in the energy norm, O(h^2) in L2, and O(h^2) for energy-type functionals
(capacitance) because their error is the square of the energy-norm error.

Written fresh for this project (no reuse).
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


def gradients(nodes, tris):
    """Areas (M,) and barycentric gradients (M, 3, 2) of counter-clockwise triangles."""
    p = nodes[tris]                                   # (M, 3, 2)
    e = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)   # e_i = p_{i+1} - p_{i-1}: edge opposite vertex i
    area = 0.5 * (e[:, 1, 0] * e[:, 2, 1] - e[:, 1, 1] * e[:, 2, 0])
    if np.any(area <= 0):
        raise ValueError("triangles must be counter-clockwise and non-degenerate")
    # grad lambda_i is normal to the opposite edge, pointing into the triangle towards vertex i:
    # for a counter-clockwise triangle that is (e_y, -e_x) / (2 area).
    g = np.stack([e[..., 1], -e[..., 0]], axis=-1) / (2 * area[:, None, None])
    return area, g


def _assemble(tris, local, n):
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    return sps.coo_matrix((local.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def stiffness(nodes, tris, coef=1.0):
    """Global matrix of integral(coef grad u . grad v); coef scalar or (M,) per triangle (complex allowed)."""
    area, g = gradients(nodes, tris)
    coef = np.broadcast_to(np.asarray(coef), area.shape)
    local = (coef * area)[:, None, None] * np.einsum("mid,mjd->mij", g, g)
    return _assemble(tris, local, len(nodes))


def mass(nodes, tris, coef=1.0):
    """Global matrix of integral(coef u v); coef scalar or (M,) per triangle (complex allowed)."""
    area, _ = gradients(nodes, tris)
    coef = np.broadcast_to(np.asarray(coef), area.shape)
    ref = (np.ones((3, 3)) + np.eye(3)) / 12.0
    local = (coef * area)[:, None, None] * ref[None]
    return _assemble(tris, local, len(nodes))


def load(nodes, tris, f=1.0):
    """Load vector of integral(f v) for f constant per triangle: each vertex gets f |T| / 3."""
    area, _ = gradients(nodes, tris)
    f = np.broadcast_to(np.asarray(f), area.shape)
    b = np.zeros(len(nodes), np.result_type(f.dtype, np.float64))
    np.add.at(b, tris.ravel(), np.repeat(f * area / 3, 3))
    return b


def solve_dirichlet(A, fixed, values, rhs=None):
    """Solve A u = rhs on the free nodes with u[fixed] = values.

    fixed: (nD,) node indices; values: (nD,) or (nD, k) for k right-hand sides at once; rhs: (n,) or (n, k) or None.
    Returns u with shape (n,) or (n, k). The reduced matrix A_FF is factorised once (sparse LU).
    """
    n = A.shape[0]
    values = np.asarray(values)
    k_shape = values.shape[1:]
    vals = values.reshape(len(fixed), -1)
    k = vals.shape[1]
    free = np.setdiff1d(np.arange(n), fixed)
    dtype = np.result_type(A.dtype, vals.dtype, np.float64 if rhs is None else np.asarray(rhs).dtype)
    b = np.zeros((n, k), dtype) if rhs is None else np.asarray(rhs, dtype).reshape(n, -1) * np.ones((1, k))
    A = A.tocsr()
    b_free = b[free] - A[free][:, fixed] @ vals
    lu = spla.splu(A[free][:, free].tocsc().astype(dtype))
    u = np.zeros((n, k), dtype)
    u[fixed] = vals
    u[free] = lu.solve(np.ascontiguousarray(b_free))
    return u.reshape((n,) + k_shape)
