r"""The 20 GHz WR42 waveguide combiner (milestone M3b): geometry, mesh, ports, sweep, superposition.

The case is the four-port quadrature hybrid of the Ansys tutorial "Getting Started with HFSS: 20 GHz
Waveguide Combiner" (outline from the study note docs/vendor/notes/hfss_waveguide_combiner.tex,
appendix A; the note is not copied here). Conventions: e^{+j w t}, SI units at every public
interface (the outline is tabulated in mils, 1 mil = 25.4 um, and converted once). No reused code;
the solver is ``sifem.fem3d`` (M3) with port modes from ``sifem.portmodes`` (M2).

1. Geometry
-----------
The air volume is a right prism: a plane outline (seen from above, in the (x, y) plane) extruded
along z. The half outline (y <= 0) has 24 vertices; its first and last vertices, (0, 0) and
(612, 0) mil, lie on the mirror line y = 0, so after mirroring y -> -y the segment between them is
interior: it is the coupling slot through which the two halves exchange power. The full outline is
therefore vertices 2..23 of the half followed by their mirror images in reverse order (44 vertices);
the short segments x = 0 and x = 612 mil, |y| <= 53 mil, are the end faces of the two metal septa
(106 mil thick) on either side of the slot. The real guide is 170 mil high; we model 0 <= z <= 85
mil (section 2).

Ports (faces of the WR42 arms, 420 x 85 mil each, all in planes x = const):
    port 1: x = -944 mil, -1130 <= y <= -710      port 2: x = 1562 mil, -683 <= y <= -263
    port 3: x = -944 mil,   710 <= y <= 1130      port 4: x = 1562 mil,  263 <= y <= 683
This is the tutorial's numbering, read from its screenshots (Ansys, "Getting Started with HFSS:
20 GHz Waveguide Combiner", 2025 R2, pages 5-13 to 5-16, PDF pages 56-58: the highlighted port faces
located with the drawn X/Y axes against the vertex table): ports 1 and 3 open at the x = -944 end,
2 and 4 at the x = 1562 end; 1 and 2 are on the same half (y < 0); 2 and 4 are the inputs, 1 the
combined output, 3 the isolated port; integration lines on ports 2 and 4, along +z. The TikZ outline
of the study note has the two ends swapped (it puts 1 and 3 at x = 1562); a first version of this
module followed it, and its |S11| had no minimum in the band while the reflection at the x = -944
end had one at the HFSS frequency, which is how the swap was found. S is stored in label order:
S[i-1, j-1] = S_ij.

2. Why a half model with a PEC lid, and why the field is two-dimensional
------------------------------------------------------------------------
The device is symmetric about the mid-height plane z = 85 mil and the TE10 excitation is even about
it, with E vertical. A vertical field that is even under z -> 2 z0 - z has no tangential component
on the plane, so n x E = 0 there: the plane is a perfect electric wall, which is the default for
every non-port face in ``fem3d``. More is true here: the outline does not depend on z, the top and
bottom faces are PEC, and the TE10 mode of every port, E = E0 sin(pi s / a) z_hat (s across the
arm), does not depend on z either. The field E = E_z(x, y) z_hat with

    Laplacian_xy E_z + k0^2 E_z = 0  in the outline,   E_z = 0 on the side walls,

satisfies Maxwell's equations in the prism and every boundary condition (on the lids E is normal),
so by uniqueness it is THE solution: the combiner is an H-plane device, a 2D scalar Helmholtz problem
in disguise, and its S-matrix does not depend on the height at all (85 or 170 mil give the same S).
Consequences used below:
  * the exact field is constant in z, so one might hope to mesh with a few flat layers
    (``layers``, a structured extrusion). Measured at 20 GHz, in-plane h = 0.5 mm: 1 layer gives
    |S12| = 0.674, 2 layers 0.695, 4 layers 0.699, an isotropic unstructured mesh 0.700 (and
    0.700 at h = 0.4 mm). The discrete Whitney field on flat, elongated tetrahedra is poor even
    though the exact field does not vary in z, and with layer thickness ~ h the extruded mesh has
    more edges than the isotropic one. So the checks use isotropic meshes (``layers=None``); the
    option is kept for that comparison;
  * the domain is thin (2.16 mm against 64 x 57 mm), so the sparse LU fills like a 2D problem:
    387k edges give 1.6e8 LU entries (3.5 GB), against 1.1e8 for 128k edges of a long WR42 guide;
  * the half model halves the volume but S is unchanged; the port impedance multiplier (2 for a PEC
    cut of TE10, Z_pv = V V*/(2 P*) with half the voltage and half the power) only matters for
    impedances, not for these power-wave S-parameters.

3. Integration lines and the phase of S
---------------------------------------
Each port mode is fixed up to a complex factor; ``portmodes`` normalises it to 1 W and makes the
voltage along the port's integration line real and positive. We draw every line from the bottom wall
z = 0 up to the lid z = 85 mil at the middle of the port face, the same global direction (+z) at all
four ports, so all four modes have E_z > 0 at the line (the tutorial draws lines on ports 2 and 4
only, the ones whose relative phase matters; lines on 1 and 3 merely fix their signs the same way). The phase of S_ij depends on the sign of the
mode at port i and at port j (flipping the line of port j flips the sign of column j and row j).
The quadrature test uses phase(S12) - phase(S14): port 1 is common (its sign cancels), and ports 2
and 4 are mirror images with lines in the same direction, so the difference is a property of the
device, not of the bookkeeping. Reference planes are the port faces (as in the tutorial), and the
faces of 2 and 4 are mirror images, so plane shifts cancel in the difference too.

Expected sign (Riblet short-slot coupler argument). Split any excitation into its even and odd
parts under the mirror y -> -y. In the slot region the two guides form one wide guide; the even part
travels there as a TE10-like wave, the odd part as a TE20-like wave, with phase lengths
theta_e > theta_o (TE10 has the larger beta). Driving one input with 1 = (1/2)(1, 1) + (1/2)(1, -1)
(even + odd), the wave reaching the output on the SAME half is (e^{-j theta_e} + e^{-j theta_o})/2
(through) and the one on the OTHER half (e^{-j theta_e} - e^{-j theta_o})/2 (coupled); their ratio
is -j tan((theta_e - theta_o)/2), so the coupled wave lags the through wave by a quarter period
(e^{+jwt}: lag = more negative phase) when the split is 3 dB (theta_e - theta_o = pi/2). In the
tutorial's numbering port 1 (x = -944, y < 0) is reached through from port 2 (x = 1562, y < 0, same
half) and coupled from port 4 (x = 1562, y > 0): S14 = -j S12, phase(S12) - phase(S14) = +90 deg,
and a4 = a2 e^{+j pi/2} adds at port 1 (b1 = S12 a2 (1 + (-j)(j)) = 2 S12 a2) and cancels at port 3
(by the mirror, S34 = S12 and S32 = S14 = -j S12: b3 = S12 a2 (-j + j) = 0). The direction of travel
(from x = 1562 towards x = -944, the reverse of the note's assignment) does not enter the argument;
reciprocity S_ij = S_ji confirms that the two assignments give the same phase difference. With e^{-jwt} (conj S) the sign would be -90 deg: the sign test is a test of the convention.
For a y-symmetric lossless junction whose even and odd half-circuits are matched, S12 and S14 are
exactly orthogonal (S12 = (Te + To)/2, S14 = (Te - To)/2 with |Te| = |To| = 1); the deviation from
90 deg measures the residual mismatch.

4. Superposition
----------------
One LU factorisation per frequency gives the four fields x_q for a_q = 1 (1 W incident at port q, all
others matched). Linearity: for incident amplitudes a, b = S a and the field is x a. Driving 2 and 4
with 1 W each, a4 = a2 e^{j phi}: P_1 = |S12 + S14 e^{j phi}|^2, P_3 = |S32 + S34 e^{j phi}|^2
(watts, half model; the full device carries twice these). No new solve.

5. Field maps
-------------
On a PEC face only the normal component of E survives, and at a mesh node k of the owning tetrahedron
the Whitney field is E(k) = sum over edges (k, j) of x_kj grad lambda_j - sum over edges (i, k) of
x_ik grad lambda_i (barycentric lambda_k = 1 there). ``face_field`` evaluates this vectorised on all
boundary triangles of a plane and averages it at the nodes, for a smooth map. The lid z = 85 mil is
the symmetry plane of the real device (its mid-height); by section 2, |E| is the same on the bottom.

6. Extracted quantities
-----------------------
S(f) is analytic and slowly varying over the band; each entry is interpolated as a complex cubic
spline in f (real and imaginary parts), and the crossing |S12| = |S14| (Brent root) and the minimum
of |S11| (bounded scalar minimisation of |S11|^2, smooth even where |S11| has a cusp-like dip) are
found on the spline (the minimum of |S22| too: the reflection at the other end of the device).
``refine_quantities`` adds direct solves at the estimates and repeats, so the
final numbers rest on solves at (or within a few MHz of) the reported frequencies.

7. Meshes for second-order elements (``order=2``, check 20)
-----------------------------------------------------------
The grading ``GRADE`` (size h/4 within a radius h of the 270-degree corners) scales with h: it
lowers the constant of the corner-singularity error but not its rate, O(h^{4/3}) for S whatever the
element degree. For degree p the rate of the smooth part, O(h^{2p}), is recovered by the power-law
grading of ``sifem.hplane2d`` (section 5 there): within a FIXED radius R of every corner whose
singular exponent lambda = 180/alpha is not an integer and is below p + 1, the size is
h (r/R)^mu, mu = 1 - lambda/(p+1) (7/9 at the 270-degree corners for p = 2), floored at
R (h/R)^{1/(1-mu)}; every size scales with h, so the meshes form a one-parameter family
(``GRADE_P2``, a Gmsh size callback on the distance to the vertical corner edges). With ``layers=1``
the in-plane triangulation is extruded as one layer of prisms, each cut into 3 tetrahedra: the exact
field does not vary in z (section 2), and second-order elements represent it well on that layer
(order 1 did not, see section 2).
"""
import resource
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

from sifem.fem3d import Port, Problem
from sifem.mesh3d import TET_EDGES, generate

MIL = 25.4e-6
HEIGHT = 85 * MIL
HALF_OUTLINE_MIL = np.array([
    (0, 0), (0, -53), (-147, -53), (-474, -367), (-474, -710), (-944, -710), (-944, -1130),
    (-369, -1130), (-27, -792), (-27, -467), (83, -467), (146, -433), (255, -433), (337, -411),
    (427, -411), (506, -523), (682, -523), (915, -683), (1562, -683), (1562, -263), (1073, -263),
    (858, -53), (612, -53), (612, 0)], float)
# port label -> (x of the face, y of its centre) in mil; faces are 420 mil wide
PORT_FACES_MIL = {1: (-944, -920), 2: (1562, -473), 3: (-944, 920), 4: (1562, 473)}
PORT_WIDTH_MIL = 420.0
# straight arm sections (both walls parallel), mil: x range, |y| range
ARM_BOX_MIL = {2: ((1073, 1562), (-683, -263)), 4: ((1073, 1562), (263, 683)),
               1: ((-944, -474), (-1130, -710)), 3: ((-944, -474), (710, 1130))}
F_BAND = (19.5e9, 20.4e9)
# corner grading used by checks 12 and 13: h/4 within h of the 270 deg corners, back to h at 4 h
GRADE = dict(factor=0.25, r_in=1.0, r_out=4.0, min_angle=269.0)
# power-law grading for degree-p elements (check 20, order 2): size h (r/R)^mu within a FIXED radius R
# of every singular corner, mu = 1 - lambda/(p+1), lambda = 180/alpha (section 7)
GRADE_P2 = dict(power_p=2, R=1.5e-3)
SIGMA_AL = 3.8e7          # S/m, HFSS library aluminium (tutorial pp. 5-2 to 5-6)
# Independent 2D H-plane reference (check 17, sifem/hplane2d.py: the exact reduction E = E_z(x, y) z,
# P2/P3 elements, corner-graded meshes, 10-mode ports; values copied from out/check_17.json, run of
# 16 Dec 2026, tutorial numbering). Uncertainties there: +-0.3 kHz on the crossing; single-mode ports
# change it by -3 kHz. Used as the yardstick for the 3D convergence in checks 12 and 13.
REF2D = dict(pec=dict(f_cross=19.8857413e9, dB_cross=-3.05252, dphi_cross=89.856,
                      f_s11min=20.00814e9, s11min_dB=-33.47),
             al=dict(f_cross=19.8833256e9, dB_cross=-3.08854, f_s11min=20.00592e9))
# errors of the crossing on the UNIFORM meshes of the first check-12 run (h = 1.131, 0.8, 0.566,
# 0.4 mm), against REF2D (orchestrator's comparison, 16 Dec): kept to compare orders with grading
UNIFORM_CROSS_ERR = [82.8e6, 67.6e6, 60.4e6, 43.5e6]
HFSS = dict(f_cross=19.94e9, dB_cross=-3.09, f_s11min=20.04e9, arm3_ratio=0.006)


def outline():
    """Full outline (44, 2) in metres, counter-clockwise or not (gmsh does not care)."""
    low = HALF_OUTLINE_MIL[1:23]
    up = low[::-1] * np.array([1.0, -1.0])
    return np.vstack([low, up]) * MIL


def reentrant_corners(min_angle_deg=180.0):
    """Corners of the outline whose interior angle exceeds ``min_angle_deg``: list of (x, y, angle)
    (m, m, deg). Near a corner of interior angle alpha the field behaves like r^(pi/alpha - 1)
    (E_z ~ r^(pi/alpha)): singular for alpha > 180 deg, most strongly at the 270 deg corners (septum
    tips, arm bends), r^(-1/3)."""
    P = outline()
    n = len(P)
    sgn = np.sign(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = b - a, c - b
        cr, dt = u[0] * v[1] - u[1] * v[0], u @ v
        turn = np.degrees(np.arctan2(cr, dt))               # exterior turning angle (signed)
        interior = 180.0 - sgn * turn
        if interior > min_angle_deg:
            out.append((b[0], b[1], interior))
    return out


def make_mesh(h, layers=None, grade=None, verbose=False):
    """Tetrahedral mesh of the half-height combiner, in-plane size h (m).

    layers : number of element layers along z (structured extrusion of the in-plane triangulation,
        each prism split into 3 tetrahedra by Gmsh); None = isotropic unstructured mesh of size h.
    grade : None, or dict(factor, r_in, r_out, min_angle): local refinement around the vertical
        edges of the re-entrant corners with interior angle > min_angle (deg): size factor * h up
        to a distance r_in * h, rising linearly to h at r_out * h (Gmsh Distance + Threshold
        fields). The radii scale with h, so a sequence of h is a self-similar family of graded
        meshes (the refinement study stays a study in one parameter).
        Or grade = dict(power_p, R): power-law grading for degree-p elements (section 7, GRADE_P2)."""
    xy = outline()
    power = grade is not None and "power_p" in grade
    corners = [] if grade is None or power else reentrant_corners(grade.get("min_angle", 269.0))
    if power:
        from sifem.hplane2d import grading_corners
        R = grade["R"]
        pcorners = grading_corners(xy, grade["power_p"])
        floors = [R * (h / R) ** (1.0 / (1.0 - mu)) for _, _, mu in pcorners]

        def size(dim, tag, x, y, z, lc):
            s = h
            for (cx, cy, mu), fl in zip(pcorners, floors):
                r = np.hypot(x - cx, y - cy)
                if r < R:
                    s = min(s, max(h * (r / R) ** mu, fl))
            return s

    def build(gmsh):
        occ = gmsh.model.occ
        pts = [occ.addPoint(x, y, 0.0) for x, y in xy]
        lines = [occ.addLine(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))]
        surf = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        if layers:
            ext = occ.extrude([(2, surf)], 0, 0, HEIGHT, numElements=[layers], recombine=False)
        else:
            ext = occ.extrude([(2, surf)], 0, 0, HEIGHT)
        occ.synchronize()
        vols = [t for d, t in ext if d == 3]
        gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, vols), "air")
        if power:
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.model.mesh.setSizeCallback(size)
        if corners:
            e = 1.0 * MIL                                   # OCC boxes are padded by ~1e-7 m
            curves = []
            for x, y, _ in corners:
                found = gmsh.model.getEntitiesInBoundingBox(x - e, y - e, -e, x + e, y + e,
                                                            HEIGHT + e, 1)
                if len(found) != 1:
                    raise RuntimeError(f"corner ({x}, {y}): {len(found)} vertical edges found")
                curves.append(found[0][1])
            fld = gmsh.model.mesh.field
            dist = fld.add("Distance")
            fld.setNumbers(dist, "CurvesList", curves)
            fld.setNumber(dist, "Sampling", 200)
            thr = fld.add("Threshold")
            fld.setNumber(thr, "InField", dist)
            fld.setNumber(thr, "SizeMin", grade["factor"] * h)
            fld.setNumber(thr, "SizeMax", h)
            fld.setNumber(thr, "DistMin", grade["r_in"] * h)
            fld.setNumber(thr, "DistMax", grade["r_out"] * h)
            fld.setAsBackgroundMesh(thr)
            # without this, Gmsh interpolates the small corner sizes of the boundary curves over
            # every surface and volume touching a corner (measured: +53 % edges at h = 0.4 mm for a
            # zone of radius 2 h, independent of the radius)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    return generate(build, h, verbose=verbose)


def make_ports(mesh, multiplier=2.0):
    """The four TE10 waveports in label order 1..4, integration lines z = 0 -> 85 mil at mid-face."""
    ports = []
    tol = 1e-3 * MIL
    for label in (1, 2, 3, 4):
        xm, ym = PORT_FACES_MIL[label]
        x0, yc = xm * MIL, ym * MIL
        half = 0.5 * PORT_WIDTH_MIL * MIL
        faces = mesh.select_plane((x0, 0, 0), (1, 0, 0),
                                  inside=lambda c, yc=yc: np.abs(c[:, 1] - yc) < half + tol)
        X = mesh.nodes[mesh.bfaces[faces]]
        area = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1).sum()
        if abs(area / (PORT_WIDTH_MIL * MIL * HEIGHT) - 1) > 1e-9:
            raise RuntimeError(f"port {label}: face area {area} does not match 420 x 85 mil")
        ports.append(Port(faces, vline=((x0, yc, 0.0), (x0, yc, HEIGHT)), label=str(label),
                          multiplier=multiplier))
    return ports


def make_problem(h, layers=None, grade=None, sigma=None, mesh=None, verbose=False, order=1):
    """Problem with PEC walls, or (sigma given, S/m) surface-impedance walls on every boundary face
    except the four ports and the symmetry lid z = 85 mil (which stays PEC: the HFSS model has an
    aluminium finite-conductivity boundary on the bottom and side faces, perfect E on top).
    order : element order of ``fem3d.Problem`` (1 or 2)."""
    if mesh is None:
        mesh = make_mesh(h, layers=layers, grade=grade, verbose=verbose)
    ports = make_ports(mesh)
    if sigma is None:
        return Problem(mesh, ports, order=order)
    from sifem.fem3d import ImpedanceWall, wall_faces
    walls = wall_faces(mesh, *[p.faces for p in ports], lid_faces(mesh))
    return Problem(mesh, ports, impedance=[ImpedanceWall(walls, sigma=sigma, label="Al")], order=order)


def lid_faces(mesh):
    """Boundary faces of the symmetry plane z = 85 mil."""
    return mesh.select_plane((0, 0, HEIGHT), (0, 0, 1))


def hfss_tolerance(sp, f_cross, f_min, dS=0.005):
    """What a tolerance dS on every complex S entry (HFSS Max Delta S) means in frequency.

    Crossing: g(f) = |S12| - |S14| has slope g'; a change of dS in one entry moves g by up to dS,
    in both entries (opposite directions) by up to 2 dS, so the crossing moves by dS/|g'| (one
    entry) or 2 dS/|g'| (worst case). Reflection minimum: near f0, S11(f) ~ S0 + S' (f - f0) with
    S0 orthogonal to S' (that is what makes f0 the minimum of |S11|); adding delta moves the minimum
    to f0 - Re(delta conj S')/|S'|^2, at most dS/|S'|. ``sp``: complex spline of S (``spline``).
    Returns dict of slopes and frequency shifts (Hz)."""
    d = 1e6
    g = lambda x: abs(sp(x)[0, 1]) - abs(sp(x)[0, 3])
    gp = (g(f_cross + d) - g(f_cross - d)) / (2 * d)
    Sp = (sp(f_min + d)[0, 0] - sp(f_min - d)[0, 0]) / (2 * d)
    return dict(g_slope_per_Hz=gp, df_cross_one=dS / abs(gp), df_cross_worst=2 * dS / abs(gp),
                S11_slope_per_Hz=abs(Sp), df_min=dS / abs(Sp))


def peak_rss_MB():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sweep(problem, freqs, keep_fields_at=None, verbose=False):
    """S (F, 4, 4) over ``freqs`` and stats of the last solve; optionally keep the Solution (with
    fields) at the frequency ``keep_fields_at`` (must be one of freqs)."""
    S, kept, t0 = [], None, time.perf_counter()
    for f in freqs:
        keep = keep_fields_at is not None and abs(f - keep_fields_at) < 1.0
        sol = problem.solve(f, keep_fields=keep)
        S.append(sol.S)
        if keep:
            kept = sol
        if verbose:
            print(f"    f = {f/1e9:.4f} GHz  factor {sol.stats['t_factor']:.2f} s  "
                  f"LU {sol.stats['nnz_LU']:.2e}", flush=True)
    stats = dict(sol.stats, t_sweep=time.perf_counter() - t0, n_freq=len(freqs),
                 peak_rss_MB=peak_rss_MB())
    return np.array(S), stats, kept


# ---------------------------------------------------------------------------------------------
# quantities from S(f)
def spline(freqs, S):
    """Complex cubic spline of S (F, ...) in f."""
    order = np.argsort(freqs)
    f, S = np.asarray(freqs)[order], np.asarray(S)[order]
    re, im = CubicSpline(f, S.real, axis=0), CubicSpline(f, S.imag, axis=0)
    return lambda x: re(x) + 1j * im(x)


def db(x):
    return 20 * np.log10(np.abs(x))


def phase_diff_deg(Sa, Sb):
    """phase(Sa) - phase(Sb) wrapped to (-180, 180]."""
    return np.degrees(np.angle(Sa / Sb))


def quantities(freqs, S):
    """Crossing of |S12| and |S14|, minimum of |S11|, and values there, from a spline of S."""
    sp = spline(freqs, S)
    fd = np.linspace(min(freqs), max(freqs), 2001)
    Sd = sp(fd)
    g = np.abs(Sd[:, 0, 1]) - np.abs(Sd[:, 0, 3])
    idx = np.flatnonzero(np.sign(g[:-1]) != np.sign(g[1:]))
    out = dict(n_cross=len(idx))
    if len(idx):
        k = idx[np.argmin(np.abs(fd[idx] - HFSS["f_cross"]))]
        fx = brentq(lambda x: abs(sp(x)[0, 1]) - abs(sp(x)[0, 3]), fd[k], fd[k + 1], xtol=1e-3)
        Sx = sp(fx)
        out.update(f_cross=fx, dB_cross=float(db(Sx[0, 1])), dB14_cross=float(db(Sx[0, 3])),
                   dphi_cross=float(phase_diff_deg(Sx[0, 1], Sx[0, 3])))
    else:
        out.update(f_cross=np.nan, dB_cross=np.nan, dB14_cross=np.nan, dphi_cross=np.nan)
    for i in (0, 1):                                   # |S11| (x = -944 end), |S22| (x = 1562 end)
        k = int(np.argmin(np.abs(Sd[:, i, i])))
        lo, hi = fd[max(k - 2, 0)], fd[min(k + 2, len(fd) - 1)]
        r = minimize_scalar(lambda x: abs(sp(x)[i, i]) ** 2, bounds=(lo, hi), method="bounded",
                            options=dict(xatol=1e-3))
        n = f"s{i+1}{i+1}min"
        out.update({f"f_{n}": float(r.x), f"{n}_dB": float(db(sp(r.x)[i, i])),
                    f"{n}_interior": bool(fd[1] < r.x < fd[-2])})
    return out


def refine_quantities(problem, freqs, S, rounds=2, verbose=False):
    """Add direct solves at the spline estimates of f_cross, f_s11min, f_s22min, ``rounds`` times.

    Returns (freqs, S, q, history) with q from the final spline; history holds the estimates after
    each round (their change is the interpolation error)."""
    freqs, S = list(freqs), list(S)
    hist = [quantities(freqs, S)]
    for _ in range(rounds):
        q = hist[-1]
        cand = [q["f_cross"]] + [q[f"f_{n}"] for n in ("s11min", "s22min") if q[f"{n}_interior"]]
        for f in cand:
            if np.isfinite(f) and min(abs(np.array(freqs) - f)) > 1e3:
                sol = problem.solve(f, keep_fields=False)
                freqs.append(f)
                S.append(sol.S)
                if verbose:
                    print(f"    refine: solved at {f/1e9:.5f} GHz", flush=True)
        o = np.argsort(freqs)
        freqs, S = [freqs[i] for i in o], [S[i] for i in o]
        hist.append(quantities(freqs, S))
    return np.array(freqs), np.array(S), hist[-1], hist


# ---------------------------------------------------------------------------------------------
# superposition and fields
def drive(phi_deg, a2=1.0):
    """Incident amplitudes (4,) for ports 2 and 4 at 1 W each, a4 = a2 e^{j phi}."""
    a = np.zeros(4, complex)
    a[1] = a2
    a[3] = a2 * np.exp(1j * np.radians(phi_deg))
    return a


def output_powers(S, a):
    """Outgoing powers |b_i|^2 (W, half model) for incident amplitudes a; S (4, 4)."""
    return np.abs(S @ a) ** 2


def port_amplitudes(sol, x):
    """Outgoing amplitudes b at the four ports read from a full edge-DOF field x (n_edges,), given
    the incident amplitudes are a: returns c = a + b (total modal amplitude) per port."""
    out = []
    for g, ms in zip(sol.problem.geo, sol.modes):
        out.append(ms[0].amplitude(x[g.gedges]))
    return np.array(out)


def face_field(mesh, x, z0):
    """E at the nodes of the boundary triangles in the plane z = z0.

    Returns (tris (K, 3) node indices into ``nodes``, nodes (N, 2) xy in m, E (N, 3) complex), with E
    averaged at each node over the triangles that share it (from each owning tetrahedron)."""
    faces = mesh.select_plane((0, 0, z0), (0, 0, 1))
    F = mesh.bfaces[faces]
    T = mesh.tet_edges[mesh.bface_tet[faces]]                # (K, 6) global edges
    tets = mesh.tets[mesh.bface_tet[faces]]                   # (K, 4) sorted nodes
    P = mesh.nodes[tets]
    D = P[:, 1:] - P[:, :1]
    g = np.empty_like(P)
    g[:, 1:] = np.transpose(np.linalg.inv(D), (0, 2, 1))
    g[:, 0] = -g[:, 1:].sum(axis=1)
    xe = x[T]                                                 # (K, 6)
    Etet = np.zeros((len(F), 4, 3), complex)                  # E at the 4 tet nodes
    for e, (i, j) in enumerate(TET_EDGES):
        Etet[:, i] += xe[:, e, None] * g[:, j]                # at node i: N_ij = grad lambda_j
        Etet[:, j] -= xe[:, e, None] * g[:, i]                # at node j: N_ij = -grad lambda_i
    gn = np.unique(F)
    loc = np.full(len(mesh.nodes), -1)
    loc[gn] = np.arange(len(gn))
    acc = np.zeros((len(gn), 3), complex)
    cnt = np.zeros(len(gn))
    for k in range(4):
        on = np.isin(tets[:, k], gn) & np.any(F == tets[:, k, None], axis=1)
        idx = loc[tets[on, k]]
        np.add.at(acc, idx, Etet[on, k])
        np.add.at(cnt, idx, 1)
    return loc[F], mesh.nodes[gn, :2], acc / cnt[:, None]


def in_box(xy, label):
    (x0, x1), (y0, y1) = ARM_BOX_MIL[label]
    X, Y = xy[:, 0] / MIL, xy[:, 1] / MIL
    return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)


# ---------------------------------------------------------------------------------------------
def _probe(args):
    """python -m sifem.combiner probe h1 h2 ... [layers=L] [solve=1]: sizes, LU fill, time, RSS."""
    layers, solve, hs, grade = None, True, [], None
    for a in args:
        if a.startswith("grade="):                     # grade=factor,r_in,r_out,min_angle
            f, ri, ro, ma = map(float, a.split("=")[1].split(","))
            grade = dict(factor=f, r_in=ri, r_out=ro, min_angle=ma)
            continue
        if a.startswith("layers="):
            v = a.split("=")[1]
            layers = None if v == "None" else int(v)
        elif a.startswith("solve="):
            solve = a.split("=")[1] == "1"
        else:
            hs.append(float(a) * 1e-3)
    for h in hs:
        t = time.perf_counter()
        pr = make_problem(h, layers=layers, grade=grade)
        tm = time.perf_counter() - t
        print(f"h={h*1e3:.3f} mm layers={layers} grade={grade}: {pr.mesh.summary()}; mesh {tm:.1f} s; "
              f"mean edge {pr.mesh.h_mean()*1e3:.3f} mm", flush=True)
        if solve:
            sol = pr.solve(20e9, keep_fields=False)
            st = sol.stats
            S = sol.S
            print(f"   unknowns {st['n_unknowns']}, nnz A {st['nnz_A']:.2e}, LU {st['nnz_LU']:.2e} "
                  f"(~{st['lu_MB']:.0f} MB), factor {st['t_factor']:.2f} s, solve {st['t_solve']:.2f} s, "
                  f"peak RSS {peak_rss_MB():.0f} MB", flush=True)
            print(f"   |S11| {abs(S[0,0]):.4f} |S12| {abs(S[0,1]):.4f} |S14| {abs(S[0,3]):.4f} "
                  f"|S13| {abs(S[0,2]):.4f}  dphi(S12,S14) {phase_diff_deg(S[0,1], S[0,3]):.2f} deg  "
                  f"unitarity {np.abs(S.conj().T @ S - np.eye(4)).max():.1e}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        _probe(sys.argv[2:])
