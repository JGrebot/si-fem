r"""Microstrip line in a closed box: 3D FEM against transmission-line models (milestone M4, checks 9-10).

Conventions: e^{+j w t} (a wave towards +z is exp(-gamma z), gamma = alpha + j beta), SI units, lossy
eps = eps' (1 - j tan d). No reused code; this module only assembles the verified pieces: ``mesh3d`` and
``fem3d`` (3D FEM, checks 6-8, 16), ``portmodes`` (2D modes, check 5), ``rlgc_static`` (static C, G, L,
checks 1-2), ``tline`` (telegrapher S-parameters, check 14), ``channel`` (eye diagrams, check 15).

1. What is compared, like for like
----------------------------------
One uniform microstrip, length l = 20 mm, FR-4-like substrate (eps_r = 4.4, tan d = 0.02, h = 0.5 mm,
constant in frequency), zero-thickness perfect (PEC) strip of width w = 0.91 mm, inside a closed PEC box:
ground y = 0, lid y = b = 2.5 mm, side walls x = -+a/2, a = 5 mm. Three descriptions of the SAME object:

  (A) 3D FEM (``fem3d``): curl-curl with Whitney elements, PEC strip sheet, PEC box, the complex eps in
      the substrate, waveports at z = 0 and z = l carrying the quasi-TEM mode computed on the port face.
  (B) static line model (M1): C, G, external L of the boxed cross-section from the 2D Laplace FEM
      (``rlgc_static``, box walls grounded: the same box), R = 0 because the conductors are PEC in (A),
      then the telegrapher equations (``tline.line_s``). Constant tan d makes the complex capacitance
      C - j G / w frequency independent, so G(f) = G(f_ref) f / f_ref exactly (no Djordjevic-Sarkar
      here: (A) uses a constant complex eps, and like for like means the same material law).
  (C) full-wave line model: gamma(f) = j beta(f) and Zc(f) of the quasi-TEM mode from ``portmodes`` on a
      fine graded 2D mesh of the same cross-section, then the same telegrapher equations with
      Z = gamma Zc, Y = gamma / Zc (so sqrt(ZY) = gamma, sqrt(Z/Y) = Zc).

(A) against (C) tests the 3D solver: for a uniform line the exact 3D field is the 2D mode travelling
along z, so (C) is the exact answer up to the 2D discretisation (made negligible by Richardson
extrapolation over two graded meshes). (B) against (C) is a property of the physics, not of a solver:
the dispersion of the quasi-TEM mode. A microstrip on an inhomogeneous substrate is not TEM: the field
has E_z, H_z of order k0 h, and beta^2 / k0^2 = eps_eff(f) climbs from the static C/C0 towards eps_r as
the field is pulled into the substrate. The relative change is of order kappa^2 = (k0 h)^2 (eps_r - 1)
(0.15 at 20 GHz for h = 0.5 mm): 7.6 % in eps_eff at 20 GHz here, i.e. 0.56 rad (32 degrees) of phase
over 20 mm. The same pull into the lossy substrate raises the dielectric attenuation: alpha = 7.52 Np/m
(full-wave) against G Z0 / 2 = 6.65 Np/m (static) at 20 GHz, 0.15 dB of |S21| over 20 mm. (B) cannot see
either; check 9 quantifies both (eps_eff / eps_eff(0) - 1 divided by kappa^2 is 0.82 at 1 GHz and 0.51 at
20 GHz: second order in k0 h at low frequency, saturating as eps_eff approaches eps_r).

2. Box size: no box mode, same box in 2D
----------------------------------------
A closed box is a waveguide: besides the quasi-TEM mode (no cut-off), it carries waveguide modes above
their cut-off. For a box of width a completely filled with eps_r the first cut-off is c / (2 a sqrt(eps_r)),
the worst case; the partly filled box is higher. The 2D mode solve of the actual cross-section (strip
included, lossless) gives the second mode at beta^2 / k0^2 = -0.97 at 20 GHz (evanescent, decay length
2.4 mm) and a cut-off near 27 GHz for a = 5 mm, b = 2.5 mm (a = 6 mm, b = 3 mm would cut off near 23 GHz,
too close). The walls are 4.1 h from the strip edges and the lid is 4 h above the substrate: the box
lowers Z0 by 2.6 % (50.1 against 51.4 Ohm in a 30 x 30 mm box) and eps_eff by 3.4 % (printed by
check 9). This is a shielded microstrip, representative of a line in a metal enclosure. Both line models use exactly
this box, so the comparison tests the 3D solver, not the box. w = 0.91 mm gives Z0 = 50.1 Ohm (static,
in the box).

3. Symmetry: half model with a magnetic wall
--------------------------------------------
The structure is symmetric in x -> -x and the quasi-TEM mode is even: E_y, E_z even, E_x odd. On x = 0,
E_x = 0, so E is tangential to the plane and H is normal to it: n x H = 0, a perfect magnetic (PMC) wall,
which in the weak form is the natural condition (``fem3d`` section 2). The half model x in [0, a/2]
halves the unknowns and computes exactly the full structure's even response (the only one a symmetric
excitation produces). Its port modes carry 1 W in the half, so S is unchanged; impedances get the PMC
multiplier 1/2 (``portmodes`` section 6: a PMC cut keeps V and halves I). The 2D line models use the
full cross-section, an independent mesh (also a test of the multiplier).

4. Mesh: an extruded, graded cross-section
------------------------------------------
The cross-section (half box) is meshed with triangles graded towards the strip edge, size h_edge + g d
at distance d from the edge and h_strip + g d from the strip, capped at h_max: the field of a thin strip
is singular at its edges (E ~ r^{-1/2}), and geometric grading recovers the O(h^2) convergence of
impedances. The triangles are extruded along z in n equal layers (dz = l / n) and each prism is split
into three tetrahedra (Gmsh). Why extrude: the two port faces get the same triangulation (the two port
modes are mirror images to round-off, so S11 = S22 and the mode normalisations cancel), and the mesh can
be fine across the edge singularity without being fine along z, where the field varies on the scale of
the wavelength (8.4 mm at 20 GHz). The tetrahedra near the edge are needles (dz / h_edge up to 50), which
Whitney elements tolerate: no angle exceeds 90 degrees (maximum-angle condition), as in ``mesh2d``.

Cost. Unknowns: about 7 per cross-section node per layer (in-plane, vertical and diagonal edges). The
domain is a chain of layers, so the sparse LU behaves like a block-tridiagonal factorisation: each layer
couples only to its neighbours, and its s ~ 7 N2 unknowns form a dense separator block. Fill ~ n s^2,
measured 50-60 n N2^2 entries (N2 nodes per cross-section, n layers): 8.3e7 entries for N2 = 206,
n = 40 (1.1e8 at one frequency where SuperLU pivoted off the diagonal more); 1.93e8 entries, peak RSS
3.8 GB and 245 s per frequency for the finest level (N2 = 258, n = 50). The 6 GB cap decides the level
list of check 9: halving the Zc error again would need N2 ~ 500, i.e. 4x the fill.

5. Ports, impedance definitions, reference impedances
-----------------------------------------------------
At a port the 3D field is (a + b) e_m, (a - b) h_m with the 1 W mode (e_m, h_m) and the incident and
reflected amplitudes a, b; ``fem3d`` returns S = b / a in this modal ("travelling-wave") reference. To
compare with a circuit model, the port needs a voltage and a current. The current is unambiguous: the
total longitudinal current on the strip, I = (a - b) I_m, with I_m from Ampere's law averaged over loops
around the strip (``PortMode.current_weighted``, O(h^2)). It is the current of the telegrapher equations.
The voltage of a non-TEM mode is not unique (the line integral of E from strip to ground depends on the
path), so we define it from the power, V_m = Zc I_m with

    Z_pi = 2 P / |I_m|^2      (power-current definition; P the complex power of the mode),

which makes V_m I_m^* / 2 = P (Marks and Williams, 1992). Z_pi is our definition everywhere (3D ports and
the full-wave line model (C)) because it uses only the unique current and the power. The alternative
Z_pv = |V|^2 / (2 P^*) with V the line integral strip -> ground depends on where the line is: at 20 GHz
Z_pv = 58.4 Ohm on the centre line and 57.9 Ohm at x = w/4 against Z_pi = 51.1 Ohm (and Z0 = 50.1 Ohm
static). At low frequency all definitions tend to the static Z0 (equal to 1e-3 at 1 GHz). Check 9 prints
what the choice changes.

From modal S to a 50 Ohm reference. With V = V_m (a + b) and I = I_m (a - b) at each port (current into
the device), the impedance matrix is

    Z = diag(V_m) (1 + S)(1 - S)^{-1} diag(I_m)^{-1},

and S_50 = (Z - 50)(Z + 50)^{-1}. For a real reference power waves and pseudo-waves coincide, so S_50 is
a standard power-wave S-matrix (Touchstone, eye diagram). The line models give S_50 directly from their
chain matrices (``tline.line_s``). For a lossy line Zc is complex (Im Zc / Re Zc ~ tan d_eff / 2 ~ 1 %),
and the modal S is a pseudo-wave S referenced to the complex Zc; we never apply power-wave
renormalisation formulas to a complex reference (``sparams.renormalize`` would mean Kurokawa waves, a
different definition).

Sign and phase conventions. The integration line runs from the strip to the ground at x = w/4 at both
ports (V = phi_strip - phi_ground > 0, real by the phase normalisation), so I_m > 0 is the current into
the device (towards +z of each port's frame). S21 of the 3D model is compared with the line model as a
complex number: a time-convention error (conj S) would fail by O(1) (PLAN.md note on phase checks).

6. Expected errors of (A) against (C)
------------------------------------
* Cross-section error: the port mode on the coarse 3D port mesh has its own O(h^2) error in Zc (the edge
  singularity: 3.0, 1.5, 1.2 % on the three levels of check 9) and a much smaller one in beta; this enters S_50 through
  the mismatch with 50 Ohm, |dS11| ~ |dZc| / Zc.
* Propagation error: the discrete 3D wave travels with a slightly different gamma than the 2D port mode
  (dispersion of the z-discretisation, O((beta dz)^2), and the different in-plane discretisation of the
  3D elements); the phase error grows with the electrical length beta l (15.6 rad at 20 GHz): pollution.
  It also produces a small spurious reflection at each port.
* |S21| in dB is insensitive to both: it is set by alpha l (1.3 dB at 20 GHz) and alpha follows the
  filling factor, which the coarse meshes already capture to ~0.2 %.

7. Passivity with lossy ports (check 10)
----------------------------------------
With tan d > 0 the port modes are lossy: N = int (e_m x h_m).z dA is complex, the modes are not power
orthogonal, and the modal S is a pseudo-wave S-matrix for which sigma_max <= 1 is not a theorem. We test
passivity on S_50 (real reference, power waves): sigma_max(S_50) <= 1 means that no combination of
incident waves gets out more power than it put in, which holds for a passive circuit with the V, I
defined above. As control, the lossless case (tan d = 0: real modes, real Zc) must give a unitary S
both in the modal and in the 50 Ohm reference (renormalisation between real references preserves
unitarity) to round-off. Reciprocity S = S^T holds for both on every mesh (``fem3d`` section 6;
identical ports, so N_1 = N_2).

8. Conductor loss (reported, not in check 9)
--------------------------------------------
(A) has PEC conductors, so (B) and (C) have R = 0. What copper would add is estimated from the
eddy-current table of check 4 (w = 1 mm, t = 35 um copper strip and ground, the closest computed
geometry): the extra attenuation R(f) / (2 Re Zc) and the internal inductance w L_int ~ R (skin regime
above 1 GHz). Mixing it into check 9 would compare unlike models.
"""
from dataclasses import dataclass

import numpy as np
from scipy.constants import c as C0, epsilon_0 as EPS0, mu_0 as MU0

from sifem import mesh2d, portmodes, rlgc_static, tline


# ---------------------------------------------------------------------------------------------
# geometry
@dataclass
class Geometry:
    """Shielded microstrip: PEC box [-a/2, a/2] x [0, b] (ground y = 0, lid y = b, side walls
    x = +-a/2), substrate 0 < y < h_sub (eps_r (1 - j tan_d)), zero-thickness PEC strip of width w at
    y = h_sub centred on x = 0, length ``length`` along z (ports at z = 0 and z = length)."""
    w: float = 0.91e-3
    h_sub: float = 0.5e-3
    eps_r: float = 4.4
    tan_d: float = 0.02
    a: float = 5.0e-3
    b: float = 2.5e-3
    length: float = 20e-3

    @property
    def eps_c(self):
        return self.eps_r * (1 - 1j * self.tan_d)

    def lossless(self):
        return Geometry(self.w, self.h_sub, self.eps_r, 0.0, self.a, self.b, self.length)


# ---------------------------------------------------------------------------------------------
# 2D: static RLGC (grounded box, same cross-section) and full-wave port modes
def cross_section(g, refine=1.0, **kw):
    """Graded 2D mesh of the full cross-section (``mesh2d.microstrip``, box (a, b) centred on x = 0)."""
    return mesh2d.microstrip(g.w, g.h_sub, box=(g.a, g.b), refine=refine, **kw)


def static_rlgc(g, refine=1.0, f_ref=1e9):
    """Quasi-static C, G(f_ref), external L, C0 of the boxed cross-section (box walls grounded)."""
    mesh = cross_section(g, refine)
    tan = {"substrate": g.tan_d} if g.tan_d else {}
    st = rlgc_static.rlgc_static(mesh, {"air": 1.0, "substrate": g.eps_r}, ["strip1"],
                                 ["ground", "walls"], f_ref, tan_d=tan)
    return st, mesh


def static_zy(f, C, G_ref, L, f_ref, R=0.0, L_int=0.0):
    """Z = R + j w (L + L_int), Y = G_ref f / f_ref + j w C, as (F, 1, 1) arrays. Constant tan d:
    the complex capacitance C - j G/w does not depend on f, so G grows linearly with f."""
    f = np.atleast_1d(np.asarray(f, float))
    w = 2 * np.pi * f
    Z = np.asarray(R, float) + 1j * w * (L + np.asarray(L_int, float))
    Y = G_ref * f / f_ref + 1j * w * C
    return (np.broadcast_to(Z, f.shape).astype(complex)[:, None, None],
            Y.astype(complex)[:, None, None])


def fullwave_zy(gamma, Zc):
    """Line model from a propagation constant and a characteristic impedance: Z = gamma Zc,
    Y = gamma / Zc (so that sqrt(ZY) = gamma and sqrt(Z/Y) = Zc), as (F, 1, 1) arrays."""
    gamma, Zc = np.asarray(gamma, complex), np.asarray(Zc, complex)
    return (gamma * Zc)[:, None, None], (gamma / Zc)[:, None, None]


def port_mesh_2d(g, refine=1.0, eps=None):
    """PortMesh of the full cross-section (strip edges PEC), eps per triangle (complex)."""
    mesh = cross_section(g, refine)
    eps = g.eps_c if eps is None else eps
    sub = mesh.regions["substrate"]
    eps_t = np.where(mesh.region == sub, eps, 1.0 + 0j)
    tol = 1e-9 * max(g.a, g.b)
    strip = [((-g.w / 2, g.h_sub), (g.w / 2, g.h_sub))]
    pm = portmodes.PortMesh(mesh.nodes, mesh.tris, eps_r=eps_t, pec=strip)
    return pm, mesh


def strip_weight(pm, g, to_global=None):
    """Nodal weight for ``current_weighted``: 1 on the strip nodes (PEC nodes with y = h_sub and
    |x| <= w/2 in global coordinates), 0 elsewhere. to_global: local (K, 2) -> global (x, y)."""
    tol = 1e-6 * g.h_sub

    def on_strip(p):
        q = p if to_global is None else to_global(p)
        return (np.abs(q[:, 1] - g.h_sub) < tol) & (np.abs(q[:, 0]) <= g.w / 2 + tol)
    return pm.conductor_weight(on_strip)


def mode_impedances(mode, weight, vlines, multiplier=1.0):
    """Z_pi (strip current), and Z_pv for each voltage line in ``vlines`` (dict name -> line)."""
    out = {"Z_pi": mode.impedances(iweight=weight, multiplier=multiplier)["Z_pi"]}
    for name, line in vlines.items():
        out[f"Z_pv_{name}"] = mode.impedances(vline=line, multiplier=multiplier)["Z_pv"]
    out["I"] = mode.current_weighted(weight)
    return out


def fullwave_line(g, freqs, refine=1.0, n_modes=1):
    """Quasi-TEM mode of the full cross-section by ``portmodes`` at each frequency: beta (complex,
    Im <= 0), Z_pi, Z_pv on lines ground -> strip at x = 0 and x = w/4, and (n_modes > 1) the beta of
    the next modes (box modes). Returns a dict of arrays and the port mesh."""
    pm, mesh = port_mesh_2d(g, refine)
    wgt = strip_weight(pm, g)
    lines = {"x0": ((0.0, g.h_sub), (0.0, 0.0)), "xw4": ((g.w / 4, g.h_sub), (g.w / 4, 0.0))}
    out = {k: [] for k in ("beta", "Z_pi", "Z_pv_x0", "Z_pv_xw4", "beta_higher")}
    for f in freqs:
        ms = portmodes.solve_modes(pm, f, n_modes=n_modes, vline=lines["x0"])
        Z = mode_impedances(ms[0], wgt, lines)
        out["beta"].append(ms[0].beta)
        for k in ("Z_pi", "Z_pv_x0", "Z_pv_xw4"):
            out[k].append(Z[k])
        out["beta_higher"].append([m.beta for m in ms[1:]])
    res = {k: np.array(v) for k, v in out.items()}
    res["n_nodes"] = len(mesh.nodes)
    return res, pm


# ---------------------------------------------------------------------------------------------
# 3D: extruded half model
def mesh3d_half(g, h_max, n_layers, h_edge=None, grade=0.3, h_strip=None, verbose=False):
    """Tetrahedral mesh of the half box x in [0, a/2] (symmetry plane x = 0), y in [0, b],
    z in [0, length]: a graded triangle mesh of the cross-section (size h_edge + grade d near the strip
    edge, h_strip + grade d near the strip, capped at h_max) extruded in ``n_layers`` equal layers,
    each prism split into 3 tetrahedra by Gmsh. Regions "substrate", "air"; physical surface "strip"
    (the PEC sheet y = h_sub, 0 <= x <= w/2, all z). Lengths in m."""
    from sifem.mesh3d import generate
    hw, A, B, H = g.w / 2, g.a / 2, g.b, g.h_sub
    h_edge = h_edge or h_max / 10
    h_strip = h_strip or h_max / 3

    def build(gmsh):
        geo = gmsh.model.geo
        P = {k: geo.addPoint(x, y, 0) for k, (x, y) in
             dict(o=(0, 0), A=(A, 0), sl=(0, H), se=(hw, H), sr=(A, H), tl=(0, B), tr=(A, B)).items()}
        L = lambda p, q: geo.addLine(P[p], P[q])           # noqa: E731
        bot, rs, strip, gap, ls = L("o", "A"), L("A", "sr"), L("sl", "se"), L("se", "sr"), L("sl", "o")
        ru, top, lu = L("sr", "tr"), L("tr", "tl"), L("tl", "sl")
        s_sub = geo.addPlaneSurface([geo.addCurveLoop([bot, rs, -gap, -strip, ls])])
        s_air = geo.addPlaneSurface([geo.addCurveLoop([strip, gap, ru, top, lu])])
        ext = geo.extrude([(2, s_sub), (2, s_air)], 0, 0, g.length, numElements=[n_layers],
                          recombine=False)
        geo.synchronize()
        vols = [t for d, t in ext if d == 3]
        f = gmsh.model.mesh.field
        fp = f.add("Distance")
        f.setNumbers(fp, "PointsList", [P["se"]])
        fc = f.add("Distance")
        f.setNumbers(fc, "CurvesList", [strip])
        f.setNumber(fc, "Sampling", 200)
        m = f.add("MathEval")
        f.setString(m, "F", f"Min({h_max:.17g}, Min({h_edge:.17g} + {grade:.17g}*F{fp}, "
                            f"{h_strip:.17g} + {grade:.17g}*F{fc}))")
        f.setAsBackgroundMesh(m)
        for opt, val in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                         ("Mesh.Algorithm", 6), ("Mesh.MeshSizeMin", h_edge)):
            gmsh.option.setNumber(opt, val)
        # volume 0 comes from the substrate surface, volume 1 from the air surface
        gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [vols[0]]), "substrate")
        gmsh.model.setPhysicalName(3, gmsh.model.addPhysicalGroup(3, [vols[1]]), "air")
        tol = 1e-9
        sheet = gmsh.model.getEntitiesInBoundingBox(-tol, H - tol, -tol, hw + tol, H + tol,
                                                    g.length + tol, dim=2)
        if len(sheet) != 1:
            raise RuntimeError(f"strip surface not identified: {sheet}")
        gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, [sheet[0][1]]), "strip")
    m = generate(build, h_max, optimize=False, verbose=verbose)
    # sanity: substrate tets lie below y = h_sub
    yc = m.nodes[m.tets].mean(axis=1)[:, 1]
    sub = m.regions.index("substrate")
    if np.any((yc > H) == (m.tet_region == sub)):
        raise RuntimeError("region assignment of the extruded volumes is wrong")
    return m


def problem_half(m, g, eps=None):
    """fem3d.Problem of the half model: ports at z = 0 and z = length (integration lines strip ->
    ground at x = w/4, along -y at both ports, so V = phi_strip - phi_ground > 0), PMC on x = 0, strip sheet PEC, every other wall PEC.
    eps: substrate permittivity (default the lossy g.eps_c)."""
    from sifem.fem3d import Port, Problem
    eps = g.eps_c if eps is None else eps
    xv = g.w / 4
    ports = [Port(m.select_plane((0, 0, z), (0, 0, 1)), vline=((xv, g.h_sub, z), (xv, 0, z)),
                  label=str(k + 1), multiplier=0.5) for k, z in enumerate((0.0, g.length))]
    pmc = [m.select_plane((0, 0, 0), (1, 0, 0))]
    return Problem(m, ports, eps_r={"substrate": eps, "air": 1.0}, pmc=pmc, pec_surfaces=["strip"])


def port_vi(problem, sol, g):
    """Per port (list over ports): the mode's strip current I_m (A, towards +z of the port frame, i.e.
    into the device) and Z_pi, Z_pv (line at x = w/4), all for the FULL structure (the half model's
    mode carries 1 W; the full mode normalised to 1 W has fields / sqrt 2, current sqrt 2 I_half,
    hence impedances x 1/2, the PMC multiplier)."""
    out = []
    for geo, port, ms in zip(problem.geo, problem.ports, sol.modes):
        mode = ms[0]
        to_global = lambda p, geo=geo: np.c_[(geo.origin + np.outer(p[:, 0], geo.ex)  # noqa: E731
                                              + np.outer(p[:, 1], geo.ey))[:, :2]]
        wgt = strip_weight(mode.mesh, g, to_global)
        Ih = mode.current_weighted(wgt)
        Z = mode.impedances(iweight=wgt, multiplier=port.multiplier)
        out.append(dict(I=np.sqrt(2) * Ih, Z_pi=Z["Z_pi"], Z_pv=Z["Z_pv"], Z_vi=Z["Z_vi"],
                        beta=mode.beta, N=mode.cross_norm(), P=Z["P"]))
    return out


def modal_to_z(S, V, I):
    """Impedance matrix from modal (travelling-wave) S: V_port = V_m (a + b), I_port = I_m (a - b),
    so Z = diag(V) (1 + S)(1 - S)^{-1} diag(I)^{-1}. S (F, P, P); V, I (F, P)."""
    S = np.asarray(S, complex)
    E = np.eye(S.shape[-1])
    M = (E + S) @ np.linalg.inv(E - S)
    return np.asarray(V)[..., :, None] * M / np.asarray(I)[..., None, :]


def z_to_s(Z, z_ref=50.0):
    """S on a real reference impedance: S = (Z - z_ref)(Z + z_ref)^{-1} (power waves = pseudo-waves
    for a real reference)."""
    Z = np.asarray(Z, complex)
    E = np.eye(Z.shape[-1])
    return (Z - z_ref * E) @ np.linalg.inv(Z + z_ref * E)


def modal_to_ref(S, Zc, I=None, z_ref=50.0):
    """Modal S of the 3D ports -> S on z_ref, with the impedance definition V_m = Zc I_m.
    Zc (F, P) complex; I (F, P) the mode currents (only their ratio between ports matters; default
    equal). Returns S_ref (F, P, P)."""
    Zc = np.asarray(Zc, complex)
    I = np.ones_like(Zc) if I is None else np.asarray(I, complex)
    return z_to_s(modal_to_z(S, Zc * I, I), z_ref)


# ---------------------------------------------------------------------------------------------
# mesh levels of check 9 (section 4: the finest is set by the 6 GB memory cap)
LEVELS = [
    dict(h_max=0.5e-3, h_edge=0.05e-3, grade=0.3, h_strip=0.167e-3, n_layers=32),
    dict(h_max=0.5e-3, h_edge=0.02e-3, grade=0.3, h_strip=0.10e-3, n_layers=40),
    dict(h_max=0.5e-3, h_edge=0.012e-3, grade=0.3, h_strip=0.07e-3, n_layers=50),
]


def level_mesh(g, level):
    p = LEVELS[level] if isinstance(level, int) else level
    return mesh3d_half(g, p["h_max"], p["n_layers"], h_edge=p["h_edge"], grade=p["grade"],
                       h_strip=p["h_strip"])


def sweep_3d(g, level, freqs, eps=None, keep_fields=False, verbose=True):
    """3D sweep of the half model. Returns a dict: S (F, 2, 2) modal, Z_pi, Z_pv, I, beta (F, 2) per
    port (full-structure values, ``port_vi``), N (F, 2), stats (list), mesh summary, and the last
    Solution (fields if keep_fields)."""
    import time
    m = level_mesh(g, level)
    pr = problem_half(m, g, eps)
    out = {k: [] for k in ("S", "Z_pi", "Z_pv", "I", "beta", "N", "P", "stats")}
    sol = None
    for f in freqs:
        t = time.perf_counter()
        sol = pr.solve(f, keep_fields=keep_fields)
        vi = port_vi(pr, sol, g)
        out["S"].append(sol.S)
        for k in ("Z_pi", "Z_pv", "I", "beta", "N", "P"):
            out[k].append([v[k] for v in vi])
        out["stats"].append(sol.stats)
        if verbose:
            print(f"    f = {f / 1e9:5.2f} GHz  |S21| = {abs(sol.S[1, 0]):.6f}  Z_pi = {vi[0]['Z_pi']:.4f}"
                  f"  LU {sol.stats['nnz_LU']:.3e}  factor {sol.stats['t_factor']:.1f} s"
                  f"  ({time.perf_counter() - t:.1f} s)", flush=True)
    res = {k: (np.array(v) if k != "stats" else v) for k, v in out.items()}
    n2 = len(np.unique(m.bfaces[pr.ports[0].faces]))
    res.update(summary=m.summary(), n_edges=m.n_edges, N2=n2, last=sol, problem=pr)
    return res


def richardson(coarse, fine, ratio=2.0, order=2.0):
    """Extrapolated value and its correction (fine - coarse) / (ratio^order - 1)."""
    corr = (np.asarray(fine) - np.asarray(coarse)) / (ratio ** order - 1)
    return np.asarray(fine) + corr, corr


def to_db(x):
    return 20 * np.log10(np.abs(x))


# Copper loss of the closest computed cross-section (check 4: w = 1 mm, t = 35 um strip and ground,
# eddy-current FEM; out/m1_rlgc_microstrip.csv), R in Ohm/m at 1, 2, ..., 20 GHz.
R_EDDY_F = np.arange(1, 21) * 1e9
R_EDDY = np.array([8.8077, 12.4639, 15.2735, 17.6443, 19.7346, 21.6255, 23.3653, 24.9853, 26.5076,
                   27.9480, 29.3185, 30.6285, 31.8853, 33.0951, 34.2628, 35.3924, 36.4877, 37.5514,
                   38.5863, 39.5946])
