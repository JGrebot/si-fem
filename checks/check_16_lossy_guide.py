r"""Check 16 (PLAN.md, M5): surface-impedance (Leontovich) walls, lossy WR42 guide.

Geometry: WR42 (a = 10.668 mm, b = 4.318 mm), length L = 40 mm (1.5 guide wavelengths at 18 GHz,
2.9 at 26 GHz), all four walls an imperfect conductor (copper sigma = 5.8e7 S/m, aluminium 3.8e7),
TE10 waveports at z = 0 and z = L (PEC port modes, fem3d section 9), 18-26 GHz, e^{+jwt}.

Reference 1: TE10 conductor attenuation by the power-loss method (derived here, as in Pozar,
Microwave Engineering, section on rectangular waveguide). TE10 fields (e^{-j beta z} omitted,
amplitude A, k = w/c, eta = sqrt(mu0/eps0)):

    H_z = A cos(pi x / a),  H_x = (j beta a / pi) A sin(pi x / a),  E_y = -(j k eta a / pi) A sin(pi x / a).

Power carried: P = (1/2) Re int E_y (-H_x^*) dA = k eta beta a^3 b |A|^2 / (4 pi^2).
Wall loss per unit length, (1/2) R_s oint |H_t|^2 dl over the perimeter:
  side walls x = 0, a  (H_t = H_z = +-A):            2 (R_s/2) b |A|^2                = R_s b |A|^2,
  broad walls y = 0, b (H_t = (H_x, H_z)):           2 (R_s/2) (a/2)(1 + beta^2 a^2/pi^2) |A|^2.
So P_l = R_s |A|^2 (b + a/2 + beta^2 a^3 / (2 pi^2)), and with dP/dz = -2 alpha P (power decays as
e^{-2 alpha z}):

    alpha_c = P_l / (2 P) = R_s (2 b pi^2 + pi^2 a + beta^2 a^3) / (k eta a^3 b beta)
            = R_s (2 b pi^2 + a^3 k^2) / (a^3 b beta k eta)       (beta^2 = k^2 - pi^2/a^2),

Pozar's formula; the script also checks it against the equivalent form
alpha_c = R_s / (eta b sqrt(1 - (f_c/f)^2)) (1 + (2b/a)(f_c/f)^2) used in the combiner note.
R_s = Re Z_s = sqrt(w mu0 / (2 sigma)).

Reference 2: the propagation-constant shift. First-order perturbation with a Leontovich wall gives
delta gamma = Z_s oint |H_t|^2 dl / (4 P) (the formula above with R_s replaced by Z_s), so with
Z_s = (1 + j) R_s: delta alpha = alpha_c AND delta beta = +alpha_c (the inductive surface reactance
acts like walls moved outwards by about delta/2: beta increases). Second-order terms are
O(alpha_c / beta) ~ 2e-4 relative: negligible.

How alpha is extracted (alpha L ~ 2e-3: small, so care is needed).
  (i)  from one solve, with the mismatch correction: |S21|^2 = (1 - |S11|^2) e^{-2 alpha L}
       (exact for a lossy matched line with a small reflection at the ends up to O(|S11|^2 alpha L)),
       alpha_1 = -ln(|S21|^2 / (1 - |S11|^2)) / (2 L). Without the PEC run this would be sensitive to
       the O(h^2) numerical reflection; with |S11| ~ 1e-3 the correction is ~1e-6, 0.05 % of 2 alpha L.
  (ii) independently, from two lengths at the finest h (separate meshes, L and L/2): the port ends
       (where the PEC port mode meets the lossy guide) cancel:
       alpha_2 = -ln(|S21(L)| / |S21(L/2)|) / (L/2).
  delta beta: phase of S21 of the lossy solve against the PEC solve ON THE SAME MESH (the O(h^2)
       dispersion error of beta, ~8e-3 rad over 30 mm in check 6, cancels; delta beta L ~ 2e-3 rad
       would otherwise drown in it): delta beta = -arg(S21_lossy / S21_PEC) / L.

Targets (fixed before the first run; never loosened):
  16.1  face mass matrix: x^T M x = A |E_t|^2 for constant tangential fields (exact)   < 1e-12 rel.
  16.2  Z_s -> 0 limit: walls with Z_s = (1 + j) 1e-6 Ohm reproduce the PEC S        < 1e-6 abs.
  16.3  purely reactive walls (Z_s = 0.05 j Ohm) are lossless: |S^H S - I|            < 1e-6
  16.4  discrete energy identity: 1 - sum |S_m1|^2 = Solution.wall_loss (both excitations, all f,
        all meshes, Cu and Al), max relative difference                                < 1e-6
  16.5  reciprocity of the lossy S: max |S - S^T|                                      < 1e-6
  16.6  passivity: max(sigma_max(S) - 1) <= 1e-6, and the loss is visible (1 - sum|S|^2 > 1e-4)
  16.7  alpha_1 vs alpha_c, copper: max_f rel. error at the finest mesh < 2 %, decreasing with h
  16.8  alpha_1 vs alpha_c, aluminium: same target
  16.9  alpha_2 (two lengths, finest h, copper) vs alpha_c: max_f rel. error             < 2 %
  16.10 delta beta vs alpha_c (copper, finest mesh): max_f rel. error                   < 3 %
  16.11 power-loss perturbation from the PEC field vs 1 - sum |S_m1|^2 of the lossy solve, copper,
        same (finest) mesh, both excitations: max rel. difference                      < 10 %
Justification of 2 %: the loss is a quadratic boundary quantity of the FE field; on these meshes
the O(h^2) phase error of check 6 is ~ (beta h)^2 / 24 ~ 1e-3 relative and H_t on the walls is
smooth (TE10), so ~1 % or better is expected at h = 0.5 mm; 2 % leaves room for the unstructured mesh
without being loose enough to hide a missing factor (sqrt 2, 2) or a sign. 3 % for delta beta: read
from a phase difference that also contains the port-end transition (PEC mode on a lossy guide).
10 % for the perturbation: first order in Z_s (error ~1e-4) but H from curl E is only piecewise
constant (O(h) pointwise) and is evaluated at the centroid of the wall tetrahedron, not on the wall.

Run: MEM=3000M sh tools/remote.sh python checks/check_16_lossy_guide.py
"""
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C0, mu_0 as MU0, epsilon_0 as EPS0

from sifem.fem3d import ImpedanceWall, Port, Problem, face_mass_matrices, surface_impedance, wall_faces
from sifem.mesh3d import box_guide
from sifem.sparams import absorbed_power, reciprocity_error, sigma_max, unitarity_error

RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 16.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"16.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def orders(h, err):
    return [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]


a, b, L = 10.668e-3, 4.318e-3, 40e-3
ETA0 = np.sqrt(MU0 / EPS0)
SIGMA = {"Cu": 5.8e7, "Al": 3.8e7}
freqs = np.linspace(18e9, 26e9, 5)
k0 = 2 * np.pi * freqs / C0
kc = np.pi / a
beta0 = np.sqrt(k0**2 - kc**2)


def alpha_c(f, sigma):
    k = 2 * np.pi * f / C0
    beta = np.sqrt(k**2 - kc**2)
    Rs = surface_impedance(f, sigma).real
    return Rs * (2 * b * np.pi**2 + a**3 * k**2) / (a**3 * b * beta * k * ETA0)


def alpha_c_note(f, sigma):
    fc = C0 / (2 * a)
    Rs = surface_impedance(f, sigma).real
    return Rs / (ETA0 * b * np.sqrt(1 - (fc / f) ** 2)) * (1 + 2 * b / a * (fc / f) ** 2)


ref = {m: alpha_c(freqs, s) for m, s in SIGMA.items()}
d = np.abs(ref["Cu"] / alpha_c_note(freqs, SIGMA["Cu"]) - 1).max()
print(f"  alpha_c (Pozar form) vs the note's form: max rel. difference {d:.1e}", flush=True)
assert d < 1e-12, "the two closed forms of alpha_c disagree"
print("  alpha_c Cu (Np/m): " + " ".join(f"{x:.5f}" for x in ref["Cu"])
      + " | Al: " + " ".join(f"{x:.5f}" for x in ref["Al"]), flush=True)


def ports(m, Lz):
    p1 = Port(m.select_plane((0, 0, 0), (0, 0, 1)), vline=((a / 2, 0, 0), (a / 2, b, 0)), label="1")
    p2 = Port(m.select_plane((0, 0, Lz), (0, 0, 1)), vline=((a / 2, 0, Lz), (a / 2, b, Lz)),
              label="2")
    return [p1, p2]


def run(m, Lz, wall=None, keep=True, freq_list=freqs):
    """S (F, 2, 2), wall loss (F, 2) [lossy] or perturbation inputs; list of Solutions if keep."""
    pp = ports(m, Lz)
    imp = []
    if wall is not None:
        imp = [ImpedanceWall(wall_faces(m, pp[0].faces, pp[1].faces), **wall)]
    pr = Problem(m, pp, impedance=imp)
    S, sols = [], []
    for f in freq_list:
        sol = pr.solve(f, keep_fields=keep)
        S.append(sol.S)
        sols.append(sol)
    return np.array(S), sols, pr


# ---- 16.1: face mass matrix, constant tangential fields ------------------------------------------
m0 = box_guide(a, b, 10e-3, 1.5e-3)
p0 = ports(m0, 10e-3)
wf = wall_faces(m0, p0[0].faces, p0[1].faces)
M, E, area = face_mass_matrices(m0, wf)
rng = np.random.default_rng(1)
err = 0.0
for _ in range(5):
    E0 = rng.standard_normal(3)
    X = m0.nodes[m0.edges[E]]                              # (K, 3, 2, 3): edge endpoints
    x = (X[:, :, 1] - X[:, :, 0]) @ E0                      # DOF = int E0 . dl
    F = m0.nodes[m0.bfaces[wf]]
    n = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    Et2 = (E0**2).sum() - (n @ E0) ** 2
    q = np.einsum("ka,kab,kb->k", x, M, x)
    err = max(err, np.abs(q - area * Et2).max() / (area * (E0**2).sum()).max())
check(1, "face mass x^T M x = A |E_t|^2 (constant fields)", f"{err:.3e}", 0, err, "<1e-12",
      err < 1e-12)

# ---- 16.2, 16.3: limits on a coarse mesh -------------------------------------------------------
mc = box_guide(a, b, L, 1.0e-3)
f3 = freqs[[0, 2, 4]]
S_pec, _, _ = run(mc, L, None, keep=False, freq_list=f3)
S_tiny, _, _ = run(mc, L, dict(Zs=(1 + 1j) * 1e-6, label="tiny"), keep=False, freq_list=f3)
e = np.abs(S_tiny - S_pec).max()
check(2, "Z_s=(1+j)1e-6 Ohm walls vs PEC: max|dS|", f"{e:.3e}", 0, e, "<1e-6", e < 1e-6)
S_reac, _, _ = run(mc, L, dict(Zs=0.05j, label="reactive"), keep=False, freq_list=f3)
e = unitarity_error(S_reac).max()
dph = -np.angle(S_reac[:, 1, 0] / S_pec[:, 1, 0])
print(f"      reactive walls (X_s = 0.05 Ohm): phase shift of S21 vs PEC = {dph.round(5)} rad "
      "(positive: beta increases, inductive wall)", flush=True)
check(3, "reactive walls Z_s = 0.05j: max|S^H S - I|", f"{e:.3e}", 0, e, "<1e-6", e < 1e-6)

# ---- convergence study -------------------------------------------------------------------------
hs = [1.0e-3, 0.8e-3, 0.63e-3, 0.5e-3]
rows, hm = [], []
ident, recip, passv, visible = 0.0, 0.0, -np.inf, np.inf
err_a = {"Cu": [], "Al": []}
err_pert = []
curves = {}
for h in hs:
    t0 = time.perf_counter()
    m = box_guide(a, b, L, h)
    hm.append(m.h_mean())
    S0, sol0, pr0 = run(m, L, None)
    wfm = wall_faces(m, pr0.ports[0].faces, pr0.ports[1].faces)
    row = dict(h=h, h_mean=hm[-1], n_edges=m.n_edges, n_tets=len(m.tets))
    for mat, sig in SIGMA.items():
        S1, sol1, _ = run(m, L, dict(sigma=sig, label=mat))
        Pabs = absorbed_power(S1)                           # (F, 2)
        Pw = np.array([s.wall_loss() for s in sol1])
        ident = max(ident, (np.abs(Pabs - Pw) / Pabs).max())
        recip = max(recip, reciprocity_error(S1).max())
        passv = max(passv, (sigma_max(S1) - 1).max())
        visible = min(visible, Pabs.min())
        a1 = -np.log(np.abs(S1[:, 1, 0]) ** 2 / (1 - np.abs(S1[:, 0, 0]) ** 2)) / (2 * L)
        a1b = -np.log(np.abs(S1[:, 0, 1]) ** 2 / (1 - np.abs(S1[:, 1, 1]) ** 2)) / (2 * L)
        rel = np.maximum(np.abs(a1 / ref[mat] - 1), np.abs(a1b / ref[mat] - 1))
        err_a[mat].append(rel.max())
        dS11 = np.abs(S1[:, 0, 0] - S0[:, 0, 0]).max()
        dbeta = -np.angle(S1[:, 1, 0] / S0[:, 1, 0]) / L
        row[mat] = dict(alpha1=a1.tolist(), rel_err=rel.tolist(), dbeta=dbeta.tolist(),
                        absorbed=Pabs[:, 0].tolist(), max_dS11_vs_pec=float(dS11))
        if mat == "Cu":
            Ppert = np.array([s.wall_loss_perturbation(wfm, surface_impedance(s.freq, sig).real)
                              for s in sol0])               # (F, 2)
            rp = (np.abs(Ppert / Pabs - 1)).max()
            err_pert.append(rp)
            row["Cu"]["perturbation"] = Ppert[:, 0].tolist()
            row["Cu"]["pert_rel_diff"] = float(rp)
            curves[h] = dict(a1=a1, dbeta=dbeta, Pabs=Pabs[:, 0], Ppert=Ppert[:, 0])
            S1_cu_fine, a1_cu_fine, dbeta_fine = S1, a1, dbeta
        print(f"  h={h*1e3:.2f} mm ({m.n_edges} edges) {mat}: alpha_1/alpha_c - 1 = "
              + " ".join(f"{x:+.2e}" for x in a1 / ref[mat] - 1)
              + f" | dbeta/alpha_c - 1 = " + " ".join(f"{x:+.2e}" for x in dbeta / ref[mat] - 1)
              + f" | max|S11_lossy - S11_pec| = {dS11:.1e}", flush=True)
    print(f"  h={h*1e3:.2f} mm Cu perturbation P_pert/P_abs - 1 = "
          + " ".join(f"{x:+.2e}" for x in curves[h]["Ppert"] / curves[h]["Pabs"] - 1)
          + f"  ({time.perf_counter() - t0:.0f} s, LU nnz {sol0[-1].stats['nnz_LU']:.2e})",
          flush=True)
    rows.append(row)
    del sol0, sol1

RESULTS["convergence"] = dict(rows=rows, freqs=freqs.tolist(), alpha_c={k: v.tolist() for k, v in ref.items()})
for mat in SIGMA:
    print(f"      observed orders of max rel. error of alpha_1 ({mat}): "
          + ", ".join(f"{x:.2f}" for x in orders(hm, err_a[mat])), flush=True)
print("      perturbation rel. difference per mesh: " + ", ".join(f"{x:.2e}" for x in err_pert),
      flush=True)

check(4, "energy identity 1-sum|S|^2 = wall_loss (max rel.)", f"{ident:.3e}", 0, ident, "<1e-6",
      ident < 1e-6)
check(5, "lossy max|S - S^T|", f"{recip:.3e}", 0, recip, "<1e-6", recip < 1e-6)
check(6, "passivity max(sigma_max-1); min absorbed", f"{passv:.3e}; {visible:.3e}", "<=0",
      max(passv, 0.0), "<=1e-6 and absorbed >1e-4", passv <= 1e-6 and visible > 1e-4)
dec = lambda e: all(e[i + 1] < e[i] for i in range(len(e) - 1))
for key, mat in ((7, "Cu"), (8, "Al")):
    e = err_a[mat]
    check(key, f"alpha_1 vs alpha_c {mat}, max_f rel. err (finest; decreasing with h)",
          f"{e[-1]:.3e} (levels {', '.join(f'{x:.2e}' for x in e)})", "Pozar", e[-1],
          "<2e-2 and decreasing", e[-1] < 2e-2 and dec(e))

# ---- 16.9: two lengths (finest h, copper) ----------------------------------------------------------
mh = box_guide(a, b, L / 2, hs[-1])
Sh, _, _ = run(mh, L / 2, dict(sigma=SIGMA["Cu"], label="Cu"), keep=False)
a2 = -np.log(np.abs(S1_cu_fine[:, 1, 0]) / np.abs(Sh[:, 1, 0])) / (L / 2)
e = np.abs(a2 / ref["Cu"] - 1).max()
print("      alpha_2/alpha_c - 1 = " + " ".join(f"{x:+.2e}" for x in a2 / ref["Cu"] - 1), flush=True)
RESULTS["alpha2_Cu"] = a2.tolist()
check(9, "alpha_2 (two lengths) vs alpha_c Cu, max_f rel. err", f"{e:.3e}", "Pozar", e, "<2e-2",
      e < 2e-2)

# ---- 16.10: delta beta ---------------------------------------------------------------------------
e = np.abs(dbeta_fine / ref["Cu"] - 1).max()
check(10, "delta beta vs alpha_c Cu (finest), max_f rel. err", f"{e:.3e}", "perturbation", e,
      "<3e-2", e < 3e-2)

# ---- 16.11: perturbation vs lossy solve ---------------------------------------------------------
e = err_pert[-1]
check(11, "power-loss perturbation (PEC field) vs 1-sum|S|^2 Cu (finest), max rel. diff",
      f"{e:.3e}", "lossy solve", e, "<1e-1", e < 1e-1)

# ---- figure ------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ff = np.linspace(18e9, 26e9, 200)
for mat, col in (("Cu", "C0"), ("Al", "C1")):
    ax[0].plot(ff / 1e9, alpha_c(ff, SIGMA[mat]), color=col, label=f"alpha_c closed form ({mat})")
    ax[0].plot(freqs / 1e9, rows[-1][mat]["alpha1"], "o", color=col, label=f"FEM alpha_1 ({mat})")
ax[0].plot(freqs / 1e9, a2, "x", color="C0", ms=9, label="FEM alpha_2, two lengths (Cu)")
ax[0].plot(freqs / 1e9, dbeta_fine, "s", mfc="none", color="C2", label="FEM delta beta (Cu)")
ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("Np/m (rad/m for delta beta)")
ax[0].set_title(f"WR42, L = {L*1e3:.0f} mm, finest mesh"), ax[0].legend(fontsize=8)
hh = np.array(hm) * 1e3
ax[1].loglog(hh, err_a["Cu"], "o-", label="alpha_1, Cu")
ax[1].loglog(hh, err_a["Al"], "s-", label="alpha_1, Al")
ax[1].loglog(hh, err_pert, "^-", label="perturbation vs lossy solve (Cu)")
ax[1].loglog(hh, err_a["Cu"][0] * (hh / hh[0]) ** 2, "k:", label="O(h^2)")
ax[1].axhline(2e-2, color="r", lw=0.8, ls="--", label="alpha target")
ax[1].set_xlabel("mean edge length (mm)"), ax[1].set_ylabel("max_f relative error"), ax[1].legend(fontsize=8)
c = curves[hs[-1]]
ax[2].plot(freqs / 1e9, 100 * c["Pabs"], "o-", label="1 - |S11|^2 - |S21|^2 (lossy solve)")
ax[2].plot(freqs / 1e9, 100 * c["Ppert"], "s--", label="power-loss method (PEC field)")
ax[2].set_xlabel("f (GHz)"), ax[2].set_ylabel("absorbed power (% of incident)")
ax[2].set_title("copper walls, finest mesh"), ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/m5_lossy_guide.png", dpi=150)

with open("out/check_16.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
sys.exit(1 if FAILED else 0)
