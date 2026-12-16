"""Check 10 (PLAN.md): passivity and reciprocity of the 3D microstrip S-matrix over 1-20 GHz.

Same object as check 9 (``sifem.microstrip3d``: 20 mm microstrip, eps_r 4.4, tan d 0.02, PEC strip and
box, half model with PMC at x = 0), 3D mesh level 0 of check 9. Passivity and reciprocity are properties
of the discrete system that hold on every mesh (fem3d section 6, microstrip3d section 7), so the coarse
level tests them as well as the finest; check 9 prints sigma_max and |S - S^T| of every level as INFO.

Lossy ports. With tan d > 0 the port modes are lossy (complex N, not power-orthogonal): the modal S is a
pseudo-wave S-matrix, for which sigma_max <= 1 is not a theorem. Passivity is therefore tested on
S_50 (real 50 Ohm reference, power waves, through the Z_pi definition V_m = Z_pi I_m). The physical
statement behind it is an exact discrete energy identity, derived here. Multiply the first block row of
the bordered system (fem3d section 3), A0 x + j w mu0 U c = 2 j w mu0 U a, by x^H:

    x^H A0 x = j w mu0 (x^H U)(2a - c).

The power entering through port p in the port model (E_t from the FEM trace, H_t = (2a_p - c_p) h_p, the
port boundary condition) is P_p = (1/2) Re[(2a_p - c_p)^* (u_p^H x)], with u_p^H x = int (E_t x h_p^*).z dA.
Taking imaginary parts, with A0 = sum_r (K_r - k0^2 eps_r T_r) and Im eps_sub = -eps' tan d:

    sum_p P_p = (w eps0 eps' tan d / 2) x^H T_sub x = (1/2) w eps0 eps'' int_sub |E|^2 dV  >= 0,

i.e. the power entering through the ports equals the power dissipated in the substrate, to round-off,
on every mesh. For lossless ports (u real, u^T x = N c, N = 2) P_p = |a_p|^2 - |b_p|^2 and the identity
becomes 1 - sum |S|^2 = loss; for lossy ports the modal |a|^2 - |b|^2 differs from P_p by a cross term of
order tan d |b| (printed as INFO).

Sub-checks (targets fixed before the first run):
  10.1  lossy, S_50: max over f of sigma_max(S_50) - 1                      <= 1e-6
  10.2  lossy: max |S - S^T|, modal and S_50                                < 1e-6
  10.3  lossy: energy identity |sum_p P_p - P_diel| / P_diel (both excitations, every f)   < 1e-6
  10.4  lossless (tan d = 0): max |S^H S - I|, modal and S_50               < 1e-6
  10.5  lossless: max sigma_max(S_50) - 1                                   <= 1e-6
  10.6  lossless: max |S - S^T|, modal and S_50                             < 1e-6
Output: out/check_10.json, figures/m4_3d_passivity.png.

Run: MEM=3000M sh tools/remote.sh python checks/check_10_passivity.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import epsilon_0 as EPS0, mu_0 as MU0

from sifem import microstrip3d as ms
from sifem.sparams import reciprocity_error, sigma_max, unitarity_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FAILED = {}, []
FREQS = np.arange(1, 21) * 1e9
LEVEL = 0


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 10.{key}  {quantity}  value={value}  reference={reference}  error={error:.3e}  "
          f"target={target}  {status}", flush=True)
    RESULTS[f"10.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def run(g, with_energy):
    m = ms.level_mesh(g, LEVEL)
    pr = ms.problem_half(m, g)
    nf = len(pr.free)
    S, S50, ident, modal_gap, loss = [], [], [], [], []
    for f in FREQS:
        sol = pr.solve(f, keep_fields=with_energy)
        vi = ms.port_vi(pr, sol, g)
        Zc = np.array([[v["Z_pi"] for v in vi]])
        I = np.array([[v["I"] for v in vi]])
        S.append(sol.S)
        S50.append(ms.modal_to_ref(sol.S[None], Zc, I)[0])
        if with_energy:
            w = 2 * np.pi * f
            _, rhs = pr.system(f, sol.modes)
            U = rhs[:nf] / (2j * w * MU0)                 # port vectors u_p on the free edges
            X = sol.x[pr.free]                            # (nf, 2): one column per excitation
            c = sol.S + np.eye(2)
            a = np.eye(2)
            uHx = U.conj().T @ X                          # [p, q] = u_p^H x_q
            P_port = 0.5 * np.real(np.conj(2 * a - c) * uHx).sum(axis=0)
            T = pr.KT["substrate"][1]
            eps2 = g.eps_r * g.tan_d
            P_diel = 0.5 * w * EPS0 * eps2 * np.real(np.einsum("eq,eq->q", sol.x.conj(), T @ sol.x))
            ident.append(np.abs(P_port - P_diel) / P_diel)
            modal_gap.append(np.abs((1 - (np.abs(sol.S) ** 2).sum(axis=0)) - P_diel))
            loss.append(P_diel)
    return dict(S=np.array(S), S50=np.array(S50), ident=np.array(ident), modal_gap=np.array(modal_gap),
                loss=np.array(loss), summary=m.summary())


t0 = time.time()
g = ms.Geometry()
print(f"lossy model, level {LEVEL}: {ms.LEVELS[LEVEL]}", flush=True)
lossy = run(g, True)
print(f"  {lossy['summary']}  ({time.time() - t0:.0f} s)", flush=True)
sm = sigma_max(lossy["S50"])
check(1, "lossy: max sigma_max(S_50) - 1", f"{sm.max() - 1:+.3e}", "<=0", max(sm.max() - 1, 0), "<=1e-6",
      sm.max() - 1 <= 1e-6)
rec = max(reciprocity_error(lossy["S"]).max(), reciprocity_error(lossy["S50"]).max())
check(2, "lossy: max |S - S^T| (modal and S_50)", f"{rec:.3e}", 0, rec, "<1e-6", rec < 1e-6)
idm = lossy["ident"].max()
check(3, "lossy: |sum_p P_port - P_diel| / P_diel", f"{idm:.3e}", 0, idm, "<1e-6", idm < 1e-6)
print(f"INFO  dielectric loss (1 W incident at port 1): {lossy['loss'][0, 0]:.4e} W at 1 GHz, "
      f"{lossy['loss'][-1, 0]:.4e} W at 20 GHz; modal 1 - sum|S|^2 differs from it by up to "
      f"{lossy['modal_gap'].max():.2e} W (lossy-port cross terms, pseudo-waves)", flush=True)
print(f"INFO  passivity margin 1 - sigma_max(S_50): min {1 - sm.max():.3e} (at {FREQS[np.argmax(sm)] / 1e9:g} GHz)",
      flush=True)

t1 = time.time()
gl = g.lossless()
print("lossless model (tan d = 0), same mesh", flush=True)
ll = run(gl, False)
print(f"  ({time.time() - t1:.0f} s)", flush=True)
un = max(unitarity_error(ll["S"]).max(), unitarity_error(ll["S50"]).max())
check(4, "lossless: max |S^H S - I| (modal and S_50)", f"{un:.3e}", 0, un, "<1e-6", un < 1e-6)
sml = sigma_max(ll["S50"]).max() - 1
check(5, "lossless: max sigma_max(S_50) - 1", f"{sml:+.3e}", "<=0", max(sml, 0), "<=1e-6", sml <= 1e-6)
recl = max(reciprocity_error(ll["S"]).max(), reciprocity_error(ll["S50"]).max())
check(6, "lossless: max |S - S^T| (modal and S_50)", f"{recl:.3e}", 0, recl, "<1e-6", recl < 1e-6)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
fd = FREQS / 1e9
ax[0].plot(fd, 1 - sm, "o-", label="lossy: 1 - sigma_max(S_50)")
ax[0].plot(fd, lossy["loss"][:, 0], "s--", mfc="none", label="dielectric loss (W per 1 W incident)")
ax[0].set(xlabel="f (GHz)", ylabel="", title="Passivity margin vs dissipated power")
ax[0].legend(fontsize=8)
ax[1].semilogy(fd, np.maximum(lossy["ident"].max(axis=1), 1e-17), "o-", label="lossy: energy identity (rel.)")
ax[1].semilogy(fd, np.maximum(unitarity_error(ll["S"]), 1e-17), "s-", label="lossless: |S^H S - I| modal")
ax[1].semilogy(fd, np.maximum(unitarity_error(ll["S50"]), 1e-17), "^-", label="lossless: |S^H S - I| 50 Ohm")
ax[1].semilogy(fd, np.maximum(reciprocity_error(lossy["S50"]), 1e-17), "v-", label="lossy: |S - S^T| 50 Ohm")
ax[1].axhline(1e-6, color="r", ls="--", lw=0.8, label="target")
ax[1].set(xlabel="f (GHz)", title="Round-off level identities")
ax[1].legend(fontsize=8)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "m4_3d_passivity.png", dpi=150)
plt.close(fig)

out = dict(results=RESULTS, freqs=FREQS.tolist(), level=LEVEL, sigma_max=sm.tolist(),
           identity=lossy["ident"].tolist(), loss=lossy["loss"].tolist(),
           lossless_unitarity=unitarity_error(ll["S"]).tolist(), seconds=time.time() - t0)
(ROOT / "out" / "check_10.json").write_text(json.dumps(out, indent=1))
sys.exit(1 if FAILED else 0)
