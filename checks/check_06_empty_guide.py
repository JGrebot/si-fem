"""Check 6 (PLAN.md): empty WR42 section in 3D, S21 = exp(-j beta L), S11 = 0, under refinement.

Geometry: WR42 (a = 10.668 mm, b = 4.318 mm), length L = 30 mm (1.6 guide wavelengths at 18 GHz,
2.6 at 26 GHz), PEC walls, TE10 waveports at z = 0 and z = L with integration lines along +y at
x = a/2 at both ends (same global direction, so both modes have the same global E_y sign).
Sweep: 18-26 GHz (the WR42 band; TE10 only, TE20 cut-off 28.1 GHz). Exact reference:
beta = sqrt(k0^2 - (pi/a)^2), S21 = S12 = exp(-j beta L), S11 = S22 = 0.

This is the test of the time convention: S21 is compared as a complex number with exp(-j beta L)
(e^{+jwt}); a solver returning conj(S) (port term written for e^{-jwt}) would still be unitary and
reciprocal (check 7) but would miss here by |exp(j beta L) - exp(-j beta L)| = O(1).

Error mechanism (fem3d docstring, section 7): the discrete guide's wavenumber has an O(h^2) dispersion
error, so the phase error of S21 is ~ beta L C (beta h)^2: it grows with frequency and length.

Sub-checks:
  06.1  max_f |S21 - exp(-j beta L)| at the finest mesh < 1e-2, decreasing with h (observed order
        printed, expected 2);
  06.2  max_f |S11| (and |S22|) at the finest mesh < 1e-2, decreasing with h;
  06.3  de-embedding helper: S21 shifted by d = (L/2, L/2) with the port-mode betas:
        |deembed(S)21 - S21 exp(j (beta_1 + beta_2) L/2)| < 1e-12 (consistency of the helper);
  06.4  Touchstone round trip (.s2p written by scikit-rf, read back): max difference < 1e-9.
Timing and memory of each solve versus the number of edges go to out/check_06.json.

Run: MEM=6000M sh tools/remote.sh python checks/check_06_empty_guide.py
"""
import json
import resource
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c as C0

from sifem.fem3d import Port, Problem
from sifem.mesh3d import box_guide
from sifem.sparams import deembed, read_touchstone, write_touchstone

RESULTS, FAILED = {}, []


def check(key, quantity, value, reference, error, target, ok):
    status = "PASS" if ok else "FAIL"
    print(f"CHECK 06.{key}  {quantity}  value={value}  reference={reference}  "
          f"error={error:.3e}  target={target}  {status}", flush=True)
    RESULTS[f"06.{key}"] = dict(quantity=quantity, value=str(value), reference=str(reference),
                                error=float(error), target=target, status=status)
    if not ok:
        FAILED.append(key)


def orders(h, err):
    return [float(np.log(err[i] / err[i + 1]) / np.log(h[i] / h[i + 1])) for i in range(len(h) - 1)]


a, b, L = 10.668e-3, 4.318e-3, 30e-3
freqs = np.linspace(18e9, 26e9, 5)
k0 = 2 * np.pi * freqs / C0
beta = np.sqrt(k0**2 - (np.pi / a) ** 2)
ref21 = np.exp(-1j * beta * L)

hs = [1.0e-3, 0.7e-3, 0.5e-3, 0.4e-3]
e21, e11, hm, rows, curves = [], [], [], [], []
for h in hs:
    m = box_guide(a, b, L, h)
    p1 = Port(m.select_plane((0, 0, 0), (0, 0, 1)), vline=((a / 2, 0, 0), (a / 2, b, 0)), label="1")
    p2 = Port(m.select_plane((0, 0, L), (0, 0, 1)), vline=((a / 2, 0, L), (a / 2, b, L)), label="2")
    pr = Problem(m, [p1, p2])
    S, B, last = pr.sweep(freqs)
    d21 = np.abs(S[:, 1, 0] - ref21)
    e21.append(max(d21.max(), np.abs(S[:, 0, 1] - ref21).max()))
    e11.append(max(np.abs(S[:, 0, 0]).max(), np.abs(S[:, 1, 1]).max()))
    hm.append(m.h_mean())
    st = last.stats
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    rows.append(dict(h=h, h_mean=hm[-1], n_tets=len(m.tets), n_edges=m.n_edges,
                     n_unknowns=st["n_unknowns"], nnz_A=st["nnz_A"], nnz_LU=st["nnz_LU"],
                     lu_MB=st["lu_MB"], t_assemble=st["t_assemble"], t_modes=st["t_modes"],
                     t_factor=st["t_factor"], t_solve=st["t_solve"], peak_rss_MB=rss,
                     err_S21=e21[-1], err_S11=e11[-1]))
    curves.append(d21)
    print(f"  h={h*1e3:.2f} mm (mean edge {hm[-1]*1e3:.3f} mm): {m.n_edges} edges, "
          f"{st['n_unknowns']} unknowns, LU nnz {st['nnz_LU']:.2e} (~{st['lu_MB']:.0f} MB), "
          f"factor {st['t_factor']:.1f} s, peak RSS {rss:.0f} MB | max|dS21|={e21[-1]:.3e} "
          f"max|S11|={e11[-1]:.3e}", flush=True)
    S_fine, B_fine = S, B
o21, o11 = orders(hm, e21), orders(hm, e11)
print("      observed orders |dS21|: " + ", ".join(f"{x:.2f}" for x in o21)
      + " ; |S11|: " + ", ".join(f"{x:.2f}" for x in o11), flush=True)
RESULTS["convergence"] = dict(rows=rows, orders_S21=o21, orders_S11=o11,
                              freqs=list(map(float, freqs)))
dec = lambda e: all(e[i + 1] < e[i] for i in range(len(e) - 1))
check(1, "max_f |S21-exp(-j beta L)| (finest; decreasing with h)", f"{e21[-1]:.3e}", 0, e21[-1],
      "<1e-2 and decreasing", e21[-1] < 1e-2 and dec(e21))
check(2, "max_f |S11|,|S22| (finest; decreasing with h)", f"{e11[-1]:.3e}", 0, e11[-1],
      "<1e-2 and decreasing", e11[-1] < 1e-2 and dec(e11))

# 3: de-embedding helper
Sd = deembed(S_fine, B_fine, [L / 2, L / 2])
# reference: S21 exp(j beta_1 L/2) exp(j beta_2 L/2); the two port faces have different 2D meshes,
# so beta_1 and beta_2 differ at the 1e-7 level (a first version used beta_1 twice: error 2.3e-6)
err = np.abs(Sd[:, 1, 0] - S_fine[:, 1, 0] * np.exp(0.5j * (B_fine[:, 0] + B_fine[:, 1]) * L)).max()
print(f"      port betas differ by max |beta_1/beta_2 - 1| = {np.abs(B_fine[:, 0] / B_fine[:, 1] - 1).max():.1e}",
      flush=True)
print(f"      de-embedded S21 (should be ~1): max|S21'-1| = {np.abs(Sd[:, 1, 0] - 1).max():.3e}",
      flush=True)
check(3, "deembed consistency", f"{err:.3e}", 0, err, "<1e-12", err < 1e-12)

# 4: Touchstone round trip
fn = write_touchstone("out/m3_empty_wr42", freqs, S_fine, z0=50.0,
                      comments="si-fem check 06: empty WR42 section, L = 30 mm. Power-wave S on 1 W "
                               "TE10 modes (modal reference); the 50 Ohm is nominal.")
f2, S2, _ = read_touchstone(fn)
err = max(np.abs(S2 - S_fine).max(), np.abs(f2 - freqs).max() / freqs.max())
check(4, f"Touchstone round trip ({fn})", f"{err:.3e}", 0, err, "<1e-9", err < 1e-9)

# figure
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for h, c in zip(hm, curves):
    ax[0].semilogy(freqs / 1e9, c, "o-", label=f"mean edge {h*1e3:.2f} mm")
ax[0].set_xlabel("f (GHz)"), ax[0].set_ylabel("|S21 - exp(-j beta L)|"), ax[0].legend()
ax[0].set_title("empty WR42, L = 30 mm")
hh = np.array(hm) * 1e3
ax[1].loglog(hh, e21, "o-", label="max |S21 - exact|")
ax[1].loglog(hh, e11, "s-", label="max |S11|")
ax[1].loglog(hh, e21[0] * (hh / hh[0]) ** 2, "k:", label="O(h^2)")
ax[1].axhline(1e-2, color="r", lw=0.8, ls="--", label="target")
ax[1].set_xlabel("mean edge length (mm)"), ax[1].set_ylabel("abs. error"), ax[1].legend()
fig.tight_layout()
fig.savefig("figures/m3_empty_guide.png", dpi=150)

with open("out/check_06.json", "w") as fh:
    json.dump(RESULTS, fh, indent=1)
sys.exit(1 if FAILED else 0)
