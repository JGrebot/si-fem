"""Chapter 9: data of checks 9 and 10 for pgfplots (light script: reads files, solves nothing).

Reads out/check_09.json (static RLGC of the boxed line, full-wave beta(f) and Z_pi(f), Z_pv(f) of the 2D quasi-TEM
mode), out/m4_microstrip_3d.s2p (3D FEM, finest level, 50 Ohm) and out/check_10.json. Rebuilds the two line models of
check 9 exactly as the check does (microstrip3d.static_zy / fullwave_zy formulas, then tline.line_s), and writes

  figures/data/ch09_check09.dat  f  dB3 dBB dBC  d3C dBC_  ph3C phBC  disp kap2 ratio  Zpi Zpv Z0
  figures/data/ch09_check10.dat  f  margin loss identity
  figures/data/ch09_check09_numbers.txt

Run (laptop): ~/miniconda3/envs/pysdevice/bin/python -I book/scripts/ch09_check09.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
import numpy as np  # noqa: E402
from scipy.constants import c as C_LIGHT  # noqa: E402

from ch09_common import OUT, Log, db, write_table  # noqa: E402
from sifem import tline  # noqa: E402

log = Log("ch09_check09_numbers.txt")
d = json.loads((OUT / "check_09.json").read_text())
f = np.array(d["freqs"])
g, st, fw = d["geometry"], d["static"], d["fullwave"]
L = g["length"]
w = 2 * np.pi * f

# (B) static line model: Z = j w L, Y = G_ref f/f_ref + j w C (constant tan d), R = 0 (PEC)
ZB = (1j * w * st["L"])[:, None, None]
YB = (st["G_ref"] * f / 1e9 + 1j * w * st["C"])[:, None, None]
SB = tline.line_s(ZB, YB, L, 50.0)
# (C) full-wave line model: Z = gamma Zc, Y = gamma / Zc with gamma = j beta
beta = np.array([complex(x) for x in fw["beta"]])
Zpi = np.array([complex(x) for x in fw["Z_pi"]])
Zpv = np.array([complex(x) for x in fw["Z_pv_x0"]])
gam = 1j * beta
SC = tline.line_s((gam * Zpi)[:, None, None], (gam / Zpi)[:, None, None], L, 50.0)
# (A) 3D FEM, finest level, from the Touchstone file
raw = np.loadtxt(OUT / "m4_microstrip_3d.s2p", comments=("!", "#"))
assert np.allclose(raw[:, 0], f)
S3 = np.empty((len(f), 2, 2), complex)
S3[:, 0, 0], S3[:, 1, 0] = raw[:, 1] + 1j * raw[:, 2], raw[:, 3] + 1j * raw[:, 4]
S3[:, 0, 1], S3[:, 1, 1] = raw[:, 5] + 1j * raw[:, 6], raw[:, 7] + 1j * raw[:, 8]

dB3, dBB, dBC = db(S3[:, 1, 0]), db(SB[:, 1, 0]), db(SC[:, 1, 0])
d3C, dBC_ = dB3 - dBC, dBB - dBC
ph3C = np.degrees(np.angle(S3[:, 1, 0] / SC[:, 1, 0]))
phBC = np.degrees(np.angle(SB[:, 1, 0] / SC[:, 1, 0]))
eps0 = st["eps_eff"]
epsC = (beta ** 2).real / (w / C_LIGHT) ** 2
disp = epsC / eps0 - 1
kap2 = (w / C_LIGHT * g["h_sub"]) ** 2 * (g["eps_r"] - 1)

log(f"geometry: w = {g['w'] * 1e3} mm, h = {g['h_sub'] * 1e3} mm, box {g['a'] * 1e3} x {g['b'] * 1e3} mm, l = {L * 1e3} mm")
log(f"static (Richardson): Z0 = {st['Z0']:.3f} Ohm, eps_eff = {eps0:.4f}, C = {st['C'] * 1e12:.2f} pF/m, "
    f"L = {st['L'] * 1e9:.2f} nH/m, G(1 GHz) = {st['G_ref'] * 1e3:.3f} mS/m")
log(f"max | |S21|_dB 3D - C | = {np.abs(d3C).max():.4f} dB (rebuilt; check 9.2 printed 0.0019)")
log(f"max | |S21|_dB 3D - B | = {np.abs(dB3 - dBB).max():.4f} dB (check 9.1 printed 0.1547)")
log(f"max | |S21|_dB B - C | = {np.abs(dBC_).max():.4f} dB; phase B - C at 20 GHz = {phBC[-1]:+.2f} deg")
log(f"|S21| at 20 GHz: 3D {dB3[-1]:.4f}, C {dBC[-1]:.4f}, B {dBB[-1]:.4f} dB")
for k in (0, 9, 19):
    log(f"f = {f[k] / 1e9:g} GHz: eps_eff = {epsC[k]:.4f}, eps_eff/eps_eff(0) - 1 = {disp[k]:+.4f}, kappa^2 = {kap2[k]:.4f}, "
        f"ratio = {disp[k] / kap2[k]:.3f}; Z_pi = {Zpi[k].real:.2f}{Zpi[k].imag:+.2f}j, Z_pv(x=0) = {Zpv[k].real:.2f} Ohm")
alphaB = tline.gamma_zc(ZB, YB)[0][:, 0].real
log(f"alpha at 20 GHz: static {alphaB[-1]:.3f} Np/m, full-wave {-beta[-1].imag:.3f} Np/m "
    f"(ratio {-beta[-1].imag / alphaB[-1]:.3f})")
log(f"phase of S21 over the line at 20 GHz: beta l = {beta[-1].real * L:.2f} rad; extra from dispersion "
    f"{(beta[-1].real - (-1j * tline.gamma_zc(ZB, YB)[0][-1, 0]).real) * L:.3f} rad")
log(f"max |S11| 3D = {np.abs(S3[:, 0, 0]).max():.4f} ({db(np.abs(S3[:, 0, 0]).max()):.1f} dB)")

rows = [(f[k] / 1e9, dB3[k], dBB[k], dBC[k], d3C[k], dBC_[k], ph3C[k], phBC[k], disp[k], kap2[k], disp[k] / kap2[k],
         Zpi[k].real, Zpv[k].real, st["Z0"]) for k in range(len(f))]
write_table("ch09_check09.dat", ["f", "dB3", "dBB", "dBC", "d3C", "dBC_", "ph3C", "phBC", "disp", "kap2", "ratio",
                                 "Zpi", "Zpv", "Z0"], rows)

c10 = json.loads((OUT / "check_10.json").read_text())
f10 = np.array(c10["freqs"])
smax = np.array(c10["sigma_max"], float)
loss = np.array(c10["loss"], float)
ident = np.array(c10["identity"], float)
smax, loss, ident = (np.max(np.atleast_2d(x.T).T.reshape(len(f10), -1), axis=1) for x in (smax, loss, ident))
log(f"check 10: 1 - sigma_max(S_50) from {1 - smax.max():.2e} ({f10[np.argmax(smax)] / 1e9:g} GHz) to "
    f"{1 - smax.min():.3f}; dissipated power per incident watt {loss.min():.3f} to {loss.max():.3f}; identity max {ident.max():.2e}")
write_table("ch09_check10.dat", ["f", "margin", "loss", "identity"],
            [(f10[k] / 1e9, 1 - smax[k], loss[k], ident[k]) for k in range(len(f10))])
log.save()
