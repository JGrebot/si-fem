r"""README figure: the 3D solver's crossing frequency of the 20 GHz WR42 combiner converging into HFSS's tolerance band.

Run on the laptop (plotting only, no solver):
    python -I examples/plot_combiner_vs_hfss.py        # needs matplotlib
Writes figures/combiner_convergence.png.

Data (see RESULTS.md, checks 17 and 20):
- si-fem, first-order elements on uniform meshes (check 17's built-in 3D numbers) and on corner-graded meshes
  (check 12), same h.
- si-fem, second-order Nedelec elements, power-law corner grading, PEC walls: crossing frequency of |S12| = |S14| at
  h = 1.131, 0.8, 0.566, 0.4 mm, from check 20 (errors +8.989, +0.907, -0.041, -0.099 MHz against the check-17
  reference 19.8857413 GHz).
- HFSS tutorial (aluminium walls): 19.94 GHz; its adaptive stopping criterion Max Delta S = 0.005 corresponds to
  +-56.2 MHz on the crossing if one S entry moves by 0.005 and +-112.4 MHz in the worst case (check 17).
The wall model shifts the crossing by about -2.4 MHz (aluminium vs PEC, check 20.8), far below the band width; the
like-for-like aluminium comparison is in VERIFICATION.md.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures", "combiner_convergence.png")

F_REF_PEC = 19.8857413                      # GHz, check 17
H = [1.131, 0.8, 0.566, 0.4]                # mm
ERR_MHZ = [8.989, 0.907, -0.041, -0.099]    # check 20 (2nd order, power-law corner grading)
ERR_P1_GRADED = [38.563, 13.627, 17.355, 12.4]   # check 12 (1st order, corner-graded)
ERR_P1_UNIFORM = [82.835, 67.632, 60.398, 43.462]  # check 17's built-in 3D numbers (1st order, uniform)
F_HFSS, TOL1, TOL2 = 19.94, 0.0562, 0.1124  # GHz


def main():
    f = [F_REF_PEC + e / 1e3 for e in ERR_MHZ]
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=100)
    c_band, c_line = "#6a4ce2", "#257de0"
    ax.axhspan(F_HFSS - TOL2, F_HFSS + TOL2, color=c_band, alpha=0.12, lw=0,
               label="HFSS tolerance band, worst case (±112 MHz)")
    ax.axhspan(F_HFSS - TOL1, F_HFSS + TOL1, color=c_band, alpha=0.25, lw=0,
               label="HFSS tolerance band, one S entry (±56 MHz)")
    ax.axhline(F_HFSS, color=c_band, lw=2.2, label="HFSS tutorial: 19.94 GHz")
    for err, mk, col, lab in [(ERR_P1_UNIFORM, "o-", "#8c8c8c", "si-fem, 1st-order elements, uniform mesh"),
                              (ERR_P1_GRADED, "s-", "#f47230", "si-fem, 1st-order elements, corner-refined mesh")]:
        ax.plot(H, [F_REF_PEC + e / 1e3 for e in err], mk, color=col, lw=2.2, ms=9, label=lab, zorder=4)
    ax.plot(H, f, "D-", color=c_line, lw=2.6, ms=10, label="si-fem, 2nd-order elements, corner-refined mesh", zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(1.25, 0.36)
    ax.set_xticks(H)
    ax.set_xticklabels(["1.13", "0.8", "0.57", "0.4"])
    ax.minorticks_off()
    ax.set_ylim(19.80, 20.16)
    ax.set_xlabel("mesh size h (mm)   (finer →)")
    ax.set_ylabel("crossing frequency (GHz)")
    ax.set_title("Combiner: 3D solver convergence vs HFSS", loc="left", fontsize=18, pad=12)
    ax.grid(color="#e3e3e3", lw=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=11.5, frameon=False, ncol=1)
    fig.tight_layout()
    fig.savefig(FIG, dpi=100, facecolor="white")
    print("wrote", FIG, "; si-fem finest:", f"{f[-1]:.4f} GHz")


if __name__ == "__main__":
    main()
