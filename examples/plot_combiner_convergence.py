r"""Combiner convergence figures, aluminium walls (as HFSS): crossing frequency of the 20 GHz WR42 combiner vs mesh.

Run on the laptop (light plotting script, no solver):
    ~/miniconda3/envs/pysdevice/bin/python -I examples/plot_combiner_convergence.py
Reads:  out/combiner_al_convergence.json (written by examples/combiner_aluminium_convergence.py, collect stage).
Writes: figures/combiner_convergence_al.png (minimal: si-fem 2nd order, absolute crossing frequency in GHz, HFSS
        19.94 GHz as a band with its one-entry and worst-case tolerance) and
        figures/combiner_convergence_vs_reference.png (the three sequences, error vs the aluminium 2D reference,
        symlog axis; for VERIFICATION.md). The README figure figures/combiner_convergence.png is NOT written here.

What is plotted
===============
The quantity is the frequency f_c where abs(S12) = abs(S14) (the 3 dB crossing of the hybrid). One wall model
throughout: aluminium walls (sigma = 3.8e7 S/m on the bottom and side faces, PEC mid-height symmetry plane on top),
the set-up of the HFSS tutorial, so that HFSS sits in the same frame as our curves. The y-axis is the error
f_c - 19.8833256 GHz against the aluminium 2D reference of check 17 (independent 2D H-plane solver, exact reduction
of this z-invariant problem, uncertainty < 1 kHz, i.e. "exact" at the scale of the plot).

- 1st order (Nedelec degree 1), uniform meshes; 1st order, corner-graded meshes (combiner.GRADE, as check 12);
  2nd order (Nedelec degree 2), power-law corner grading (combiner.GRADE_P2, one z-layer, as check 20);
  h = 1.131, 0.8, 0.566, 0.4 mm.
- HFSS tutorial (19.94 GHz). HFSS stops its adaptive refinement at Max Delta S = 0.005; check 17 converts that to a
  frequency tolerance on the crossing through the slope of abs(S12) - abs(S14): +-56 MHz if one S entry moves by
  0.005, +-112 MHz if both move (worst case). The bar shows both.

The y-axis is symmetric-logarithmic (linear within +-0.1 MHz, logarithmic outside) because the errors span three
decades and the second-order sequence changes sign.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "out", "combiner_al_convergence.json")
FIG = os.path.join(ROOT, "figures", "combiner_convergence_al.png")                 # one curve, absolute GHz vs HFSS
FIG_REF = os.path.join(ROOT, "figures", "combiner_convergence_vs_reference.png")   # VERIFICATION.md: error vs 2D ref


def data():
    with open(DATA) as fh:
        d = json.load(fh)
    seq = {k: ([L["h_mm"] for L in v["levels"]], [L["err_al_MHz"] for L in v["levels"]])
           for k, v in d["sequences"].items()}
    hf = d["hfss"]
    hfss = (d["hfss_err_vs_al_ref_MHz"], hf["df_one_entry"], hf["df_both"])
    return d["reference"]["al"]["f_cross"], seq, hfss


def khz(v):
    return f"{v * 1e3:+.0f} kHz".replace("-", "−")


def plot_vs_reference(f_al, seq, hfss):
    uni, gr1, gr2 = (seq.get(k, ([], [])) for k in ("p1_uniform", "p1_graded", "p2_graded"))
    print(f"aluminium reference {f_al / 1e9:.7f} GHz")
    for name, (h, e) in [("1st order uniform", uni), ("1st order corner-refined", gr1), ("2nd order corner-refined", gr2)]:
        print(f"{name:26s} " + "  ".join(f"h={a:.3f}: {b:+.3f}" for a, b in zip(h, e)) + "  MHz")
    print(f"HFSS {hfss[0]:+.1f} MHz, tolerance +-{hfss[1]:.1f} (one entry) / +-{hfss[2]:.1f} (worst) MHz")

    ink, ink2, grid = "#191919", "#666666", "#e3e3e3"
    c_uni, c_gr1, c_gr2, c_hfss = "#8c8c8c", "#f47230", "#257de0", "#6a4ce2"

    plt.rcParams.update({"font.size": 15, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=100)

    ax.axhline(0, color=ink, lw=1.6, zorder=2)
    ax.text(1.27, -0.012, "2D reference, aluminium walls (converged to < 1 kHz)", color=ink, fontsize=12, ha="left",
            va="top")

    style = dict(lw=2.4, ms=9, zorder=4)
    ax.plot(*uni, "o-", color=c_uni, label="1st order, uniform mesh", **style)
    ax.plot(*gr1, "s-", color=c_gr1, label="1st order, corner-refined", **style)
    ax.plot(*gr2, "D-", color=c_gr2, label="2nd order, corner-refined", **style)

    # HFSS in the same frame, in its own column right of the mesh axis.
    x_h = 0.27
    e0, t1, t2 = hfss
    ax.axvline(0.33, color=grid, lw=1.2, zorder=1)
    ax.errorbar([x_h], [e0], yerr=[[t2], [t2]], fmt="none", ecolor=c_hfss, alpha=0.35, elinewidth=9, capsize=0,
                zorder=3)
    ax.errorbar([x_h], [e0], yerr=[[t1], [t1]], fmt="o", color=c_hfss, ecolor=c_hfss, elinewidth=2.4, capsize=7,
                capthick=2.4, ms=10, zorder=5, label="HFSS tutorial")
    ax.text(x_h, -260, "HFSS\ntutorial", color=ink, ha="center", va="top", fontsize=13)

    # Annotate the finest second-order point.
    ax.annotate(khz(gr2[1][-1]), xy=(gr2[0][-1], gr2[1][-1]), xytext=(0.37, -4), fontsize=13, color=c_gr2,
                ha="center", arrowprops=dict(arrowstyle="-", color=c_gr2, lw=1.2))

    ax.set_xscale("log")
    ax.set_xlim(1.3, 0.235)
    ax.xaxis.set_major_locator(FixedLocator([1.131, 0.8, 0.566, 0.4]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["1.13", "0.8", "0.57", "0.4"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("mesh size h (mm)   (finer →)")

    ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
    ax.set_ylim(-200, 250)
    ticks = [-100, -10, -1, 0, 1, 10, 100]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("crossing-frequency error (MHz)")
    ax.grid(axis="y", color=grid, lw=1, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    h_one = plt.Line2D([], [], color=c_hfss, lw=2.4, marker="o", ms=9)
    h_worst = plt.Rectangle((0, 0), 1, 1, color=c_hfss, alpha=0.35, lw=0)
    hs, ls = ax.get_legend_handles_labels()
    hs = hs[:3] + [h_one, h_worst]
    ls = ls[:3] + ["HFSS tutorial ± its tolerance, one S entry", "HFSS ± its tolerance, worst case"]
    ax.legend(hs, ls, loc="lower left", fontsize=12.5, frameon=False, handlelength=1.8,
              title="aluminium walls, as HFSS", title_fontsize=12.5, alignment="left")

    ax.set_title("Combiner: 3 dB crossing frequency vs mesh (aluminium walls, as HFSS)", fontsize=17, color=ink,
                 loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_REF, dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", FIG_REF)


def plot_absolute(gr2, hfss):
    """README figure (minimal): si-fem 2nd order, aluminium walls, crossing frequency (GHz) vs h; HFSS as a band."""
    f_h, t1, t2 = hfss
    ink, ink2, grid = "#191919", "#666666", "#e3e3e3"
    c_gr2, c_hfss = "#257de0", "#6a4ce2"
    plt.rcParams.update({"font.size": 17, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=100)

    ax.axhspan(f_h - t2, f_h + t2, color=c_hfss, alpha=0.13, lw=0, zorder=1)
    ax.axhspan(f_h - t1, f_h + t1, color=c_hfss, alpha=0.25, lw=0, zorder=1)
    ax.axhline(f_h, color=c_hfss, lw=2.2, zorder=2)
    ax.plot(*gr2, "D-", color=c_gr2, lw=2.8, ms=11, zorder=4, label="si-fem, 2nd order (aluminium walls, as HFSS)")

    ax.set_xscale("log")
    ax.set_xlim(1.25, 0.37)
    ax.xaxis.set_major_locator(FixedLocator([1.131, 0.8, 0.566, 0.4]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["1.13", "0.8", "0.57", "0.4"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("mesh size h (mm)   (finer \u2192)")
    ax.set_ylim(19.80, 20.08)
    ax.yaxis.set_major_locator(FixedLocator([19.80, 19.85, 19.90, 19.95, 20.00, 20.05]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_ylabel("crossing frequency (GHz)")
    ax.grid(axis="y", color=grid, lw=1, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    hs, ls = ax.get_legend_handles_labels()
    hs += [plt.Line2D([], [], color=c_hfss, lw=2.2),
           plt.Rectangle((0, 0), 1, 1, color=c_hfss, alpha=0.25, lw=0),
           plt.Rectangle((0, 0), 1, 1, color=c_hfss, alpha=0.13, lw=0)]
    ls += ["HFSS tutorial, 19.94 GHz",
           f"HFSS tolerance (Max \u0394S = 0.005), one S entry: \u00b1{t1 * 1e3:.0f} MHz",
           f"HFSS tolerance, worst case: \u00b1{t2 * 1e3:.0f} MHz"]
    ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.45, -0.17), fontsize=14, frameon=False,
              handlelength=1.8, ncol=1)
    ax.set_title("Combiner: convergence of the 3D solver vs HFSS", fontsize=19, color=ink, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(FIG, dpi=100, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("wrote", FIG)


def main():
    f_al, seq, hfss = data()
    with open(DATA) as fh:
        d = json.load(fh)
    seq_abs = {k: ([L["h_mm"] for L in v["levels"]], [L["f_cross_al"] / 1e9 for L in v["levels"]])
               for k, v in d["sequences"].items()}
    hf = d["hfss"]
    plot_absolute(seq_abs["p2_graded"], (hf["values"]["f_cross"] / 1e9, hf["df_one_entry"] / 1e3, hf["df_both"] / 1e3))
    plot_vs_reference(f_al, seq, hfss)


if __name__ == "__main__":
    main()
