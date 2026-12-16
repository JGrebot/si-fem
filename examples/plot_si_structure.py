r"""Explanatory figures of the SI design dashboard: what was simulated, and the chain of computations.

Run on the laptop (light drawing script, no solver):
    ~/miniconda3/envs/pysdevice/bin/python -I examples/plot_si_structure.py
Reads:  examples/si_dashboard.py (its input constants: lengths, substrate, copper, spacing, skew; parsed, not run)
        out/si_dashboard.json (the numbers the dashboard computed: widths found by the secant method, Z0, Z_even,
        Z_odd, coupling factors)
Writes: figures/si_structure.png  (a) microstrip cross-section, (b) top view of the 20 cm channel,
                                  (c) the coupled pairs used for crosstalk and for the differential panel
        figures/si_workflow.png   block diagram: 2D solvers -> RLGC(f) -> line model -> frequency / time domain,
                                  with the check that verifies each block

Single source of truth: every input number is read from the top-level assignments of examples/si_dashboard.py
(ast.literal_eval, so the dashboard is not executed) and every computed number from out/si_dashboard.json, so the
drawing cannot drift from the computation. Drawing choices: the cross-sections are to scale (mm on both axes; the
35 um copper is drawn at its true thickness); in the top view the lengths are to scale but the trace widths are
exaggerated, otherwise a 0.9 mm trace on a 20 cm axis would be a hairline.
"""
import ast
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH = os.path.join(ROOT, "examples", "si_dashboard.py")
JSON = os.path.join(ROOT, "out", "si_dashboard.json")
FIG = os.path.join(ROOT, "figures")

# colours: the dashboard's palette (examples/si_dashboard.py) plus material colours
INK, INK2 = "#191919", "#666666"
CU, FR4, AIR = "#c8742c", "#cfe3b4", "#ffffff"
C_IL, C_RL, C_NEXT, C_FEXT = "#00b894", "#6a4ce2", "#008a17", "#f2a600"
C3D = "#257de0"


def dashboard_inputs():
    """Top-level constant assignments of si_dashboard.py, evaluated as literals (names -> values)."""
    tree = ast.parse(open(DASH).read())
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        try:
            val = ast.literal_eval(node.value)
        except ValueError:
            continue
        if isinstance(tgt, ast.Name):
            out[tgt.id] = val
        elif isinstance(tgt, ast.Tuple) and isinstance(val, tuple) and len(val) == len(tgt.elts):
            out.update({e.id: v for e, v in zip(tgt.elts, val) if isinstance(e, ast.Name)})
    out["L2"] = out["L_TOTAL"] - out["L1"] - out["L_NECK"]
    return out


P = dashboard_inputs()
S = json.load(open(JSON))
H, T = P["H_SUB"] * 1e3, P["T_CU"] * 1e3                  # mm
W50, WN = S["w50_mm"], S["w_neck_mm"]                      # mm
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15})


def dim_h(ax, x0, x1, y, text, above=True, fs=12, col=INK):
    """Horizontal dimension line with arrows and a label."""
    ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=col, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text((x0 + x1) / 2, y + (0.04 if above else -0.04), text, ha="center", va="bottom" if above else "top",
            fontsize=fs, color=col)


def dim_v(ax, x, y0, y1, text, side="left", fs=12):
    ax.annotate("", (x, y0), (x, y1), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(x + (-0.06 if side == "left" else 0.06), (y0 + y1) / 2, text, ha="right" if side == "left" else "left",
            va="center", fontsize=fs)


def stack(ax, x0, x1):
    """Ground plane (copper, t below y = 0), substrate 0..H, air above."""
    ax.add_patch(Rectangle((x0, -T), x1 - x0, T, fc=CU, ec="none"))
    ax.add_patch(Rectangle((x0, 0), x1 - x0, H, fc=FR4, ec="none"))


def strip(ax, xc, w, **kw):
    ax.add_patch(Rectangle((xc - w / 2, H), w, T, fc=CU, ec=CU, lw=0.6, **kw))


def tag(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontweight="bold", fontsize=15)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 1: the structure
# ---------------------------------------------------------------------------------------------------------------------
def leader(ax, text, xy, xytext, fs=12.5, **kw):
    ax.annotate(text, xy, xytext=xytext, fontsize=fs, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9, shrinkA=3, shrinkB=0), **kw)


def panel_cross(ax):
    x0, x1 = -2.2, 2.2
    stack(ax, x0, x1)
    strip(ax, 0, W50)
    dim_h(ax, -W50 / 2, W50 / 2, H + T + 0.1, f"w = {W50:.3f} mm", fs=12.5)
    dim_v(ax, -1.55, 0, H, f"h = {H:g} mm", fs=12.5)
    sig = f"{P['SIGMA_CU']:.1e}".replace("e+07", "·10⁷")
    leader(ax, f"copper strip, t = {T * 1e3:.0f} µm, σ = {sig} S/m", (W50 / 2, H + T / 2), (2.45, H + 0.38))
    leader(ax, f"FR-4 substrate: ε_r = {P['EPS_R']:g}, tan δ = {P['TAN_D']:g} at {P['F_REF'] / 1e9:g} GHz\n"
               "(causal Djordjevic–Sarkar model)", (1.9, H * 0.55), (2.45, H * 0.55))
    leader(ax, f"copper ground plane, {T * 1e3:.0f} µm", (1.9, -T / 2), (2.45, -0.22))
    ax.text(-2.1, H + 0.28, "air", fontsize=12.5, color=INK2, style="italic")
    ax.text(-2.2, -0.42, f"50 Ω line: Z₀ = {S['Z0_50']:.2f} Ω, ε_eff = {S['eps_eff_50']:.2f}  (w found by a secant "
            f"search on the 2D FEM Z₀)\n60 Ω neck-down: same stack, w = {WN:.3f} mm → Z₀ = {S['Z0_neck']:.2f} Ω",
            fontsize=12.5, va="top")
    ax.set(xlim=(-2.3, 6.9), ylim=(-0.95, 1.05), aspect="equal")
    ax.axis("off")
    tag(ax, "a", "Microstrip cross-section (to scale, mm)")


def panel_pair(ax, lab, w, s, note):
    """One coupled cross-section, to scale (mm)."""
    ax.add_patch(Rectangle((-1.85, -T), 3.7, T, fc=CU, ec="none"))
    ax.add_patch(Rectangle((-1.85, 0), 3.7, H, fc=FR4, ec="none"))
    for xc in (-(s + w) / 2, (s + w) / 2):
        strip(ax, xc, w)
    dim_h(ax, -s / 2, s / 2, H + T + 0.1, f"s = {s:g} mm", fs=12)
    ax.text(0, 1.2, lab, fontsize=13, fontweight="bold", ha="center", va="top")
    ax.text(0, -0.15, note, fontsize=12, ha="center", va="top", linespacing=1.4)
    ax.set(xlim=(-1.9, 1.9), ylim=(-1.55, 1.25), aspect="equal")
    ax.axis("off")


def panel_top(ax):
    L1, LN, L2, LT = (P[k] * 100 for k in ("L1", "L_NECK", "L2", "L_TOTAL"))   # cm
    k = 0.45                                   # drawn width (plot units) per mm of trace width: exaggerated
    ax.add_patch(Rectangle((-0.4, -1.0), LT + 0.8, 2.0, fc=FR4, ec="none", zorder=-1))
    segs = [(0, L1, W50, f"{L1:g} cm, 50 Ω, w = {W50:.3f} mm"), (L1, L1 + LN, WN, None),
            (L1 + LN, LT, W50, f"{L2:.1f} cm, 50 Ω, w = {W50:.3f} mm")]
    for a, b, w, lab in segs:
        ax.add_patch(Rectangle((a, -k * w / 2), b - a, k * w, fc=CU, ec="none"))
        if lab:
            ax.text((a + b) / 2 + (0.6 if a == 0 else 0), 0.62, lab, ha="center", va="bottom",
                    fontsize=12.5)
    leader(ax, f"neck-down: {LN * 10:g} mm at 60 Ω, w = {WN:.3f} mm\n(a trace narrowed between pads or vias; "
               "the TDR feature)", (L1 + LN / 2, -k * WN / 2), (L1 + 1.6, -0.62))
    # 3D-FEM block: first 2 cm
    ax.add_patch(Rectangle((0.02, -0.55), 2.0, 1.1, fc="none", ec=C3D, lw=2.2, ls="--"))
    ax.text(1.0, -1.1, "first 2 cm: 3D-FEM block\n(panel 1 dots only)", ha="center", va="top", fontsize=12,
            color=C3D, fontweight="bold")
    for x, ha, txt in ((-0.55, "right", "port 1\n50 Ω source\n(TDR here)"), (LT + 0.55, "left", "port 2\n50 Ω load\n(eye here)")):
        ax.text(x, 0, txt, ha=ha, va="center", fontsize=12.5)
    ax.plot([-0.4, 0], [0, 0], color=INK, lw=1.5)
    ax.plot([LT, LT + 0.4], [0, 0], color=INK, lw=1.5)
    for xx in range(0, int(LT) + 1, 5):
        ax.plot([xx, xx], [-1.75, -1.85], color=INK, lw=1)
        ax.text(xx, -1.92, f"{xx} cm", ha="center", va="top", fontsize=11.5)
    ax.plot([0, LT], [-1.8, -1.8], color=INK, lw=1)
    ax.text(LT, -1.1, "lengths to scale, widths exaggerated", ha="right", va="top", fontsize=11.5, color=INK2,
            style="italic")
    ax.set(xlim=(-3.3, LT + 3.3), ylim=(-2.15, 1.0))
    ax.axis("off")
    tag(ax, "b", f"Top view of the {LT:g} cm channel (panels 1–5): line, neck-down, line")


def figure_structure():
    fig = plt.figure(figsize=(12.5, 11.5))
    fig.text(0.5, 0.985, "What the dashboard simulates", ha="center", va="top", fontsize=18, fontweight="bold")
    panel_cross(fig.add_axes((0.02, 0.70, 0.96, 0.24)))
    panel_top(fig.add_axes((0.02, 0.40, 0.96, 0.26)))
    xs, xs3 = S["crosstalk_s=h"], S["crosstalk_s=3h"]
    pairs = [("crosstalk, s = h", W50, H,
              f"two 50 Ω traces, w = {W50:.3f} mm\nk_L = {xs['kL']:.3f}, k_C = {xs['kC']:.3f}\n(panels 6, 7)"),
             ("crosstalk, s = 3h", W50, 3 * H,
              f"a common spacing rule of thumb\nk_L = {xs3['kL']:.3f}, k_C = {xs3['kC']:.3f}\n(panels 6, 7)"),
             ("differential pair, w = s = h", H, H,
              f"Z_even {S['Z_even']:.1f} Ω, Z_odd {S['Z_odd']:.1f} Ω\nZ_diff = 2 Z_odd = {S['Z_diff']:.0f} Ω\n"
              f"one leg {P['SKEW'] * 1e3:g} mm longer: skew (panel 8)")]
    for i, args in enumerate(pairs):
        panel_pair(fig.add_axes((0.02 + i * 0.325, 0.03, 0.31, 0.29)), *args)
    fig.text(0.025, 0.335, f"(c)  Coupled pairs, {P['L_PAIR'] * 100:g} cm long, 4 ports on 50 Ω "
             "(to scale, mm)", fontsize=15, fontweight="bold", va="bottom")
    path = os.path.join(FIG, "si_structure.png")
    fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 2: the computation chain
# ---------------------------------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, title, body, check, col, fs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=col + "1f", ec=col,
                                lw=1.8))
    ax.text(x + 0.012, y + h - 0.012, title, fontsize=fs + 1.5, fontweight="bold", va="top", ha="left")
    ax.text(x + 0.012, y + h - 0.05, body, fontsize=fs, va="top", ha="left", linespacing=1.35)
    if check:
        ax.text(x + w - 0.01, y + 0.012, check, fontsize=fs - 0.5, ha="right", va="bottom", color=col,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1))


def arrow(ax, p, q, col=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, color=col, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def figure_workflow():
    fig = plt.figure(figsize=(12.5, 11.5))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    G, B, O, V = "#008a17", "#257de0", "#c26d00", "#6a4ce2"
    ax.text(0.5, 0.99, "How the dashboard numbers are produced", ha="center", va="top", fontsize=17,
            fontweight="bold")
    ax.text(0.02, 0.94, "1  cross-section solvers (2D FEM)", fontsize=12, color=INK2, style="italic")
    w3, y1, h1 = 0.305, 0.745, 0.18
    box(ax, 0.02, y1, w3, h1, "2D Laplace FEM", "rlgc_static\n→ C, C₀ (air), L_ext, G(1 GHz)\nsecant on w: 50 Ω, 60 Ω"
        "\n2×2 C, L of the coupled pairs", "checks 1–2", G)
    box(ax, 0.3475, y1, w3, h1, "2D eddy-current FEM", "eddy, strip over 35 µm ground\n→ R(f), L(f), DC–25 GHz\n"
        "skin effect, edge crowding,\nground-plane loss", "checks 3–4", G)
    box(ax, 0.675, y1, w3, h1, "Dielectric model", "causal Djordjevic–Sarkar\nfitted to ε_r 4.4, tan δ 0.02\nat 1 GHz "
        "→ ε(f), G(f)\n(tline section 7)", "causality printed", G)
    y2, h2 = 0.56, 0.145
    box(ax, 0.17, y2, 0.66, h2, "RLGC(f) table of the line", "Z = R(f) + jωL(f),   Y = G(f) + jωC(f)   per metre\n"
        "above 25 GHz: skin-effect asymptotics (R ∝ √f)\nneck-down, pairs: their static L, C + the 50 Ω internal "
        "impedance × w₅₀/w", None, B)
    for xc in (0.1725, 0.5, 0.8275):
        arrow(ax, (xc, y1), (min(max(xc, 0.25), 0.75), y2 + h2))
    ax.text(0.02, 0.53, "2  network model", fontsize=12, color=INK2, style="italic")
    y3, h3 = 0.365, 0.155
    box(ax, 0.02, y3, 0.6, h3, "Transmission-line model (tline)", "telegrapher equations → S of each section\n"
        "cascade (star product): 5 cm + 6 mm + 14.4 cm, 50 Ω ports\ncoupled lines → 4-port S of the pairs (10 cm)",
        "check 14", B)
    box(ax, 0.66, y3, 0.32, h3, "3D FEM block", "fem3d / microstrip3d\nfirst 2 cm, 1–20 GHz, PEC strip\n"
        "replaces 2 cm of line in the\ncascade (panel 1 dots only)", "checks 9–10", V)
    arrow(ax, (0.32, y2), (0.32, y3 + h3))
    arrow(ax, (0.66, y3 + h3 / 2), (0.62, y3 + h3 / 2), col=V)
    ax.text(0.02, 0.33, "3  what an SI engineer reads", fontsize=12, color=INK2, style="italic")
    y4, h4 = 0.1, 0.205
    box(ax, 0.02, y4, 0.45, h4, "Frequency domain", "S-parameters directly (si_metrics):\n"
        "• insertion / return loss, budgets  (1)\n• NEXT / FEXT vs frequency  (6)\n"
        "• mixed mode Sdd21, Sdd11, Scd21  (8)", "checks 14, 21", O)
    box(ax, 0.51, y4, 0.47, h4, "Time domain (channel: IFFT)", "• TDR impedance, 30 ps edge  (2)\n"
        "• pulse response and cursors  (3)\n• PRBS15 eyes, peak distortion, mask  (4, 5)\n"
        "• crosstalk voltage, 30 ps step  (7)", "checks 15, 21", O)
    arrow(ax, (0.2, y3), (0.2, y4 + h4))
    arrow(ax, (0.5, y3), (0.68, y4 + h4))
    ax.text(0.5, 0.055, "(n) = dashboard panel.   Printed sanity checks on every S: passivity σ_max(S) ≤ 1, reciprocity "
            "S = Sᵀ, causality (impulse energy before t = 0).", ha="center", fontsize=11.5, color=INK2)
    ax.text(0.5, 0.025, "Each check compares the block with an exact or closed-form reference (VERIFICATION.md).",
            ha="center", fontsize=11.5, color=INK2)
    path = os.path.join(FIG, "si_workflow.png")
    fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    print({k: P[k] for k in ("H_SUB", "T_CU", "EPS_R", "TAN_D", "L1", "L_NECK", "L2", "L_PAIR", "SKEW")})
    figure_structure()
    figure_workflow()
