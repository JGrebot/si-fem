# Verification report

This page says what was checked in si-fem, against what, and how well.
It is written for engineers who want the results without reading the code.
[RESULTS.md](RESULTS.md) is the raw log; every number below is copied from it.

## How verification works

- **One script per check.** Each check is a script in [`checks/`](checks/) (`check_01` … `check_21`).
  It prints one `PASS` or `FAIL` line per sub-check, with the value and the target.
- **References are exact or independent.** Each check compares against an exact solution, a closed form,
  or an independent solver. Where the reference is itself approximate (Hammerstad–Jensen, HFSS),
  its own accuracy is stated.
- **Targets are fixed before the first run and never loosened.** When a target was changed after a run,
  the change made it stricter, and the script's docstring says so.
- **Failures stay.** A failing sub-check is kept, with its diagnosis: a limit of the method,
  of the mesh, or of the target.
- **Consistency vs verification.** Some sub-checks hold by construction (for example, a quantity the code
  normalises). They are printed as `CONSISTENCY` and are not counted as evidence of accuracy.
- **Independent review.** Milestones 1–2 were reviewed independently (15 Dec 2026): all numbers reproduced,
  no bugs found. The review led to stronger sub-checks (lossy and inhomogeneous cases) and to the
  phase checks that catch a sign error in the time convention.

Conventions: time dependence e<sup>+jωt</sup>, SI units, S-parameters as power waves on power-normalised modes.
δ is the skin depth, h the mesh size, "order p" means error ∝ hᵖ.

## Summary

| # | Topic | Reference | Status |
| --- | --- | --- | --- |
| [1](#check-1) | Coax C, L, G, Z₀ | exact formulas, layered coax exact | PASS |
| [2](#check-2) | Microstrip Z₀, ε_eff | Hammerstad–Jensen closed forms | PASS |
| [3](#check-3) | Round-wire R(f), L_int(f) | exact Bessel solution | PASS |
| [4](#check-4) | Skin-effect limits | DC formulas, √f slope | PASS |
| [5](#check-5) | Port modes (WR42, coax, lossy, slab-loaded) | exact cut-offs, exact LSM₁₀ root | PASS |
| [6](#check-6) | Empty WR42 in 3D | S₂₁ = e<sup>−jβL</sup> | PASS |
| [7](#check-7) | Energy conservation, reciprocity | SᴴS = I, S = Sᵀ | PASS |
| [8](#check-8) | Dielectric slab in WR42 | exact single-mode formula | PASS |
| [9](#check-9) | Microstrip: 3D FEM vs line models | static RLGC and full-wave line models | 5 of 10 |
| [10](#check-10) | Passivity of the microstrip S | σ_max(S) ≤ 1, exact energy identity | PASS |
| [11](#check-11) | Combiner: unitarity, reciprocity | SᴴS = I, S = Sᵀ | PASS |
| [12](#check-12) | Combiner hybrid behaviour | 2D reference (check 17), HFSS | 16 of 19 |
| [13](#check-13) | Combiner with aluminium walls | perturbation, 2D reference, HFSS | PASS |
| [14](#check-14) | Transmission-line model | closed forms, exact identities | PASS |
| [15](#check-15) | Time-domain channel, eye | closed forms, exact identities | PASS |
| [16](#check-16) | Surface-impedance walls | Pozar's TE₁₀ attenuation | PASS |
| [17](#check-17) | Combiner, 2D H-plane reference | exact 2D reduction, own self-tests | PASS |
| [18](#check-18) | Second-order Nédélec elements (3D) | element identities, exact guides | 11 of 13 |
| [19](#check-19) | Second-order port modes (2D) | exact cut-offs, exact LSM₁₀ root | 12 of 13 |
| [20](#check-20) | Combiner, second-order elements | 2D reference (check 17) | 7 of 8 |
| [21](#check-21) | SI metrics: TDR, eye mask, NEXT/FEXT | closed forms | PASS |

---

## 1. Quasi-static lines (2D)

<a id="check-1"></a>
### Check 1. Coax C, L, G, Z₀ per unit length

**Why.** The coax is the one line with an exact answer for every per-unit-length quantity.
It tests the Laplace solver, the loss tangent and the inductance from the air-filled capacitance.

**Reference.** C = 2πε / ln(b/a), L = (μ₀/2π) ln(b/a), G = ω tan δ · C, Z₀ = √(L/C).
Layered coax: concentric layers combine in series, a half-and-half split in parallel (both exact).
Cases: b/a = 3.5, ε_r = 2.1, tan δ = 2·10⁻⁴; layered lossy coax with ε = 4 / tan δ = 0.02 and 2.1 / 10⁻³.

**Result** (18 sub-checks: 15 independent, 3 consistency).

| Quantity | Error at the finest mesh | Observed order | Target |
| --- | --- | --- | --- |
| C, homogeneous (FEM part) | 2.3·10⁻⁵ | 1.99–2.02 | < 10⁻³, order ≥ 1.8 |
| C, G, L, layered | ≤ 4.1·10⁻⁸ | 1.99–2.02 (FEM part) | < 10⁻³ |

The net error of C at the finest mesh is 3·10⁻⁸, but that is a cancellation: the FEM error (C_h too high)
and the polygonal approximation of the circles (C too low) nearly cancel. Each part is checked on its own
at order 2, and 2.3·10⁻⁵ is the representative accuracy.

![Coax C convergence](figures/m1_static_convergence.png)
*Look at the orange and green lines (FEM part and polygon part, both slope 2), and at the red line:
C from the surface flux converges only at order ≈ 1.*

<a id="check-2"></a>
### Check 2. Microstrip Z₀ and ε_eff

**Why.** The microstrip is the basic signal-integrity line. It tests the dielectric interface and the truncation of an open region by a large box.

**Reference.** Hammerstad–Jensen closed forms (zero-thickness strip). They are approximate, so the target is their
own stated accuracy: Z₀ of the air-filled line 10⁻⁴ (w/h ≤ 1) or 3·10⁻⁴ (above), ε_eff 2·10⁻³, Z₀ the sum of the two.

**Result** (ε_r = 4.4, Richardson-extrapolated over three meshes, observed orders 1.92–2.07).

| w/h | Z₀ (air) | ε_eff | Z₀ |
| --- | --- | --- | --- |
| 0.5 | 2.5·10⁻⁷ | 8.2·10⁻⁴ | 4.1·10⁻⁴ |
| 1 | 1.3·10⁻⁶ | 4.6·10⁻⁴ | 2.3·10⁻⁴ |
| 2 | 3.0·10⁻⁶ | 2.4·10⁻⁴ | 1.3·10⁻⁴ |

The finest mesh alone gives 1.1·10⁻⁴ for Z₀ (air) at w/h = 0.5, at the edge of its 10⁻⁴ target;
the extrapolation uncertainty is ≤ 10⁻⁴. The remaining ε_eff and Z₀ errors are within the formulas' accuracy:
this check cannot be sharper than its reference. (Accuracies as quoted in the QUCS technical notes;
the 1980 paper itself was not consulted.)

![Microstrip potential](figures/m1_microstrip_potential.png)
*The potential around a strip at 1 V; the contour kink at the substrate top is the dielectric interface.*

---

## 2. Skin effect

<a id="check-3"></a>
### Check 3. Round-wire internal impedance R(f), L_int(f)

**Why.** Conductor loss dominates channel loss at high frequency. The round wire has an exact answer at every frequency.

**Reference.** Z_int = k J₀(ka) / (2πaσ J₁(ka)), k = (1 − j)/δ. Copper, a = 0.5 mm, DC to a/δ = 20.

**Result** (graded mesh, 4 levels up to 172k nodes).

| Quantity | Max rel. error | Observed order | Target |
| --- | --- | --- | --- |
| R(f) | 2.3·10⁻⁴ | 1.95 | < 10⁻² |
| L_int(f) | 3.2·10⁻⁴ | 1.97 | < 10⁻² |
| discrete power identity | 2·10⁻¹³ | – | – |

![Round wire](figures/m1_skin_wire.png)
*Left: FEM on the exact curves from DC to a/δ = 20. Right: the error falls by about 4 per mesh halving.*

<a id="check-4"></a>
### Check 4. Skin-effect limits

**Why.** The two limits (DC and √f) frame every R(f) table, and the power identity checks that
R from Joule loss and R from voltage drops agree.

**Reference.** DC: R = 1/(σA), L_int = μ₀/8π. High frequency: R ∝ √f (slope 0.5 on log–log).
Microstrip loop at DC: R = 1/(σwt) + 1/(σw_gnd t_gnd).

**Result.**

| Sub-check | Value | Target |
| --- | --- | --- |
| wire DC R | 1.6·10⁻⁶ | < 10⁻³ |
| wire DC L_int | 2.8·10⁻⁵ | < 10⁻³ |
| slope over a/δ = 20–40 | 0.4914 (exact Bessel slope there: 0.4910) | 0.5 ± 0.02 |
| microstrip DC loop R | 1.6·10⁻¹⁴ | < 10⁻³ |
| power identity, 385k nodes, 20 GHz | 3.7·10⁻¹² | < 10⁻¹⁰ |

**First failure (4.5), fixed.** The power identity first gave 1.2·10⁻⁹. A guess (round-off in the matrix product)
was tested and refuted. The real cause: at 20 GHz the imposed 1 A is the difference of two terms of about
7·10⁴ A, so about five digits cancel; R is also only about 10⁻³ of |Z|. Fix: mixed-precision iterative
refinement. The target was not changed; the unrefined value is still printed. The Joule-loss R used for the
RLGC table was already accurate.

![Microstrip R and L](figures/m1_skin_microstrip_RL.png)
*R(f) of a microstrip with a lossy ground: flat at DC, then √f (75 % strip, 25 % ground at 20 GHz);
L(f) falls to the perfect-conductor value.*

---

## 3. Port modes

<a id="check-5"></a>
### Check 5. Waveport eigenmodes

**Why.** Every S-parameter is measured on port modes; a wrong mode or impedance corrupts every result downstream.

**Reference.** Rectangular guide: k_c = π√((m/a)² + (n/b)²). Coax TEM: Z₀ = η₀/(2π√ε_r) · ln(b/a),
using η₀/2π = 59.958 Ω (the rounded "60" alone would be a 7·10⁻⁴ error). Slab-loaded WR42: exact LSM₁₀ root.

**Result** (36 sub-checks: 21 independent, 15 consistency).

| Quantity | Rel. error | Observed order |
| --- | --- | --- |
| worst WR42 case (TE₀₁ k_c) | 3.3·10⁻⁵ | 2 |
| lossy TE₁₀ β (Im β < 0 checked) | 1.5·10⁻⁶ | 2.02 |
| lossy coax Z_pv | 1.6·10⁻⁶ | – |
| slab-loaded LSM₁₀ β | 1.3·10⁻⁶ | 1.87 |
| unconjugated orthogonality | 8.5·10⁻¹⁷ | – |

Target: < 10⁻³, order ≥ 1.8.

**Notes.** The current for Z_pi averages Ampère's law over a family of loops: a single loop does not converge,
because the normal derivative of a linear field is only first-order accurate pointwise.
Below 1 MHz the mode solver loses accuracy (3·10⁻³ at 100 kHz, no mode found below 10 kHz), growing as f⁻²:
the classical low-frequency breakdown of the curl–curl formulation. It is outside the SI band but is a known limit.

![Port modes](figures/m2_port_modes.png)
*Top: TE₁₀ and coax TEM fields with their integration lines. Bottom left: all quantities converge at h².
Bottom right: the low-frequency breakdown of the coax mode.*

---

## 4. 3D FEM

<a id="check-6"></a>
### Check 6. Empty WR42 section

**Why.** The simplest 3D test with an exact complex answer. Because it compares phase, it is one of the
tests of the e<sup>+jωt</sup> convention.

**Reference.** S₂₁ = e<sup>−jβL</sup>, S₁₁ = 0, β = √(k₀² − (π/a)²). L = 30 mm, 18–26 GHz.

**Result** (4 meshes up to 128k edges).

| Quantity | Finest mesh | Observed orders | Target |
| --- | --- | --- | --- |
| max \|S₂₁ − e<sup>−jβL</sup>\| | 8.1·10⁻³ | 3.2, 2.3, 2.3 | < 10⁻², decreasing |
| max \|S₁₁\| | 1.6·10⁻³ | – | < 10⁻², decreasing |

De-embedding and the Touchstone round trip are exact. First-run fix: the test's own reference used β₁ twice
(the helper was right); target unchanged.

![Empty guide](figures/m3_empty_guide.png)
*Left: the phase error grows with frequency (dispersion error). Right: errors fall at about h².*

<a id="check-7"></a>
### Check 7. Energy conservation and reciprocity

**Why.** These are exact identities of the discrete problem; they test the port terms, the assembly and the solve,
not the accuracy.

**Reference.** SᴴS = I (lossless), S = Sᵀ, σ_max(S) ≤ 1 (lossy). Asymmetric structures, so nothing holds by symmetry:
an ε_r = 6 block with a metal post (2 ports), an H-plane tee (3 ports), a lossy block.

**Result.**

| Quantity | Value | Target |
| --- | --- | --- |
| max \|SᴴS − I\| | 2.7·10⁻¹⁴ | < 10⁻⁶ |
| max \|S − Sᵀ\| | 8.7·10⁻¹⁵ | < 10⁻⁶ |
| lossy: max \|S − Sᵀ\| | 2.6·10⁻¹⁵ | < 10⁻⁶ |
| lossy: σ_max − 1 | −1.5·10⁻³ | ≤ 10⁻⁶ |

<a id="check-8"></a>
### Check 8. Dielectric slab in WR42

**Why.** A discontinuity with an exact complex answer; the second test of the time convention.

**Reference.** A slab filling the cross-section excites only TE₁₀, so the exact S follows from the slab's ABCD matrix.
ε_r = 4, d = 3 mm.

**Result.**

| Case | Error | Target |
| --- | --- | --- |
| S₁₁ / S₂₁ | 6.9·10⁻³ / 8.7·10⁻³ | < 10⁻² |
| half-height (PEC) / half-width (PMC) models | 5.7·10⁻³ / 3.0·10⁻³ | < 10⁻² |
| rotated vs unrotated model | 1.6·10⁻¹⁴ | – |
| lossy slab, tan δ = 0.02 | 8.2·10⁻³ | < 10⁻² |

Observed orders on the finest pair are 1.33–1.47, because the worst frequency moves between meshes;
per-frequency orders from one more level were about 2.6.

**Sign test.** A sign error in the port term returns exactly conj(S). On the review's own geometry the solver
converges to S (errors 2.2·10⁻³ and 8.1·10⁻³ at h = 0.5 mm), not to conj(S) (errors 0.57 and 1.88).

First-run fix: the half-height model had only about 5 elements across b/2; the half models now get one finer
mesh level. Target unchanged.

![Dielectric slab](figures/m3_dielectric_step.png)
*Left: FEM on the exact |S₁₁| and |S₂₁|, including the deep reflection null near 26 GHz. Right: convergence.*

---

## 5. Surface-impedance walls

<a id="check-16"></a>
### Check 16. Lossy WR42 with Leontovich walls

**Why.** Real walls are not perfect conductors. The surface-impedance condition gives the conductor loss
without meshing the skin depth.

**Reference.** Pozar's TE₁₀ conductor attenuation α_c (power-loss method, derived in the script), and an
independent estimate from the PEC field. Copper and aluminium, L = 40 mm, 18–26 GHz.

**Result** (4 meshes up to 91k edges).

| Sub-check | Value | Target |
| --- | --- | --- |
| α vs Pozar, Cu / Al | 1.34 % / 1.33 % | 2 % and decreasing |
| errors under refinement | 6.1, 3.6, 2.2, 1.3 % (order 2.2) | decreasing |
| two-length extraction | 1.35 % | 2 % |
| Δβ = α_c | 1.34 % | 3 % |
| power-loss perturbation vs lossy solve | 1.1 % | 10 % |
| energy identity | 1.3·10⁻¹¹ | 10⁻⁶ |
| \|S − Sᵀ\| | 3·10⁻¹⁴ | 10⁻⁶ |

The solver is passive, and bit-identical to the PEC solver when no lossy wall is present. It passed at the first run.

![Lossy guide](figures/m5_lossy_guide.png)
*Left: FEM attenuation on Pozar's curves. Middle: the error falls at h². Right: absorbed power,
lossy solve vs perturbation estimate.*

---

## 6. The 20 GHz combiner and its 2D reference

The device is the four-port WR42 quadrature hybrid of the Ansys tutorial "Getting Started with HFSS:
20 GHz Waveguide Combiner", modelled as a half-height model with a PEC symmetry plane.

![Combiner geometry](figures/m3b_geometry.png)
*Port numbering (tutorial's) and the coarsest corner-graded mesh.*

<a id="check-11"></a>
### Check 11. Unitarity and reciprocity of the 4 × 4 S

**Why.** Tests the four-port implementation (port selection on a non-rectangular body, mode normalisation).

**Result** (91 points, 19.5–20.4 GHz; target < 10⁻⁶): unitarity 1.3·10⁻¹⁴, reciprocity 8.6·10⁻¹⁵,
passivity 5.8·10⁻¹⁵. **PASS.**

<a id="check-17"></a>
### Check 17. Independent 2D H-plane reference

**Why.** HFSS is not an exact reference. The combiner is an H-plane device, so its field is exactly
E = E_z(x, y) ẑ; a 2D solver with higher-order elements gives an answer converged to < 1 kHz on the crossing,
accurate enough to judge both our 3D solver and HFSS.

**Reference.** The 2D Helmholtz equation, P2/P3 Lagrange elements, corner-graded meshes, 10-mode modal ports.
Its own self-tests:

| Self-test | Value |
| --- | --- |
| straight WR42, P3 | 2.6·10⁻¹¹ (order 6.1) |
| thick iris vs own mode matching | 1.2·10⁻⁸ |
| unitarity | 2·10⁻¹⁵ |
| lossy-wall α vs Pozar | 2.6·10⁻⁴ |

**Result.**

| Quantity | PEC walls | Aluminium walls |
| --- | --- | --- |
| crossing \|S₁₂\| = \|S₁₄\| | 19.8857413 GHz ± 0.3 kHz | 19.8833256 GHz |
| level at the crossing | −3.05252 dB | −3.08854 dB |
| phase(S₁₂) − phase(S₁₄) | +89.856° | – |
| \|S₁₁\| minimum | 20.00814 GHz | 20.00592 GHz |

Targets: uncertainty < 1 MHz; phase positive and within 5° of 90°; the 3D error decreasing with h.
The 3D uniform-mesh errors are +82.8, +67.6, +60.4, +43.5 MHz: monotone, as required. **PASS.**

![2D reference S-parameters](figures/m3b_2d_sparams.png)
*Left: the PEC and aluminium crossings (stars), the uniform-mesh 3D crossings (squares) and HFSS with its
Max ΔS error bar. Right: reflections and isolation.*

![2D reference field](figures/m3b_2d_field.png)
*2D reference field at 20 GHz, inputs at ports 2 and 4 in quadrature: almost all power leaves at port 1.*

<a id="check-12"></a>
### Check 12. Hybrid behaviour, converged under refinement

**Why.** This is the accuracy test of the 3D solver on a real device, including the sign of the 90° phase
(the test of the time convention for four ports).

**Reference.** The 2D reference (check 17), and HFSS with its own tolerance. Corner-graded meshes,
h = 1.13 / 0.8 / 0.566 / 0.4 mm, up to 457k edges, PEC walls.

**Result** (16 of 19 sub-checks pass).

| Quantity | Value | Target |
| --- | --- | --- |
| crossing vs reference | +12.4 MHz (6.2·10⁻⁴) | < 10⁻³ |
| level vs reference | 0.0011 dB | < 0.01 dB |
| phase vs reference | 0.033° | < 0.5° |
| \|S₁₁\| minimum vs reference | +1.5 MHz | < 10⁻³ |
| crossing vs HFSS | −0.21 % | < 0.5 % |
| \|S₁₁\| minimum vs HFSS | −0.15 % | < 0.5 % |
| quadrature phase(S₁₂) − phase(S₁₄) | +89.82° | positive, within 5° of 90° |
| superposition, power at port 1 | 1.980 of 2 W | > 0.97 × 2 W |

**Failures.**

| Sub-check | What failed | Diagnosis | Limit of |
| --- | --- | --- | --- |
| 12.11 | arm-3 field 0.66 % of peak, target "< 0.6 %" (from HFSS) | HFSS has lossy walls and its own mesh; ours is PEC. The target was a vendor figure, not an exact value. | the target |
| 12.15 | the Richardson-type bound (9.9 MHz) does not contain the reference (12.4 MHz away) | extrapolated error bounds can underestimate | the method (error estimate) |
| 12.19 | crossing-error order 0.97 on the two finest graded levels (target ≥ 1.5) | likely unstructured mesh-to-mesh noise of about ±5 MHz, amplified because the crossing is the intersection of two nearly flat curves (1 MHz = 0.00055 dB on each); level, phase and \|S₁₁\| minimum converge cleanly (orders 1.4–2.5) | the mesh |

Port numbering follows the tutorial's screenshots. The study note's figure had the two ends swapped:
with its numbering |S₁₁| had no minimum in the band, which is how the error was found.

![Combiner S-parameters](figures/m3b_sparams.png)
*Left: transmissions near −3 dB, reflections, HFSS points. Middle: the quadrature phase stays within 0.6° of +90°
over the band. Right: crossing and |S₁₁| minimum per mesh level, with the 2D reference (thick lines) and the
HFSS ± tolerance band.*

![Combiner field](figures/m3b_field.png)
*Superposition, no new solve: 1 W enters each of ports 2 and 4 (right) and the power travels to the left. Port 4
leading by 90° (left panel): it all leaves through port 1, bottom left (1.980 of 2 W). Port 4 lagging by 90° (right
panel): it all leaves through port 3, top left.*

<a id="check-13"></a>
### Check 13. Aluminium walls: the HFSS model

**Why.** This is HFSS's own model (aluminium σ = 3.8·10⁷ S/m on the bottom and side faces), so it is the
like-for-like comparison, and it tests the wall loss on a real device.

**Reference.** The power-loss perturbation from the PEC field, the 2D reference (aluminium), HFSS with its tolerance.

**Result** (12 of 12 pass).

| Quantity | Ours | Reference | HFSS |
| --- | --- | --- | --- |
| crossing | 19.8957 ± 0.010 GHz | 19.8833 GHz (ours: 6.2·10⁻⁴ high) | 19.94 GHz (ours: 0.86 × its tolerance) |
| level at the crossing | −3.0893 dB | −3.0885 dB | −3.09 dB |
| \|S₁₁\| minimum | 20.0074 GHz | 20.00592 GHz | 20.04 GHz |
| aluminium − PEC shift | −2.42 MHz, −0.0367 dB | −2.42 MHz, −0.0360 dB | – |

Wall loss, lossy solve vs perturbation: 3.9 % and 2.7 % on two meshes (target 10 %).

---

## 7. Second-order elements

<a id="check-18"></a>
### Check 18. Second-order Nédélec elements in 3D

**Why.** Second-order elements should cut the cost at equal accuracy and give S at order 4.

**Reference.** Element identities (exact sequence, tangential continuity, trace equals the 2D port space),
the exact guides of checks 6, 8 and 16.

**Result** (11 of 13 pass).

| Quantity | Value | Target |
| --- | --- | --- |
| element tests | ≤ 3·10⁻¹³ | 10⁻¹² |
| empty WR42 \|ΔS₂₁\| at h = 0.8 mm | 1.2·10⁻⁴ | < 10⁻³ |
| empty WR42 order, unstructured meshes | 2.26 | ≥ 3 |
| empty WR42 order, nested Kuhn meshes (diagnostic) | 4.30 | ≥ 3.5 |
| slab | 2.0·10⁻⁴ | < 10⁻³ |
| unitarity | 1.3·10⁻¹³ | 10⁻¹² |
| Cu α vs Pozar | 0.026 % (order 1: 1.34 %) | 0.5 % |
| LU size at equal accuracy | 2.6 % of order 1 | < 20 % |

**Failures (18.6, 18.7).** The order of the empty-guide error was 2.26 (target ≥ 3), and |S₁₁| did not decrease
over the four finest levels. Diagnosis: unstructured meshes at different h are not nested; at errors around 10⁻⁴
the mesh-to-mesh scatter of the discrete dispersion is as large as the h⁴ decrease between levels 25 % apart.
On nested meshes the order is 4.30. That diagnostic (18.13) was added after the failure and is labelled as such:
it is not a blind test. **Limit of the mesh family, not of the elements.**

![Second-order elements](figures/m3_nedelec2.png)
*Left: order 2 is two orders of magnitude more accurate than order 1, but the points scatter around h⁴.
Right: error against LU size.*

<a id="check-19"></a>
### Check 19. Second-order port modes (2D)

**Why.** The port modes of the second-order 3D solver must be as accurate as its volume field.

**Reference.** As in check 5, on nested unstructured meshes.

**Result** (12 of 13 pass).

| Quantity | Rel. error | Observed order |
| --- | --- | --- |
| TE₁₀ k_c | 2.4·10⁻¹¹ | 4.00 |
| TE₂₀ / TE₀₁ k_c | 1.5·10⁻⁹ / 1.3·10⁻⁹ | 3.99 / 3.98 |
| TE₁₀ Z_pv | 8.6·10⁻¹⁰ | – |
| lossy TE₁₀ | 6.8·10⁻¹² | – |
| LSM₁₀ | 6.7·10⁻⁹ | 3.96 |
| orthogonality | 10⁻¹⁶ | – |
| coax Z₀ | 1.5·10⁻⁴ | – |

**Failure (19.13).** Coax Z₀ is 1.5·10⁻⁴ against 10⁻⁴. Diagnosis: the error is the polygonal approximation of
the circles (estimate +1.52·10⁻⁴, observed +1.50·10⁻⁴); the FEM remainder (−2.2·10⁻⁶) converges at about order 3.
**Limit of the geometry (straight-sided elements);** curved elements would be needed.

<a id="check-20"></a>
### Check 20. Combiner with second-order elements

**Why.** Check 12 showed that first-order elements stall at about 12 MHz on the crossing, because of the field
singularity at the 270° corners. This check tests whether second-order elements, with a mesh grading designed for
them, reach the high order on the real device.

**Mesh design** (written before the first run). The corner grading of check 12 scales with h, so it only lowers the
constant of the corner error, whatever the element degree. Here the grading has a fixed radius R = 1.5 mm and a
power-law size h (r/R)^μ towards every singular corner (μ = 7/9 at the 270° corners), the size function of the 2D
reference: all element sizes scale with h, and the crossing should converge at order 4. One structured element layer
in z, because the exact field does not depend on z. Levels h = 1.131 / 0.8 / 0.566 / 0.4 mm, up to 422k unknowns,
peak memory 3.1 GB.

**Reference.** The 2D reference (check 17), PEC and aluminium; HFSS as information, with its own tolerance.

**Result** (7 of 8 sub-checks pass; 20.9 is an information line without a target).

| h (mm) | unknowns | crossing error vs reference |
| --- | --- | --- |
| 1.131 | 51k | +8.99 MHz |
| 0.8 | 105k | +0.91 MHz |
| 0.566 | 212k | −0.04 MHz |
| 0.4 | 422k | −0.10 MHz |

For comparison, first-order elements with corner grading are +12.4 MHz from the reference at h = 0.4 mm (check 12).

| Sub-check | Value | Target | Status |
| --- | --- | --- | --- |
| 20.1 crossing, finest level | −0.10 MHz (19.8856422 GHz) | < 2 MHz, and \|error\| decreasing | FAIL (decreasing clause) |
| 20.2 observed order (least squares, three finest) | 3.2 | ≥ 3 | PASS |
| 20.3 level at the crossing | 1.5·10⁻⁶ dB | < 0.002 dB, decreasing | PASS |
| 20.4 phase(S₁₂) − phase(S₁₄) | 4·10⁻⁴ ° | < 0.05° | PASS |
| 20.5 \|S₁₁\| minimum | −0.10 MHz | < 2 MHz | PASS |
| 20.6 unitarity, reciprocity | 2·10⁻¹⁴ | < 10⁻¹² | PASS |
| 20.7 aluminium walls: crossing; level | −46 kHz; 3·10⁻⁵ dB | < 2 MHz; < 0.005 dB | PASS |
| 20.8 aluminium − PEC shift | −2.362 MHz (reference −2.416), −0.03606 dB (reference −0.03602) | < 0.3 MHz; < 0.002 dB | PASS |
| 20.9 information: z-layers at h = 1.131 mm | 1 layer +8.99 MHz, 2 layers +9.60 MHz, isotropic mesh +11.52 MHz | – | – |

**Failure (20.1, decreasing clause only).** The finest error (0.099 MHz) is 20 times inside the 2 MHz target, but
|error| is not monotone: the error changes sign between 0.8 and 0.566 mm, so the 0.566 mm value is accidentally small
and 99 kHz at 0.4 mm lies above it. Diagnosis (probe after the run): the single z-layer contributes a mesh-dependent
error of a few hundred kHz at these levels (h = 0.8 mm: +0.905 MHz with 1 layer, +1.287 MHz with 2 layers;
h = 0.566 mm: −0.041 MHz with 1 layer, +0.171 MHz with 2 layers). The |S₁₁| minimum shows the same −0.1 MHz offset
at the two finest levels. A monotone sequence would need two layers down to 0.4 mm (about 1M unknowns, beyond the
6 GB memory cap). Target unchanged. **Limit of the mesh (z-discretisation) and of the memory budget.**

**Against HFSS** (information). With aluminium walls our crossing is 56.7 MHz below HFSS (HFSS worst-case Max ΔS
tolerance ±112 MHz), the level agrees within 0.0014 dB, and the |S₁₁| minimum is 34 MHz below (tolerance ±43 MHz).
The convergence figure is in [the combiner story](#the-combiner-story).

---

## 8. Transmission lines and channel

<a id="check-14"></a>
### Check 14. Transmission-line model

**Why.** The line model turns RLGC tables into S-parameters; it must be exact before it is compared with 3D results.

**Reference.** Matched line, quarter-wave transformer closed form, three independent routes to S (own, ABCD,
scikit-rf), cascade l₁ + l₂ = l, even/odd modes vs the coupled 4-port, reference-plane shift, low-loss α.

**Result** (21 lines). Worst identity error 3.5·10⁻¹⁴ (target 10⁻¹²). The low-loss α error equals the derived
(a − b)²/8 to 4.5·10⁻⁵, order 2.000 (target 1 %, order 2 ± 0.02). **PASS.**

![Line model checks](figures/m4_tline_check.png)
*Quarter-wave transformer on its closed form; mixed-mode = even/odd lines; low-loss formula error on its prediction.*

<a id="check-15"></a>
### Check 15. Time-domain channel and eye

**Why.** The eye diagram is built from S₂₁ by inverse FFT; normalisation and causality errors are easy to make.

**Reference.** PRBS periods and run lengths, Parseval, RC low-pass energy and step response, ideal delay line,
peak-distortion eye ≤ simulated eye.

**Result** (17 lines).

| Sub-check | Value | Target |
| --- | --- | --- |
| PRBS7/15 period, run lengths | exact | exact |
| Parseval | 0 | 10⁻¹² |
| RC energy | 2.7·10⁻¹¹ | 10⁻⁸ |
| RC step response | 2.03·10⁻³ (= predicted dt/(π²τ), order 1.000) | 3·10⁻³ |
| ideal delay: waveform / eye | 2.7·10⁻¹³ V / 1 − 3.9·10⁻⁵ | 10⁻⁹ / 10⁻³ |
| peak-distortion margin | +0.0073 V | ≥ 0 |

**First failure (15.4), fixed.** The RC energy first missed by 4.07·10⁻⁷ (target 10⁻⁸). The reference ignored that
the Nyquist bin of a real signal must be real; the dropped term, computed by hand, is 4.069·10⁻⁷, the observed error.
The reference was corrected, the target was not changed, and the uncorrected comparison is still printed.

![Channel checks](figures/m4_eye_check.png)
*RC step response on its exact curve; ideal-delay eye fully open; simulated eye above the peak-distortion bound.*

<a id="check-9"></a>
### Check 9. Microstrip line: 3D FEM vs the line models

**Why.** It joins the 2D and the 3D solvers on a PCB structure: a uniform line solved in 3D must agree with the
telegrapher equations fed by its 2D cross-section. It is also the first 3D test with a dielectric interface and a
lossy substrate.

**Object.** FR-4-like microstrip: ε_r = 4.4, tan δ = 0.02, substrate 0.5 mm, zero-thickness PEC strip w = 0.91 mm,
closed PEC box 5 × 2.5 mm, length 20 mm, 1–20 GHz in 20 points. Half model (PMC symmetry plane), three mesh levels up
to 87.5k edges. The 2D and 3D models use the same box and materials, with PEC conductors (R = 0 in the line models).

**References.** Two line models, both with the telegrapher equations:
- **(B) static RLGC line**: C, G, L from the 2D Laplace solver (Richardson-extrapolated). This is the plan's
  reference, with its 0.1 dB target.
- **(C) full-wave line**: β(f) and Z_pi(f) of the 2D quasi-TEM port mode. It contains the same physics as the 3D
  model (dispersion included), so its targets are tighter.

S-parameters are on 50 Ω through the Z_pi definition (V = Z_pi I, I the strip current). Errors are maxima over the
band, at the finest level.

**Result** (5 of 10 pass).

| Sub-check | Value | Target | Status |
| --- | --- | --- | --- |
| 09.1 \|S₂₁\| vs static line (B) | 0.155 dB | < 0.1 dB | FAIL |
| 09.2 \|S₂₁\| vs full-wave line (C) | 0.0019 dB | < 0.02 dB | PASS |
| 09.3 complex S₂₁ vs C | 1.6·10⁻² | < 2·10⁻² | PASS |
| 09.4 complex S₁₁ vs C | 1.03·10⁻² (decreasing) | < 10⁻², decreasing | FAIL |
| 09.5 phase of S₂₁ vs C | 1.09° | < 1° | FAIL |
| 09.6 port-mode Z_c on the 3D port mesh; β | 1.2 % (decreasing); 4.0·10⁻⁴ | < 1 %, decreasing; < 10⁻³ | FAIL |
| 09.7 3D propagation vs its own port mode | 1.10·10⁻² (decreasing) | < 10⁻², decreasing | FAIL |
| 09.8 spurious port reflection of the uniform line | 4.9·10⁻³ | < 5·10⁻³ | PASS |
| 09.9 two independent 2D solvers at 1 GHz: β, Z | 1.5·10⁻⁴, 1.6·10⁻⁴ | < 10⁻³ each | PASS |
| 09.10 second mode of the box evanescent at 20 GHz | β²/k₀² = −0.976 | < 0 | PASS |

**Failures.**

| Sub-check | What failed | Diagnosis | Limit of |
| --- | --- | --- | --- |
| 09.1 | 0.155 dB against the static line, target 0.1 dB | The two line models alone differ by 0.153 dB: quasi-TEM dispersion. At 20 GHz ε_eff is 7.6 % above its static value, the dielectric attenuation rises from 6.65 to 7.52 Np/m, and the phase differs by 32° over 20 mm. A quasi-static model cannot meet 0.1 dB at 20 GHz on 0.5 mm FR-4, whatever solver is compared with it; the like-for-like full-wave model agrees with 3D to 0.002 dB (09.2). | the reference (and the plan's target) |
| 09.4–09.7 | miss by 3–16 % (1.03·10⁻², 1.09°, 1.2 %, 1.10·10⁻²) | All errors decrease under refinement; they are limited by the accuracy of the port-mode Z_c on the coarse 3D cross-section (order ≈ 1). The targets were set after a scan that predicted about 1.1 %, which was optimistic; they are kept. | the mesh (and an optimistic target) |

**Notes.** Z_pi is 51.1 Ω at 20 GHz; Z_pv depends on the voltage path (58.4 vs 57.9 Ω), and using it instead of Z_pi
changes |S₂₁| by 0.06 dB. Copper loss (eddy-current table) would add −0.015 / −0.049 / −0.069 dB at 1 / 10 / 20 GHz;
it is not mixed into this check. The run takes about 1.9 h at 3.8 GB.

![Microstrip S-parameters](figures/m4_3d_sparams.png)
*Top: |S₂₁| and |S₁₁| of the three 3D levels on the two line models. Bottom: differences from the full-wave line (C).
The dashed line B − C, which leaves the ±0.1 dB band above about 16 GHz, is the dispersion that the static model misses.*

![Microstrip dispersion](figures/m4_3d_dispersion.png)
*Left: ε_eff of the full-wave mode rises from the static C/C₀ value with frequency. Right: Z_pi stays near 50 Ω, while
Z_pv depends on where the voltage is integrated.*

![Microstrip convergence](figures/m4_3d_convergence.png)
*Errors of the 3D model against C and against its own port mode: all decrease, at less than order 2, and end just
above 10⁻².*

![Microstrip eyes](figures/m4_3d_eye.png)
*PRBS9 at 10 Gb/s through the 20 mm line: the 3D and full-wave eyes agree (982 mV); the static line gives 957 mV.*

<a id="check-10"></a>
### Check 10. Passivity and reciprocity of the microstrip S

**Why.** A channel model passed to a time-domain simulator must be passive (it cannot create energy) and reciprocal.

**Reference.** σ_max(S) ≤ 1 and S = Sᵀ; SᴴS = I when lossless. With tan δ > 0 the port modes are lossy and not
power-orthogonal, so the modal S is a pseudo-wave matrix for which σ_max ≤ 1 is not a theorem; passivity is therefore
tested on S₅₀ (power waves on 50 Ω through Z_pi). Behind it is an exact discrete energy identity, derived in the script:
on every mesh, the power entering through the ports equals the power dissipated in the substrate,
½ ωε₀ε″ ∫|E|² dV, to round-off. Same microstrip as check 9, coarse mesh level (these properties hold on every mesh;
check 9 prints them for all levels).

**Result** (6 of 6 pass).

| Sub-check | Value | Target |
| --- | --- | --- |
| 10.1 lossy: max σ_max(S₅₀) − 1 | −6.0·10⁻⁴ | ≤ 10⁻⁶ |
| 10.2 lossy: max \|S − Sᵀ\| | 4.6·10⁻¹⁴ | < 10⁻⁶ |
| 10.3 lossy: energy identity, port power = dielectric loss | 1.5·10⁻¹² | < 10⁻⁶ |
| 10.4 lossless: max \|SᴴS − I\| | 3.2·10⁻¹⁴ | < 10⁻⁶ |
| 10.5 lossless: max σ_max(S₅₀) − 1 | 1.6·10⁻¹⁴ | ≤ 10⁻⁶ |
| 10.6 lossless: max \|S − Sᵀ\| | 2.7·10⁻¹⁴ | < 10⁻⁶ |

![Microstrip passivity](figures/m4_3d_passivity.png)
*Left: the passivity margin 1 − σ_max grows with frequency, as the dielectric loss does; it is smallest at 1 GHz.
Right: the identities hold at round-off, eight orders below the target.*

<a id="check-21"></a>
### Check 21. SI metrics: TDR, eye mask, NEXT/FEXT

**Why.** The design dashboard reports a TDR impedance profile, eye-mask margins and crosstalk. Each of these is a
post-processing step that can be wrong even when the S-parameters are right, so each is checked against a closed form.

**Reference.** Closed forms derived in the `si_metrics` docstring. The lines are lossless lines built with the
transmission-line model (check 14) from explicit L and C, so the reference values are known exactly.

**Result** (all pass).

| Sub-check | Reference | Value | Target |
| --- | --- | --- | --- |
| 21.1 TDR of a matched 50 Ω line | Z = 50 Ω for all t | 0 Ω | < 10⁻⁹ Ω |
| 21.2 TDR plateau behind a step to 75 Ω and 40 Ω | Z₂, from ρ = (Z₂ − 50)/(Z₂ + 50) | 4·10⁻¹⁶ (rel.) | < 10⁻⁶ |
| 21.3 TDR delays: first edge; round trip of a 3 cm section | 2l₁/v; 2l₂/v = 400 ps | 2.4·10⁻³ / 1.8·10⁻³ ps | < 0.1 ps |
| 21.4 measured rise time on a short, 20–80 % / 10–90 % | the stated 30 ps | 1.5·10⁻⁴ / 3.4·10⁻⁴ (rel.) | < 10⁻³ |
| 21.5 TDR creep of a lossy line | dρ/dt = (R/L − G/C)/4 | 0.67 % | < 1 % |
| 21.6 mask test, point in polygon | 4 of 10 test points strictly inside | exact | exact |
| 21.7 ideal channel, 16 Gb/s, hexagon mask | 0 violations, margin in (1, 1.667] | 0 violations, margin 1.66 | – |
| 21.8 closed eye (RC low-pass, τ = 2 UI) | violations, margin < 1 | 3103 violations, margin 2.4·10⁻⁴ | – |
| 21.9 NEXT in time, weak coupling | K_b [u(t) − u(t − 2T_D)], K_b = (k_L + k_C)/4 | 1.9 % | < 5 % |
| 21.10 FEXT in time | K_f l u′(t − T_D), K_f = −(k_L − k_C)/(2v) | 0.6 % | < 5 % |
| 21.11 NEXT / FEXT in frequency, 0–10 GHz | the same closed forms | 4.4 % / 0.9 % | < 5 % |
| 21.12 couplings halved: error ratio | ≤ 0.6 (first-order formulas) | 0.25 for all four | ≤ 0.6 |

The crosstalk formulas are first order in the coupling, so their error was expected to halve with the coupling. It
falls by 4 (21.12): the errors are O(k²). Reason: changing the sign of (k_L, k_C) swaps the even and odd modes, and
NEXT and FEXT are differences of the two modes' responses, hence odd functions of k; the first neglected term is k³.

**First failure (21.4), fixed.** The rise time first read 30.29 ps (20–80 %) and 30.66 ps (10–90 %), against 30 ps.
The crossings were read by linear interpolation between samples 0.28 σ apart; away from the inflection point that
error is second order, predicted 0.15 and 0.23 ps, the size observed. Fix: exact spectral oversampling (8× by
zero-padding the band-limited spectrum), which cut the error 64× as predicted. Target unchanged.

![SI metrics checks](figures/si_check21.png)
*TDR of impedance steps and of a lossy line on their closed forms; the ideal eye clears the mask, the RC eye does not;
NEXT and FEXT in time and frequency on the weak-coupling formulas (dashed).*

**What the dashboard adds, and its limits.** The dashboard (README, `examples/si_dashboard.py`) uses the
eddy-current R(f), L(f), C and G from the 2D solver, the causal Djordjevic–Sarkar dielectric and the quasi-TEM line
model. That line model has no dispersion (check 9 measured ε_eff +7.6 % at 20 GHz), so its loss and delay at the top
of the band are approximate. Its TDR reads 57.9 Ω on the 60 Ω neck-down because the 6 mm section is shorter than the
edge degraded by 5 cm of loss; for 50 Ω traces at spacing s = h over 10 cm, NEXT is +66 mV/V (classical value 66.0)
and FEXT −362 mV/V, where the classical lossless formula (−606) overestimates at this coupling. The impulse energy
before t = 0 is 8·10⁻⁹ (causality).

---

## The combiner story

The HFSS tutorial reports the |S₁₂| = |S₁₄| crossing at 19.94 GHz and −3.09 dB (aluminium walls, adaptive mesh,
Max ΔS = 0.005). Max ΔS = 0.005 on one S entry corresponds to about ±51–56 MHz on the crossing and ±45 MHz on the
|S₁₁| minimum; HFSS also reads a 10 MHz frequency grid.

| Source | Walls | Crossing | Uncertainty | Level |
| --- | --- | --- | --- | --- |
| HFSS tutorial | Al | 19.94 GHz | ≈ ±51–56 MHz (Max ΔS), 10 MHz grid | −3.09 dB |
| 2D reference (check 17) | PEC | 19.8857413 GHz | ± 0.3 kHz (converged to < 1 kHz) | −3.05252 dB |
| 2D reference (check 17) | Al | 19.8833256 GHz | < 1 MHz | −3.08854 dB |
| our 3D, uniform mesh 0.4 mm | PEC | 19.929 GHz (+43.5 MHz) | Richardson bound 34 MHz | – |
| our 3D, corner-graded 0.4 mm (check 12) | PEC | +12.4 MHz from reference | bound 9.9 MHz | ref. + 0.0011 dB |
| our 3D, corner-graded (check 13) | Al | 19.8957 GHz | ± 0.010 GHz | −3.0893 dB |
| our 3D, second order, 0.4 mm (check 20) | PEC | 19.8856422 GHz (−0.10 MHz) | order 3.2 | ref. + 1.5·10⁻⁶ dB |
| our 3D, second order, 0.4 mm (check 20) | Al | 19.8832801 GHz (−46 kHz) | – | −3.08857 dB |

**What happened.** The first 3D result on uniform meshes (19.929 GHz) agreed with HFSS (19.94 GHz) to about 0.06 %.
That looked like a validation. The independent 2D reference showed that both were too high, by 43 MHz and 57 MHz:
the agreement was a coincidence. The 3D Richardson bound (34 MHz) did not contain the true value.

**HFSS judged fairly.** HFSS's difference from the aluminium reference (56.7 MHz) is about 1.0–1.1 times its
single-entry tolerance and within the worst case (both entries, 102–112 MHz). Its level, −3.09 dB, matches the
reference to 0.0015 dB. HFSS is consistent with its own stated accuracy.

**Corner grading.** The error comes from the eight 270° corners, where the field is singular. Refining to h/4
within a distance h of those corners cuts the crossing error 3.5× (43.5 → 12.4 MHz at 0.4 mm), but does not restore
order 2 for the crossing frequency (check 12.19).

**Second-order elements.** With second-order elements and a power-law corner grading of fixed radius (check 20),
the crossing error falls from +8.99 MHz at h = 1.131 mm to −0.10 MHz at 0.4 mm (observed order 3.2), within
0.1 MHz of the 2D reference; with aluminium walls the crossing is 46 kHz from the aluminium reference. First-order
elements stay at +12.4 MHz on the same finest h. The one blemish is the sign change of the error between 0.8 and
0.566 mm, traced to the single element layer in z (check 20.1).

![Combiner crossing-frequency error vs mesh size, aluminium walls](figures/combiner_convergence_vs_reference.png)
*Crossing-frequency error against the aluminium-wall 2D reference (converged to < 1 kHz), all with aluminium walls as
in the HFSS tutorial, on a symmetric-logarithmic axis. First-order elements stall at 12–43 MHz; second-order elements
with corner refinement reach −46 kHz. HFSS: +57 MHz, with its one-entry and worst-case Max ΔS tolerance.*

---

## Lessons learned

- **Energy-based quantities converge faster than pointwise ones.** The capacitance from the stored energy converges
  as h²; from the surface flux of the gradient, only as h (check 1). The same holds for the port current (check 5).
- **Unitarity and reciprocity cannot detect a conj(S) sign error.** A wrong sign in the port term returns exactly conj(S),
  which is still unitary, reciprocal and passive. Only checks that compare phases (6, 8, 12) catch it.
- **Error bounds from extrapolation can underestimate.** On the combiner, two Richardson-type bounds (34 MHz uniform,
  9.9 MHz graded) did not contain the reference (check 12.15). An independent reference was the only way to know.
- **An apparent agreement with a commercial solver can be a coincidence.** Both our first 3D result and HFSS were too
  high; they agreed by chance.
- **Floating-point cancellation can hide in a constraint.** At 20 GHz the 1 A current constraint cancels about five digits;
  mixed-precision refinement fixed it without touching the target (check 4.5). The first guess (round-off in the matrix
  product) was tested and refuted before the fix.
- **The physics can find a documentation error.** The port numbering in a study note was wrong; with it |S₁₁| had no
  minimum in the band, which led back to the tutorial's screenshots.
- **Some failures are the reference's fault, and that must be shown, not assumed.** The Nyquist-bin term (check 15.4)
  and a test reference using β₁ twice (check 6) were bugs in the tests; each was corrected with the target unchanged
  and the old comparison still printed.
- **A quasi-static line model cannot verify a full-wave solver at 20 GHz.** On 0.5 mm FR-4 the static RLGC model
  misses the quasi-TEM dispersion (ε_eff +7.6 % at 20 GHz) and differs from the full-wave line model by 0.153 dB on
  20 mm, so the plan's 0.1 dB target could not be met by any solver; the like-for-like full-wave line model agrees
  with the 3D result to 0.002 dB (check 9.1). The reference must contain the same physics as the solver it judges.
- **Orders need nested meshes.** On unstructured meshes, mesh-to-mesh noise can mask an h⁴ rate (checks 18.6, 18.7, 12.19).

---

## How to rerun

Every check is a standalone script. Create the environment and run any check from the repository root as shown in
the README's [Run it](README.md#run-it) section, for example `python checks/check_01_coax.py`. Each script prints
one `CHECK` line per sub-check with its value, target and PASS/FAIL, and writes its numbers to `out/check_NN.json`.
The 2D checks run in under 4 GB; the 3D checks need 3–6 GB, and the longest (12 and 17) take 24–36 minutes on a
6-core workstation.
