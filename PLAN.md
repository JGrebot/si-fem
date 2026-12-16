# Signal-integrity FEM solver: plan

Goal: in about one week, with Claude, a small but **verified** solver chain for
signal integrity (SI): quasi-static RLGC extraction with skin effect, 2D
waveport modes, a 3D frequency-domain FEM solve, and S-parameters written to a
Touchstone file.

Written 14 December 2026. Status on 16 December 2026: every milestone below is done; results are in `RESULTS.md`
and `VERIFICATION.md`.

## Rules

- A milestone is done only when its checks in the table below pass, run from a
  script, with the numbers recorded in `RESULTS.md`. Never loosen a tolerance to
  make a check pass; record failures and their diagnosis.
- Every test and simulation runs on the desktop (ssh host `desktop`, 6 cores,
  15 GB) through `sh tools/remote.sh python ...`, which applies the memory cap
  (`tools/limit.sh`, copied from helmholtz-waveguide; default 4000M there,
  `MEM=8000M` to raise for 3D). Keep 3D meshes under about 300k unknowns.
- Git: `docs/` (vendor copyrighted material, primer) is never committed.
  Agents follow `BRIEF.md`; the orchestrator commits after rerunning checks.
- **Comparisons with HFSS (user's rule, 15 Dec):** whenever a result can be compared with HFSS, aim to match it very
  closely. That means replicating the HFSS model exactly (geometry, materials and wall conductivity, boundaries,
  symmetry, port definitions and numbering, integration lines, frequency grid), converging our own answer well beyond
  HFSS's adaptive tolerance (Max Delta S), and stating both uncertainties next to the difference. It never means
  tuning our model to land on the HFSS number. Combiner tutorial settings: aluminium finite-conductivity boundary on
  bottom and side faces (sigma = 3.8e7 S/m), perfect-E symmetry plane on top, 15 passes, Max Delta S = 0.005,
  discrete sweep 19.5-20.4 GHz step 0.01 GHz.
- The user must be able to explain every formulation: each
  module starts with a docstring that derives what it solves.
- Reuse is allowed and should be said: `~/dev/helmholtz-waveguide/fem_mode_solver.py`
  (2D Lee–Sun–Cendes edge-element mode solver) and `electrostatics.py` are the
  user's own verified code.

## Environment (M0)

New conda env `sifem` from conda-forge: python 3.12, numpy, scipy, matplotlib,
gmsh (Python API, for meshes), meshio, scikit-rf (Touchstone I/O and network
algebra). Optional reference solver: openEMS (free FDTD; check the Ubuntu
package `openems` or build from source; skip if it takes more than an hour).

## Milestones

### M1. Quasi-static RLGC of a 2D cross-section

Per-unit-length matrices for one line (coax, microstrip) and a coupled pair.

- **C, G:** Laplace FEM (P1 triangles, Gmsh mesh), conductors at fixed
  potential, capacitance matrix from conductor charges; G from the loss tangent
  (complex permittivity).
- **L (external):** from the air-filled capacitance, L = mu0 eps0 C0^-1 (TEM).
- **R(f), L_int(f):** 2D eddy-current equation for A_z inside and around the
  conductors, -div(mu^-1 grad A) + i omega sigma A = J, with the net current of
  each conductor imposed; Z(f) = R + i omega L from the solution.
- **Output:** table of R, L, G, C against frequency; Z0(f) and gamma(f).

### M2. 2D waveport modes

Port eigenmodes and characteristic impedance on a port cross-section (reuse or
adapt `fem_mode_solver.py`). Normalisation suitable for S-parameters
(power-normalised modes, a stated impedance definition: power-current or
power-voltage).

### M3. 3D frequency-domain FEM

Curl-curl equation for E with lowest-order Nédélec elements on tetrahedra
(Gmsh), PEC walls, waveport boundary conditions from M2, sparse direct solve
(scipy `splu`), frequency sweep, S-matrix extraction, Touchstone `.s2p` output.

### M3b. 20 GHz waveguide combiner (HFSS tutorial case)

The four-port WR42 quadrature hybrid of the Ansys tutorial "Getting Started
with HFSS: 20 GHz Waveguide Combiner", as analysed in
`docs/vendor/notes/hfss_waveguide_combiner.pdf` (geometry: appendix A, 24
vertices in mils; half model of height 85 mil with a PEC (perfect-E) symmetry
plane at mid-height, since the TE10 field is normal to it). Gmsh prism mesh, four
TE10 waveports, PEC walls, discrete sweep 18-22 GHz, `.s4p` output; then
superposition of port solutions (ports 2 and 4 driven 90 degrees apart) and a
field map. Stage 2 (with M5): surface-impedance walls (aluminium) for the
insertion loss. HFSS values are a vendor result, not an exact reference: we
converge our own answer under refinement first, then report the difference.

### M4. SI demonstration

A microstrip line (and, if time allows, a via or a line discontinuity), swept
1-20 GHz:
- S-parameters from M3 against the transmission-line model built from the M1
  RLGC table;
- passivity (largest singular value of S <= 1) and reciprocity checks;
- a simple eye diagram: PRBS bit stream through the channel impulse response
  (inverse FFT of S21), own code.

### M5. Stretch (only if M1-M4 pass)

Low-frequency breakdown of the curl-curl system: show it, then fix it
(tree-cotree gauge or an A-phi formulation); or a surface-impedance boundary
condition for conductors; or a cross-check against openEMS.

## Checks to pass

| # | Check | Reference | Target |
| --- | --- | --- | --- |
| 1 | Coax C and L per unit length | 2 pi eps / ln(b/a), mu / (2 pi) ln(b/a) | rel. error < 1e-3, order 2 under refinement |
| 2 | Microstrip Z0, eps_eff | Hammerstad–Jensen closed forms | within the formulas' stated accuracy (~1 %) |
| 3 | Round wire internal impedance R(f), L_int(f) | exact Bessel form Z = k J0(ka) / (2 pi a sigma J1(ka)) | rel. error < 1e-2 from DC to a/delta = 20 |
| 4 | Skin-effect limits | DC: R = 1/(sigma A); high f: R ~ sqrt(f) | slope 0.5 +- 0.02 on log-log |
| 5 | Rectangular waveguide TE10 and coax TEM port modes | exact k_c; Z0 = 60/sqrt(eps_r) ln(b/a) | rel. error < 1e-3 |
| 6 | Empty waveguide section in 3D | S21 = exp(-i beta L), S11 = 0 | abs. error < 1e-2, decreasing with h |
| 7 | Lossless energy conservation and reciprocity | abs(S11)^2 + abs(S21)^2 = 1, S12 = S21 | < 1e-6 (round-off of the solve) |
| 8 | Dielectric step in a waveguide | mode matching (`helmholtz-waveguide/eme.py`) or the exact single-mode formula | abs. error in S11 < 1e-2 |
| 9 | Microstrip line: 3D FEM against the RLGC line model | M1 + telegrapher equations | abs(S21) within 0.1 dB, 1-20 GHz |
| 10 | Passivity over the sweep | sigma_max(S) <= 1 | no violation beyond 1e-6 |
| 11 | Combiner, PEC walls: unitarity and reciprocity of the 4x4 S | S^H S = I, S = S^T | < 1e-6 |
| 12 | Combiner hybrid behaviour, converged under refinement | HFSS tutorial: abs(S12), abs(S14) cross near 19.94 GHz at -3.09 dB (lossy walls); abs(S11) minimum near 20.04 GHz; phase(S12) - phase(S14) = +90 deg with the note's port numbering and e^{+jwt} (sign checked, not only the magnitude) | crossing frequency and S11 minimum within 0.5 % of HFSS; report the dB value |
| 13 | Combiner wall loss (with M5 surface impedance) | perturbation estimate from the PEC field (power-loss method) and the note's ~0.03 dB | rel. difference < 10 % against the perturbation estimate |
| 14 | Transmission-line model (M4) | lossless matched line S21 = exp(-j beta l); quarter-wave transformer; cascade l1 + l2 = l; even/odd = matrix line; low-loss alpha | round-off (1e-12) or closed form; targets fixed in the script before running |
| 15 | Time-domain channel (M4) | ideal delay line (open eye); RC low-pass step response; PRBS7 period 127; Parseval; peak-distortion eye <= simulated eye | targets fixed in the script before running |
| 16 | Surface-impedance walls (M5): lossy WR42 | closed-form TE10 conductor attenuation (Pozar), power-loss perturbation from the PEC field | targets fixed in the script before running |
| 17 | Combiner, independent 2D H-plane reference (exact reduction: E = E_z(x,y) z) | P2/P3 FEM with multimode modal port conditions, converged (crossing frequency to < 1 MHz); 3D error vs reference decreasing with h; HFSS compared like for like (aluminium walls) with both uncertainties | targets fixed in the script before running |
| 18 | Second-order Nedelec elements in 3D | element exactness; empty WR42 phase order; slab exact; unitarity; lossy alpha vs Pozar; cost vs first order | targets fixed in the script before running |
| 19 | Second-order port modes (2D) | WR42 cut-offs and beta (order ~4), coax TEM, LSM10 exact root | targets fixed in the script before running |
| 20 | Combiner with second-order elements | 2D reference (check 17): crossing, level, phase, abs(S11) minimum; HFSS as information | crossing error < 2 MHz at the finest affordable level and decreasing (fixed in the script) |
| 21 | SI metrics for the design dashboard (TDR, eye mask, NEXT/FEXT) | closed forms: matched-line TDR, impedance-step reflection, delay 2l/v, ideal-channel mask, weak-coupling backward/forward crosstalk | targets fixed in the script before running |

Note (independent review, 15 Dec): a sign error in the waveport term returns exactly conj(S), which is still
unitary, reciprocal and passive. Checks 7, 10 and 11 cannot detect it; checks 6, 8 and 12 must compare phases
(complex values), and they are the tests of the e^{+jwt} convention.

## Definition of done

`RESULTS.md` with every check (number, target, PASS/FAIL), one figure per
milestone, a README readable in two minutes, and the repository public on
github.com/JGrebot.
