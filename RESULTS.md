# Results

Every check of `PLAN.md`, run from `checks/` on the desktop (`sh tools/remote.sh python checks/check_NN_*.py`).
Numbers are copied from the script output; failures stay listed with their diagnosis.

| # | Check | Value | Target | Status | Date |
| --- | --- | --- | --- | --- | --- |
| 9 | 3D microstrip (FR-4, 20 mm, PEC strip, same 5 x 2.5 mm box in 2D and 3D) vs static RLGC line (B) and full-wave line from portmodes (C), 1-20 GHz, 50 ohm via Z_pi (`checks/check_09_microstrip_3d.py`, 3 mesh levels) | abs(S21) vs full-wave line 0.0019 dB; complex S21 1.6e-2; vs static RLGC line 0.155 dB (the static and full-wave line models alone differ by 0.153 dB: quasi-TEM dispersion, eps_eff +7.6 % at 20 GHz); S11 1.03e-2; phase 1.09 deg; port Zc 1.2 %; propagation 1.10e-2 (all decreasing with h) | 0.1 dB (plan) vs static; 0.02 dB vs full-wave; 2e-2; 1e-2; 1 deg; 1 %; 1e-2 | 5/10 PASS; FAIL 09.1 (model-limited), 09.4-09.7 (narrow misses) | 2026-12-16 |
| 10 | Passivity and reciprocity of the microstrip S over the sweep (`checks/check_10_passivity.py`) | lossy: sigma_max(S_50) - 1 = -6.0e-4, S - S^T 4.6e-14, exact discrete energy identity (port power = dielectric loss) 1.5e-12; lossless: unitarity 3.2e-14, sigma_max - 1 = 1.6e-14 | 1e-6 | PASS (6/6) | 2026-12-16 |
| 21 | SI metrics for the design dashboard (`checks/check_21_si_metrics.py`, 21 sub-checks) | TDR: matched line 0 Ohm, impedance-step plateau 4e-16, delays 2.4e-3 / 1.8e-3 ps, rise time 1.5e-4 (20-80) / 3.4e-4 (10-90), lossy-line creep 0.67 %; mask: ideal channel 0 violations, RC eye fails; weak-coupling NEXT/FEXT in time 1.9 % / 0.6 %, in frequency 4.4 % / 0.9 % (errors O(k^2)) | fixed before the run (1e-9 ... 5e-2) | PASS (21/21) | 2026-12-16 |
| 20 | Combiner with second-order elements, power-law corner grading (fixed radius), one z-layer, h = 1.131 / 0.8 / 0.566 / 0.4 mm, up to 422k unknowns (`checks/check_20_combiner_p2.py`) | crossing error vs 2D reference +8.99, +0.91, -0.04, -0.10 MHz (LS order 3.2; order 1: +12.4 MHz); level 1.5e-6 dB; phase 4e-4 deg; abs(S11) minimum -0.10 MHz; aluminium crossing -46 kHz, level 3e-5 dB; Al-PEC shift -2.362 vs -2.416 MHz; unitarity 2e-14; peak 3.1 GB | crossing < 2 MHz and decreasing; order >= 3; level < 0.002 dB; phase 0.05 deg; S11 min 2 MHz | 7/8 PASS; FAIL 20.1 (decreasing clause only); 20.9 is information, no target | 2026-12-16 |
| 18 | Second-order Nedelec elements in 3D (first kind, 20 DOFs, hierarchical) (`checks/check_18_nedelec2.py`, 13 sub-checks) | element tests exact to <= 3e-13 (K D = 0, tangential continuity, trace = 2D port space); empty WR42 1.2e-4 at h = 0.8 mm, but order only 2.26 on unstructured meshes; nested Kuhn meshes order 4.30; slab 2.0e-4; unitarity 1.3e-13; Cu alpha vs Pozar 0.026 % (order 1: 1.34 %); LU at equal accuracy 2.6 % of order 1 | element 1e-12; empty guide < 1e-3 and order >= 3; slab 1e-3; alpha 0.5 %; cost < 0.2 | 11/13 PASS; FAIL 18.6, 18.7 | 2026-12-16 |
| 19 | Second-order port modes (2D Lee-Sun-Cendes, degree-2 edge + P2) (`checks/check_19_portmodes2.py`, 13 sub-checks) | WR42 TE10 k_c 2.4e-11 (order 4.00); TE20/TE01 1.5e-9 / 1.3e-9 (order 3.99 / 3.98); Z_pv 8.6e-10; lossy TE10 6.8e-12; LSM10 6.7e-9 (order 3.96); orthogonality 1e-16; coax Z0 1.5e-4 | rel. 1e-8 (TE10), 1e-7, 1e-6; order >= 3.5; coax 1e-4 | 12/13 PASS; FAIL 19.13 | 2026-12-16 |
| 11 | Combiner, PEC walls, tutorial port numbering (`checks/check_11_combiner_unitarity.py`, 91 points 19.5-20.4 GHz) | unitarity 1.3e-14, reciprocity 8.6e-15, passivity 5.8e-15 | < 1e-6 | PASS | 2026-12-16 |
| 12 | Combiner hybrid behaviour, corner-graded meshes h = 1.13 / 0.8 / 0.566 / 0.4 mm (up to 457k edges) (`checks/check_12_combiner_hybrid.py`, 19 sub-checks) | against the 2D reference (check 17): crossing +12.4 MHz (6.2e-4), level 0.0011 dB, phase 0.033 deg, abs(S11) minimum +1.5 MHz; against HFSS: crossing -0.21 %, abs(S11) minimum -0.15 %; quadrature +89.82 deg; superposition P1 = 1.980 of 2 W | reference: < 1e-3 rel., 0.01 dB, 0.5 deg; HFSS: 0.5 % | 16/19 PASS; FAIL 12.11, 12.15, 12.19 | 2026-12-16 |
| 13 | Combiner with aluminium walls, the HFSS model (`checks/check_13_combiner_wall_loss.py`) | wall loss lossy vs perturbation 3.9 % / 2.7 %; crossing 19.8957 +- 0.010 GHz (HFSS 19.94: 0.86 x HFSS tolerance; reference 19.8833: 6.2e-4); abs(S11) min 20.0074 GHz; level -3.0893 dB (HFSS -3.09, reference -3.0885); Al-PEC shift -2.42 MHz / -0.0367 dB vs reference -2.42 / -0.0360 | 10 %; HFSS tolerance; 1e-3 rel.; 0.01 dB | PASS (12/12) | 2026-12-16 |
| 17 | Combiner, independent 2D H-plane reference (`checks/check_17_combiner_2d_reference.py`; exact reduction E = E_z(x,y) z; P2/P3 Lagrange, corner-graded meshes, 10-mode ports). Self-tests: straight WR42 P3 2.6e-11 (order 6.1); iris vs own mode matching 1.2e-8; unitarity 2e-15; lossy-wall alpha vs Pozar 2.6e-4 | crossing abs(S12) = abs(S14): PEC 19.8857413 GHz +- 0.3 kHz, -3.05252 dB, phase +89.856 deg; aluminium 19.8833256 GHz, -3.08854 dB; abs(S11) minimum 20.00814 GHz (PEC), 20.00592 GHz (Al); 3D (uniform meshes) error +82.8, +67.6, +60.4, +43.5 MHz, monotone | uncertainty < 1 MHz; phase positive within 5 deg; 3D error monotone in h | PASS | 2026-12-16 |
| 16 | Surface-impedance (Leontovich) walls, WR42 L = 40 mm, Cu and Al, 18-26 GHz (`checks/check_16_lossy_guide.py`, 4 meshes up to 91k edges) | alpha vs Pozar closed form: Cu 1.34 %, Al 1.33 % (errors 6.1, 3.6, 2.2, 1.3 %: order 2.2); two-length extraction 1.35 %; delta beta = alpha_c to 1.34 %; power-loss perturbation vs lossy solve 1.1 %; energy identity 1.3e-11; S - S^T 3e-14; passive; PEC path bit-identical | 2 % and decreasing; 2 %; 3 %; 10 %; 1e-6 | PASS | 2026-12-15 |
| 3 | Round-wire internal impedance R(f), L_int(f) vs exact Bessel form, Cu a = 0.5 mm, DC to a/delta = 20 (`checks/check_03_round_wire.py`, graded mesh, 4 levels up to 172k nodes) | max rel. error R 2.3e-4, L_int 3.2e-4; orders 1.95 / 1.97; discrete power identity 2e-13 | < 1e-2 | PASS | 2026-12-15 |
| 4 | Skin-effect limits (`checks/check_04_skin_limits.py`): wire DC R and L_int = mu0/8pi; high-frequency slope; microstrip DC loop R; discrete power identity on a 385k-node microstrip grid at 20 GHz | DC R 1.6e-6, L_int 2.8e-5; slope 0.4914 over a/delta 20-40 (exact Bessel slope there 0.4910); microstrip DC R 1.6e-14; power identity 3.7e-12 (with mixed-precision refinement) | DC < 1e-3; slope 0.5 +- 0.02; identity < 1e-10 | PASS | 2026-12-15 |
| 6 | Empty WR42, L = 30 mm, 18-26 GHz, complex S21 vs exp(-j beta L) (`checks/check_06_empty_guide.py`, 4 meshes up to 128k edges) | max abs(dS21) 8.1e-3, max abs(S11) 1.6e-3; orders 3.2, 2.3, 2.3 (S21); de-embedding and Touchstone round trip exact | < 1e-2, decreasing with h | PASS | 2026-12-15 |
| 7 | Energy conservation and reciprocity (`checks/check_07_energy_reciprocity.py`): asymmetric eps-6 block + PEC post 2-port, 3-port H-plane tee, lossy block | max abs(S^H S - I) 2.7e-14; max abs(S - S^T) 8.7e-15; lossy: reciprocal 2.6e-15, sigma_max - 1 = -1.5e-3 | < 1e-6 | PASS | 2026-12-15 |
| 8 | eps_r 4 slab (3 mm) in WR42, complex S vs exact transmission-line formula (`checks/check_08_dielectric_step.py`); PEC half-height and PMC half-width models; rotated model; lossy slab tan d 0.02 | S11 6.9e-3, S21 8.7e-3; half models 5.7e-3 / 3.0e-3; rotated vs unrotated 1.6e-14; lossy 8.2e-3 | < 1e-2 | PASS | 2026-12-15 |
| 14 | Transmission-line model (`checks/check_14_tline_model.py`, 21 lines): matched line, quarter-wave closed form, three routes to S (own, ABCD, scikit-rf), unitarity/reciprocity, cascade l1+l2, even/odd vs coupled 4-port, plane shift; low-loss alpha | worst 3.5e-14; low-loss alpha error equals the derived (a-b)^2/8 to 4.5e-5, order 2.000 | 1e-12; 1 %, order 2 +- 0.02 | PASS | 2026-12-15 |
| 15 | Time-domain channel (`checks/check_15_eye.py`, 17 lines): PRBS7/15 period and run lengths; Parseval; RC low-pass energy and step response via IFFT; ideal-delay eye; peak-distortion eye <= simulated eye | exact; 0; 2.7e-11; step 2.03e-3 (= predicted dt/(pi^2 tau), order 1.000); delay waveform 2.7e-13 V, eye 1 - 3.9e-5; PDA margin +0.0073 V | exact; 1e-12; 1e-8; 3e-3; 1e-9, 1e-3; >= 0 | PASS | 2026-12-15 |
| 1 | Coax C, L, G, Z0 per unit length (`checks/check_01_coax.py`, 18 sub-checks: 15 independent, 3 consistency). Homogeneous coax (b/a = 3.5, eps_r 2.1, tan d 2e-4) and layered lossy coax (eps 4 / tan d 0.02 and 2.1 / tan d 1e-3): concentric layers (exact series) and half-and-half split (exact parallel) | homogeneous C: FEM part 2.3e-5 at the finest mesh (net 3e-8 is a cancellation with the polygon part); layered C, G, L within 4.1e-8; FEM-part orders 1.99-2.02 for C and G | < 1e-3; order >= 1.8 (FEM part) | PASS | 2026-12-15 |
| 2 | Microstrip, t = 0, eps_r 4.4, w/h = 0.5 / 1 / 2, against Hammerstad-Jensen (`checks/check_02_microstrip.py`) | Z0 (air) 2.5e-7 / 1.3e-6 / 3.0e-6; eps_eff 8.2e-4 / 4.6e-4 / 2.4e-4; Z0 4.1e-4 / 2.3e-4 / 1.3e-4 | the formulas' own accuracy: Z0 (air) 1e-4 (w/h <= 1), 3e-4 (above); eps_eff 2e-3; Z0 their sum | PASS | 2026-12-15 |
| 5 | Port modes (`checks/check_05_port_modes.py`, 36 sub-checks: 21 independent, 15 consistency): WR42 TE10/TE20/TE01, impedances, half models, coax TEM; lossy TE10, lossy coax, slab-loaded WR42 (exact LSM10 root), unconjugated orthogonality | worst rel. error 3.3e-5 (TE01 k_c), O(h^2); lossy TE10 beta 1.5e-6 (order 2.02, Im beta < 0); lossy coax Z_pv 1.6e-6; LSM10 1.3e-6 (order 1.87); orthogonality 8.5e-17 | rel. < 1e-3; order >= 1.8 | PASS | 2026-12-15 |

Notes on check 5:
- Z0 of the coax uses eta0/(2 pi) = 59.958 Ohm, not the rounded 60 of the plan table (that rounding alone is 7e-4).
- The current for Z_pi is Ampere's law averaged over a family of loops (`current_weighted`, O(h^2)); a single closed loop does not converge (errors 1.5e-3, 8.4e-4, 1.4e-3 under refinement), because the normal derivative of a P1 field is only O(h) pointwise.
- Below 1 MHz the shift-invert eigen-solve loses accuracy (3e-3 at 100 kHz, no mode below 10 kHz): a low-frequency breakdown, candidate topic for M5.

Notes on checks 1-2:
- Check 1: the net C error converges faster than h^2 because the FEM error (C_h is an upper bound, +) and the polygonal
  approximation of the circles (-) nearly cancel; each part is checked separately at order 2. C from the surface flux
  of the P1 gradient converges only at order 0.9 (shown, not used): the energy/reaction charge is the right one.
- Check 2: values are Richardson-extrapolated over three meshes (observed orders 1.92-2.07; extrapolation
  uncertainty <= 1e-4); the finest mesh alone gives Z0 (air) 1.1e-4 at w/h = 0.5, at the edge of its 1e-4 target.
  Box truncation (grounded vs zero-flux walls at 640 h) <= 8e-6. Hammerstad-Jensen accuracies as quoted in the QUCS
  technical notes (https://qucs.sourceforge.net/tech/node75.html); the 1980 paper itself was not consulted.
- Not yet checked: thick strips against a reference; R(f) and L_int(f) (checks 3-4).

Independent review (15 Dec 2026, M1 and M2; no bugs found, all numbers above reproduced):
- Check 1: sub-checks 1.1-1.4 are one test (L = mu0 eps0/C0 and G = omega tan d C exactly for one dielectric);
  the representative accuracy of C is the FEM part, 2.3e-5 at the finest mesh, not the 3e-8 net error (cancellation).
  G with several dielectrics is not yet tested: being added (layered coax, exact).
- Check 5: about 10 of the 26 sub-checks are independent verifications; the others hold by construction
  (discrete TEM beta exact on any mesh, Z_pi = Z_pv for TEM, normalisation and phase enforced by the code, mirror
  meshes). Stronger sub-checks being added: lossy TE10, lossy coax, slab-loaded guide (LSM10), modal orthogonality.
- The low-frequency loss of accuracy of the mode solver grows as f^-2: the classical curl-curl breakdown (gradient
  null space), confirmed; the docstring's explanation (zero phi block) is to be corrected.

Notes on checks 14-15:
- 15.4 failed on its first run (4.07e-7 against 1e-8): the reference ignored that the Nyquist bin of a real signal
  must be real (irfft drops Im H at Nyquist, energy df (Im H_K)^2, computed by hand = 4.069e-7, the observed error).
  The reference was corrected; the target was not changed; the uncorrected comparison is still printed.
- The FR-4 demo (`python -m sifem.channel`) uses a placeholder conductor loss R_dc sqrt(1 + j f/f_d) until the
  eddy-current R(f) table is plugged in; it underestimates the loss (no ground-plane loss, edge crowding, roughness).
  Djordjevic-Sarkar dielectric: impulse-response energy before t = 0 is 4.7e-10, against 1.9e-7 with constant tan d.

Hardening (15 Dec, after the review): check 1 gains exact layered lossy coax tests (first real test of G with
mixed loss tangents and of L independent of the dielectric); orders are measured on the FEM part because the net G
error changes sign under refinement (+2.0e-6, -7.1e-7, +7.4e-8). Check 5 gains lossy and inhomogeneous modes;
sub-checks that hold by construction are printed as CONSISTENCY. check_01 uses private helpers of mesh2d
(`_build`, `_uniform_size`): a public `layered_coax` builder is a pending clean-up.

Notes on checks 3-4 (eddy currents):
- Z_int of the wire is computed from the loss and magnetic energy inside the wire (Poynting through r = a); the
  alternative (subtract mu0/2pi ln(b/a)) is printed and is about 4x less accurate.
- 4.5 first failed (1.2e-9 against 1e-10). The orchestrator's guess (round-off in A^T K A) was tested and refuted:
  element-wise long-double evaluation gave the same 1.2e-9. Real cause: at 20 GHz the imposed current (1 A) is the
  difference of two terms of about 7e4 A (strip; 5e4 A ground), so about five digits cancel (corrected 16 Dec by the
  Chapter 5 agent's measurement and a hand estimate G u ~ sigma w t omega A; the first report said 2e9 A, nine digits).
  The relative error of R is further amplified because R is only about 1e-3 of |Z| at 20 GHz.
  Fix: mixed-precision iterative refinement (residuals in long double from element matrices); target unchanged; the
  unrefined values are still printed. The Joule-loss R was the accurate one (the voltage-drop R was off by 1.1e-6,
  far below the 3.8e-3 discretisation error), so the RLGC table is unaffected.
- Microstrip RLGC(f) table for M4: `out/m1_rlgc_microstrip.npz` / `.csv` (regenerate with check 4): R = 0.51 Ohm/m
  at DC, 8.8 at 1 GHz, 39.6 at 20 GHz (75 % strip, 25 % ground); slope 0.502 over 5-20 GHz.

Notes on checks 6-8 (3D FEM):
- Checks 6 and 8 compare complex S (phase included): they are the tests of the e^{+jwt} convention. The review's
  conj(S) concern was tested on its own geometry: the 3D solver converges to S (abs(S11 - S11_exact) 2.2e-3, abs(S21 - S21_exact) 8.1e-3 at h = 0.5 mm), not to conj(S) (0.57 and 1.88).
- Check 7 tests the implementation, not accuracy: S = S^T and unitarity hold on every mesh for a complex-symmetric
  lossless system.
- First-run fixes, targets unchanged: 08.3 (half-height model had only ~5 elements across b/2 at the shared h;
  the half models now get one finer mesh level) and 06.3 (the test reference used beta1 twice; the helper was right).
- The check-8 orders at the finest pair (1.33-1.47) are orders of a max over the band whose worst frequency moves;
  per-frequency orders from one more level were about 2.6. Band 18-26 GHz (WR42 band), not the plan's 15-25.
- Cost: 128k edges -> LU 1.1e8 entries, 2.3 GB, about 1 min per frequency (one core).

Notes on check 16 (M5, surface-impedance walls): Z_s = (1+j) sqrt(w mu0 / 2 sigma) enters as a natural boundary term
(j w mu0 / Z_s) times the tangential face mass matrix; the matrix stays complex symmetric. Port modes on faces that
border a lossy wall are the PEC modes (effect on S11 measured <= 4e-5). Without impedance walls the solver is
bit-identical to the previous version (checked up to 69k edges and by checks 07, 08; the 128k-edge level of check 06
was not rerun under the 3000M cap). Targets were set before the first run; it passed first time.

Notes on check 17 (2D reference for the combiner):
- It shows that the uniform-mesh 3D result (19.929 GHz) and HFSS (19.94 GHz, aluminium) are both too high, by
  43 MHz and 57 MHz; their apparent agreement was a coincidence. HFSS's difference (56.7 MHz) is about 1.0-1.1 times its
  single-entry tolerance (Max Delta S = 0.005 on one S entry corresponds to 51-56 MHz on the crossing) and within the
  worst case (both entries, 102-112 MHz); its level -3.09 dB matches the reference
  -3.0885 dB to 0.0015 dB. The earlier 3D Richardson bound (34 MHz) did not contain the true value.
- 17.8 was changed after the smoke run to match its documented target (written before running): only the abs(S11)
  minimum must be interior to the band; abs(S22) has no minimum in 18.9-21 GHz.
- Aluminium walls: side walls as a Robin condition, floor as an exact one-impedance-wall parallel-plate profile;
  neglected TE_z correction of relative size abs(Z_s)/eta0 ~ 1e-4 on the loss (about 4e-6 dB).
- The 3D values used for 17.9 are built into the script (out/ is not shipped to the desktop).

Docstring corrections (16 Dec): eddy.py section 5 (sign slip in H_phi; final formula and code unaffected) and section 7
(five digits of cancellation, not nine); portmodes.py section 3 (low-frequency loss of accuracy is the curl-curl
gradient null space, not the zero phi block); mesh2d.py polygon-error wording and a public `layered_coax` builder used
by check 1. Checks 1, 3, 4, 5 give identical CHECK lines before and after.

Notes on checks 11-13 (combiner):
- Port numbering follows the Ansys tutorial screenshots (pp. 5-13 to 5-16): port 1 at x = -944 mil, y < 0; port 3 at
  x = -944, y > 0; ports 2 and 4 at x = 1562 mil. The study note's figure (docs/, not in the repo) has the two ends
  swapped; with its numbering abs(S11) had no minimum in the band (old 12.3/12.4 failures).
- Accuracy is now measured against the 2D reference (check 17); HFSS is reported with its own tolerance: Max Delta S =
  0.005 is about +-50 MHz on the crossing and +-45 MHz on the abs(S11) minimum; HFSS also reads a 10 MHz grid.
- Corner grading (h/4 within h of the eight 270-degree corners) cuts the crossing error 3.5x (43.5 -> 12.4 MHz at
  0.4 mm) but does not restore order 2 for the crossing frequency.
- FAIL 12.11: arm-3 field 0.66 % of peak against HFSS's "< 0.6 %" (HFSS: lossy walls, its own mesh; ours PEC).
- FAIL 12.15: the Richardson-type bound (9.9 MHz) does not contain the reference (12.4 MHz away): the bound underestimates.
- FAIL 12.19: crossing-error order 0.97 on the two finest graded levels (target >= 1.5); level, phase and abs(S11)
  minimum converge cleanly (orders 1.4-2.5). Likely cause: unstructured mesh-to-mesh noise of about +-5 MHz, amplified
  because the crossing is the intersection of two nearly flat curves (1 MHz = 0.00055 dB on each).
- 12.4 was made stricter after the smoke test (minimum must be interior). 12.8 and 12.10 bounds were set after one
  coarse probe (docstring says so).

Notes on checks 18-19 (second-order elements, user-approved 16 Dec; not yet integrated into fem3d/portmodes):
- Family: Nedelec first kind degree 2 (2 DOFs per edge, 2 per face). The second kind (30 DOFs) approximates E one order
  better but the curl lies in the linear fields in both, so the energy error and hence S (a stationary value) converge
  as h^4 either way. Orientation comes from the sorted-vertex convention, for edges and faces alike.
- FAIL 18.6/18.7: unstructured Gmsh meshes at different h are not nested; at errors ~1e-4 the mesh-to-mesh scatter of
  the discrete dispersion is as large as the h^4 decrease between levels 25 % apart. 18.13 (nested Kuhn meshes, order
  4.30) was added after the failure as a diagnostic and is labelled as such (not a blind test). Targets of 18.6-18.8
  and 18.12 were informed by development probes (docstring says so).
- FAIL 19.13: coax Z0 error is the polygonal approximation of the circles (area-equivalent-radius estimate +1.52e-4
  vs observed +1.50e-4; the FEM remainder -2.2e-6 converges at about order 3); curved elements would be needed.
- Combiner probe (single frequency, before check 20): order 2 at h = 0.8 mm, one structured layer in z: crossing
  error +0.90 MHz vs the 2D reference, LU 1.6e7 entries (order 1: +12.4 MHz at 457k edges).

Notes on check 20 and the integration of second-order elements:
- `order=1` is bit-identical after integration: side-by-side array equality of S, fields, beta and wall loss for coax,
  WR42, empty guide, lossy slab with PMC, Cu walls, the microstrip half model and the graded combiner; 99 CHECK lines
  of checks 05-08, 11, 16 and the smoke levels of 12/13 identical; checks 18 and 19 unchanged.
- FAIL 20.1: the finest error (0.099 MHz) is 20x inside the 2 MHz target, but abs(error) is not monotone: the error
  changes sign between 0.8 and 0.566 mm. A probe with two z-layers shows the single-layer z-discretisation shifts the
  crossing by a few hundred kHz at these h; a monotone sequence would need two layers down to 0.4 mm (~1M unknowns,
  beyond the 6 GB cap). Target unchanged.
- Against HFSS (information): with aluminium walls our crossing is 56.7 MHz below HFSS (HFSS worst-case Max Delta S
  tolerance +-112 MHz), level within 0.0014 dB, abs(S11) minimum 34 MHz below (tolerance +-43 MHz).
- Order 2 lacks `tangential_H` and the power-loss perturbation (NotImplementedError).

Notes on check 21 and the SI dashboard (examples/si_dashboard.py, figures/si_dashboard.png):
- 21.4 failed on its first run (rise time 30.29 / 30.66 ps vs 30 ps): 20/80 % crossings read by linear interpolation
  between samples 0.28 sigma apart have a second-order error away from the inflection point; fixed by exact spectral
  oversampling (error down 64x as predicted); target unchanged.
- The dashboard uses the eddy-current R(f), L(f) of the 50-ohm geometry (replacing the placeholder conductor loss of
  the earlier channel demo), C and G from rlgc_static, the causal Djordjevic-Sarkar dielectric and the quasi-TEM line
  model (no dispersion: check 9 measured eps_eff +7.6 % at 20 GHz). The 3D-FEM microstrip appears only as the first
  2 cm in panel 1. Neck-down and pair conductor loss: 50-ohm internal impedance scaled by w50/w (approximation).
- Results: IL 5.3 dB at 8 GHz, 10.2 dB at 16 GHz (20 cm); eyes without equalisation 531 mV x 0.88 UI (16 Gb/s),
  156 mV x 0.56 UI (32 Gb/s); TDR neck-down reads 57.9 ohm (true 60: section shorter than the degraded edge);
  NEXT +66 mV/V (classical 66.0), FEXT -362 mV/V for 50-ohm traces at s = h over 10 cm (classical lossless formula
  -606 overestimates at this coupling); causality: impulse energy before t = 0 is 8e-9.

Notes on checks 9-10 (3D microstrip, M4):
- FAIL 09.1 is a property of the reference, not of the solver: a quasi-static RLGC line model cannot meet 0.1 dB at
  20 GHz on 0.5 mm FR-4, whatever solver is used (eps_eff +7.6 %, alpha_d 6.65 -> 7.52 Np/m, 32 deg phase over 20 mm).
  The like-for-like full-wave line model agrees with the 3D result to 0.002 dB.
- FAIL 09.4-09.7 miss by 3-16 %; they are limited by the port-mode Zc accuracy on the coarse 3D cross-section
  (order ~1); the targets were set after a scan that predicted about 1.1 % (optimistic), and are kept.
- Impedance definition Z_pi (strip current and power); Z_pv depends on the voltage path (58.4 vs 57.9 ohm), Z_pi 51.1 ohm
  at 20 GHz; using Z_pv instead changes abs(S21) by 0.06 dB.
- Copper loss (eddy table) would add -0.015 / -0.049 / -0.069 dB at 1 / 10 / 20 GHz; not mixed into check 9.
- Check 9 takes about 1.9 h at 3.8 GB.

Aluminium-wall convergence study (`examples/combiner_aluminium_convergence.py`, 16 Dec; information, no new check):
the three convergence sequences recomputed with aluminium walls (sigma 3.8e7 S/m, PEC symmetry lid), PEC and
aluminium on the same meshes, 10 points + 2 refinement rounds per level.
- Crossing error vs the aluminium 2D reference at h = 1.131 / 0.8 / 0.566 / 0.4 mm: 1st order uniform +83.1 / +68.0 /
  +60.0 / +43.5 MHz; 1st order graded +38.6 / +13.7 / +17.3 / +12.4 MHz; 2nd order +9.08 / +0.98 / +0.020 / -0.046 MHz
  (level -0.00004 dB, abs(S11) minimum +0.038 MHz at 0.4 mm).
- Al - PEC shifts -2.32 to -2.43 MHz at every level vs the reference -2.416 MHz; PEC values identical to checks 12, 13
  and 20 on the same meshes; the uniform PEC sequence recomputed differs from check 17's built-in numbers by <= 0.4 MHz
  (older sweep).
- The graded 1st-order 0.4 mm aluminium level (estimated as PEC + shift in check 13) solved directly: +12.38 MHz
  (415k unknowns, 5.4 GB peak, run under a 9000M cap).
- HFSS (19.94 GHz) is 56.7 MHz above the converged value: 1.01 times its one-entry tolerance, 0.50 times its worst case.
