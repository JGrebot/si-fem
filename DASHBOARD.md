# SI design dashboard

The plots a signal-integrity engineer uses to judge a PCB channel, computed end to end with the solvers of this
repository: insertion and return loss, TDR impedance profile, pulse response, eye diagrams, crosstalk and
differential (mixed-mode) loss. This page explains what was simulated, how each number is produced, and how to read
each plot. Script: [examples/si_dashboard.py](examples/si_dashboard.py) (its docstring lists every modelling
choice); numbers: `out/si_dashboard.json`.

Contents: [the channel](#1-the-channel) · [how the numbers are produced](#2-how-the-numbers-are-produced) ·
panels [1 loss](#panel-1-insertion-and-return-loss) · [2 TDR](#panel-2-tdr-impedance-profile) ·
[3 pulse](#panel-3-pulse-response) · [4-5 eyes](#panels-4-and-5-eye-diagrams-at-16-and-32-gbs) ·
[6 crosstalk (f)](#panel-6-crosstalk-versus-frequency) · [7 crosstalk (t)](#panel-7-crosstalk-voltage) ·
[8 differential](#panel-8-differential-pair-mixed-mode) · [limits](#3-what-the-model-leaves-out) ·
[rerun](#4-how-to-rerun) · [overview](#5-all-panels-at-once)

## 1. The channel

![What the dashboard simulates](figures/si_structure.png)

*(a) The cross-section: a copper microstrip on a 0.5 mm FR-4 substrate over a copper ground plane. The width
0.918 mm is not chosen by hand: a secant search on the 2D FEM impedance finds the width that gives 50.00 Ω (and
0.656 mm for 60 Ω). (b) The channel of panels 1–5, 20 cm long between a 50 Ω source and a 50 Ω load, with a 6 mm
neck-down at 60 Ω after 5 cm. (c) The coupled pairs of panels 6–8.*

In plain words: a 20 cm trace on an ordinary FR-4 board, the length of a long route across a line card, carrying
16 or 32 Gb/s NRZ data. The trace is 50 Ω except for a 6 mm stretch where it is narrowed to 60 Ω, as happens when a
trace squeezes between BGA pads or vias; that stretch hardly changes the loss but it is the kind of defect a TDR is
used to find. For crosstalk, two such 50 Ω traces run side by side for 10 cm at a spacing of s = h (tight) and
s = 3h (a common spacing rule of thumb). For differential signalling, a pair with w = s = h = 0.5 mm (Z_diff = 115 Ω) runs
10 cm; a variant has one leg 2 mm longer (skew).

| Quantity | Value | Source |
| --- | --- | --- |
| substrate | h = 0.5 mm, ε_r = 4.4, tan δ = 0.02 at 1 GHz (causal Djordjevic–Sarkar) | input |
| copper | t = 35 µm (strip and ground), σ = 5.8·10⁷ S/m, no roughness | input |
| 50 Ω line | w = 0.918 mm, Z₀ = 50.00 Ω, ε_eff = 3.26 | 2D Laplace FEM |
| 60 Ω neck-down | w = 0.656 mm, Z₀ = 60.00 Ω | 2D Laplace FEM |
| R(f) of the 50 Ω line | 0.56 / 9.4 / 29.8 / 47.4 Ω/m at DC / 1 / 10 / 25 GHz | 2D eddy-current FEM |
| channel | 5 cm + 6 mm + 14.4 cm = 20 cm, 50 Ω ports | input |
| crosstalk traces | two 50 Ω traces, 10 cm, s = h (k_L 0.177, k_C 0.087) and s = 3h (k_L 0.060, k_C 0.016) | 2D Laplace FEM |
| differential pair | w = s = h, Z_even 78.6 Ω, Z_odd 57.5 Ω, Z_diff = 115 Ω; skew variant +2 mm on one leg | 2D Laplace FEM |
| signalling | NRZ, ±0.5 V swing, transmitter rise 0.3 UI (10–90 %), no equalisation, PRBS15 | input |

## 2. How the numbers are produced

![How the dashboard numbers are produced](figures/si_workflow.png)

Three 2D finite-element solves describe the cross-section; a transmission-line model turns them into
S-parameters; the S-parameters give the frequency-domain plots directly and the time-domain plots by inverse FFT.

1. **2D Laplace FEM** (`sifem/rlgc_static.py`, checks 1–2): capacitance per metre C, the air-filled C₀ (which gives
   the external inductance L = μ₀ε₀/C₀) and G at 1 GHz; the 2×2 matrices of the coupled pairs. Checked against exact
   coax formulas and the Hammerstad–Jensen microstrip closed forms.
2. **2D eddy-current FEM** (`sifem/eddy.py`, checks 3–4): resistance R(f) and inductance L(f) from DC to 25 GHz,
   strip and ground plane, with skin effect and current crowding at the strip edges. This replaces the placeholder
   √f loss of the earlier channel demo. Checked against the exact Bessel solution of a round wire and the DC and
   √f limits.
3. **Dielectric** (`sifem/tline.py`, section 7): a Djordjevic–Sarkar model fitted to ε_r = 4.4, tan δ = 0.02 at
   1 GHz. A constant tan δ would make the impulse response non-causal; this model is causal, and the dashboard
   prints the check (energy of the impulse response before t = 0: 8·10⁻⁹ of the total).
4. **RLGC(f) table** (`out/si_rlgc_microstrip50.npz`): Z = R + jωL, Y = G + jωC per metre. Above 25 GHz (needed only
   by the time-domain grids) R and L follow the skin-effect asymptotics.
5. **Transmission-line model** (`sifem/tline.py`, check 14): S-parameters of each section from the telegrapher
   equations, cascaded by the star product, and the 4-port S of the coupled lines. Checked against closed forms
   and three independent routes to S.
6. **3D FEM block** (`sifem/fem3d.py`, `sifem/microstrip3d.py`, checks 9–10): the 2 cm 3D microstrip of check 9
   replaces the first 2 cm of the channel in panel 1 only (its S-parameters exist from 1 to 20 GHz, too narrow for
   an eye).
7. **Frequency domain** (`sifem/si_metrics.py`): limit lines, mixed-mode transform (checked in check 14).
   **Time domain** (`sifem/channel.py`, check 15; `sifem/si_metrics.py`, check 21): pulse response, PRBS eye and
   peak-distortion worst case, TDR, eye-mask test and crosstalk voltages. Check 21 verifies the TDR, mask and
   crosstalk post-processing against closed forms on lossless lines whose answer is known exactly.

Every S-matrix is also checked for passivity (largest singular value ≤ 1: violation 0) and reciprocity
(|S − Sᵀ| ≤ 5·10⁻¹⁵). [VERIFICATION.md](VERIFICATION.md) has each check in detail.

## Panel 1. Insertion and return loss

![Insertion and return loss](figures/si_insertion_return_loss.png)

**What it shows.** |S21| (insertion loss, IL: how much of the signal reaches the load) and |S11| (return loss, RL:
how much is reflected back), from DC to 25 GHz. The vertical lines mark the Nyquist frequencies, half the bit rate:
8 GHz for 16 Gb/s and 16 GHz for 32 Gb/s, where an NRZ signal carries its fastest transitions.

**What an engineer reads.** The loss at Nyquist against the budget of the link. Here IL is **5.3 dB at 8 GHz** and
**10.2 dB at 16 GHz**, inside the illustrative budgets of 10 dB and 15 dB (dashed lines). The loss grows faster than
√f because the dielectric loss (∝ f) adds to the conductor loss (∝ √f at high frequency). Return loss stays below
−16.7 dB up to 16 GHz (limit −10 dB): the neck-down and the small mismatch of the lossy line reflect little.

**3D check in the chain.** The circles replace the first 2 cm by the 3D FEM block; they sit on the line-model curve
(+0.03 dB at 8 GHz, −0.005 dB at 16 GHz). The 3D block has a PEC strip (no copper loss), a boxed cross-section and
includes dispersion, so the agreement is a consistency check, not an identity.

**Caveat.** The limit lines are illustrative, chosen here, not taken from a standard.

## Panel 2. TDR impedance profile

![TDR impedance profile](figures/si_tdr.png)

**What it shows.** What a time-domain reflectometer would display: a 1 V step with a 30 ps (20–80 %) edge launched
at port 1, the reflection converted to impedance, Z = 50 (1 + ρ)/(1 − ρ), against round-trip time (bottom) and
distance (top, d = v t / 2).

**What an engineer reads.** Where the impedance departs from 50 Ω and by how much. The line reads **50.0 Ω**; the
neck-down appears at **5 cm** as a bump to **57.9 Ω**; the end of the trace (the 50 Ω load) at 20 cm.

**Why 57.9 Ω and not 60 Ω.** The 6 mm section has a round trip of about 72 ps, while the step that reaches it
after 5 cm of lossy line is no longer a 30 ps edge: the loss has slowed it. The reflection never reaches its
plateau before the far side of the section sends the opposite reflection, so the peak stays below 60 Ω. A TDR
reads true impedance only on sections longer than the (degraded) rise time; this is a property of the measurement,
reproduced by the model, not a modelling error. Check 21 confirms the exact plateau when the section is long.

**Other features.** The small bump just after t = 0 and the level of 49.9 Ω late in time both come from the
frequency dependence of a lossy line's characteristic impedance (Zc = 50.14 + 0.33j Ω at 1 GHz in the printed run):
early times see its high-frequency value, late times its lower-frequency value. The slow creep this causes on a
lossy line is verified against its closed form in check 21.5. The "line 50.0 Ω" value is the average over
0.1–0.4 ns.

## Panel 3. Pulse response

![Pulse response](figures/si_pulse_response.png)

**What it shows.** The received waveform for a single 1 V symbol, aligned on its peak (the main cursor); the dots
are samples one unit interval (UI) apart.

**What an engineer reads.** The main cursor is the useful signal: **0.759 V** at 16 Gb/s, **0.566 V** at
32 Gb/s. The other samples are inter-symbol interference (ISI): the energy of one bit that the loss has smeared into
its neighbours. At 32 Gb/s the first post-cursor is **+191 mV** (a third of the main cursor), the second +69 mV,
the pre-cursor +52 mV. These are exactly what an equaliser cancels (feed-forward taps for the pre-cursor, DFE or
CTLE for the post-cursors), so this plot sizes the equaliser. The peak arrives about 1.2 ns after launch, the delay
of 20 cm of FR-4.

## Panels 4 and 5. Eye diagrams at 16 and 32 Gb/s

![Eye diagram, 16 Gb/s](figures/si_eye_16G.png)

![Eye diagram, 32 Gb/s](figures/si_eye_32G.png)

**What it shows.** The received PRBS15 waveform (32 767 bits) folded every UI on top of itself, as on a sampling
oscilloscope; colour is the density of traces. The dashed curve is the peak-distortion worst case: the inner
boundary over all possible bit patterns, computed from the pulse response. The pink hexagon is an eye mask.

**What an engineer reads.** The vertical and horizontal openings are the margins left for noise and jitter.

| | eye height | eye width | worst case (all patterns) | mask |
| --- | --- | --- | --- | --- |
| 16 Gb/s | 531 mV | 0.88 UI | 518 mV, 0.88 UI | passes, margin ×1.88 |
| 32 Gb/s | 156 mV | 0.56 UI | 133 mV, 0.50 UI | passes, margin ×1.19 |

At 16 Gb/s the 20 cm channel is comfortable without equalisation. At 32 Gb/s the eye has shrunk to 156 mV out of
1 V: the same channel at twice the rate needs equalisation in practice. The worst case is below the PRBS15 eye
because PRBS15 does not contain the very worst pattern.

**Caveats.** No noise, jitter, crosstalk or BER extrapolation: the eye is the deterministic ISI eye. The mask
(width 0.4 UI, flat top 0.2 UI, height 100 mV) is illustrative, chosen here; the margin is the largest scale factor
of the mask that still passes.

## Panel 6. Crosstalk versus frequency

![Crosstalk versus frequency](figures/si_crosstalk_freq.png)

**What it shows.** Coupling from an aggressor trace into a neighbouring victim, two 50 Ω traces coupled over 10 cm,
all four ports on 50 Ω: NEXT (near-end crosstalk, |S21|, at the victim end next to the driver) and FEXT (far-end
crosstalk, |S41|, at the victim's far end), for s = h (solid) and s = 3h (dashed).

**What an engineer reads.** NEXT saturates at a level set by the spacing: about −24 dB at s = h, −33 dB at s = 3h;
the ripple period (about 0.8 GHz) is set by the round trip along the 10 cm coupled length. FEXT keeps growing with
frequency and length: in a microstrip the even and odd modes travel at different speeds (part of their field is in
air), and FEXT is half the difference of their two transmissions. At s = h it reaches −2.8 dB at 8 GHz and dips at
18.7 GHz, where the two modes have slipped by one full cycle.

## Panel 7. Crosstalk voltage

![Crosstalk voltage](figures/si_crosstalk_time.png)

**What it shows.** The victim voltages for a 1 V step with a 30 ps edge on the aggressor, in mV per volt of
aggressor swing.

**What an engineer reads.** The noise that lands on a neighbouring signal, to compare with its noise budget.
NEXT is a long, flat plateau lasting one round trip of the coupled length: **+66 mV/V** at s = h, **+19 mV/V** at
s = 3h (the classical weak-coupling value at s = h, (k_L + k_C)/4 = 66.0 mV/V, agrees). FEXT is a short pulse at the
far end, one line delay later: **−362 mV/V** at s = h, **−214 mV/V** at s = 3h.

**Why FEXT is so large.** Far-end crosstalk in microstrip is proportional to the coupled length times the slope of
the edge, (k_L − k_C) l / (2v) · dV/dt. Here the length is long (10 cm) and the edge fast (30 ps), and at s = h the
coupling is not weak; the classical lossless formula gives −606 mV/V and overestimates, because the loss slows the
edge along the line. The lesson of the plot: tripling the spacing cuts NEXT by 3.5× but FEXT by only 1.7×, because
k_L − k_C falls slowly with spacing in microstrip. Shorter parallel runs, slower edges, or stripline (where k_L ≈ k_C
and FEXT nearly vanishes) are the usual cures.

## Panel 8. Differential pair, mixed mode

![Differential pair, mixed mode](figures/si_mixed_mode.png)

**What it shows.** The pair w = s = h over 10 cm seen as a differential channel: Sdd21 (differential insertion
loss), Sdd11 (differential return loss on a 100 Ω reference) and Scd21 (conversion of the differential signal into
common-mode noise at the far end).

**What an engineer reads.** Sdd21 is −2.4 dB at 8 GHz and −4.6 dB at 16 GHz for 10 cm. Sdd11 ripples near −20 dB
because the pair is 115 Ω on a 100 Ω reference (a reflection of 15/215 at each end, two ends beating). A perfectly
symmetric pair has Scd21 = 0 (here |Scd21| ≤ 4·10⁻⁵, round-off); with one leg 2 mm longer, Scd21 rises to −13.5 dB at
8 GHz and −10.1 dB at 16 GHz: 2 mm is about 70° of phase at 16 GHz, so the two halves of the differential signal no
longer cancel. This is why length matching of differential pairs matters.

## 3. What the model leaves out

- **Quasi-TEM line model, no dispersion.** The line model uses the static C and the eddy-current R, L; it does not
  include the frequency dependence of ε_eff that the full-wave 3D solver measures (check 9: +7.6 % at 20 GHz on this
  substrate). Loss and delay at the top of the band are therefore approximate.
- **Neck-down and pair conductor loss.** Only the 50 Ω line has its own eddy-current solve. The neck-down and the
  coupled traces use their static L and C plus the 50 Ω internal impedance scaled by w₅₀/w (most of the loss is in
  the strip and scales like 1/w); proximity effect between the two strips of a pair is ignored.
- **No surface roughness** (it would add loss above a few GHz), **no vias, connectors or packages**.
- **Illustrative limits.** The IL budgets, the RL limit and the eye mask are chosen here to show how a design is
  judged; they are not a standard.
- **Ideal eye.** No noise, jitter, crosstalk aggressors or equalisation in the eye.
- **3D block.** Panel 1 only, 1–20 GHz, PEC strip and constant tan δ, shielded box (as in check 9).

## 4. How to rerun

```sh
MEM=3000M sh tools/remote.sh python examples/si_dashboard.py      # the computation and every panel (desktop)
~/miniconda3/envs/pysdevice/bin/python -I examples/plot_si_structure.py   # the two explanatory figures (laptop)
```

The first command writes `figures/si_dashboard.png`, `figures/si_*.png` (one per panel), `out/si_dashboard.json` and
the RLGC table `out/si_rlgc_microstrip50.npz` / `.csv`; it prints every number on this page and the sanity checks.
The second reads the input constants of `examples/si_dashboard.py` and `out/si_dashboard.json`, so the drawings
cannot drift from the computation. The post-processing is verified by `checks/check_21_si_metrics.py`.

## 5. All panels at once

![SI design dashboard, all panels](figures/si_dashboard.png)
