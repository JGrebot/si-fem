Hello,

This project illustrates what I can do with Claude in a couple of days. Done by hand, this would represent months of
work; with AI, it is only a first step, since the following questions and problems still need to be investigated:

- Improve the speed of the algorithms, possibly by changing the programming language.
- Improve speed with single and multiple GPUs.
- Test the precision on well-known benchmarks from the literature.
- Improve parallelization by investigating domain-decomposition algorithms.
- Investigate discontinuous Galerkin (DG) methods as an alternative to the conforming Nédélec formulation, for local
  hp-refinement, non-conforming meshes and parallel or GPU time-domain solvers.
- Improve CPU parallelization by running the solvers on a real workstation.
- Cross-check the formulations against more reference textbooks.
- Write documentation not only for developers, but also for marketing, managers, other developers and application
  engineers.
- Write an MCP server so that agents can run the solvers easily.
- Investigate competing tools (HFSS, for instance) to measure the missing features: not only list what is done, but
  also what is still required to reach a gold-standard simulator.

Best,
JG

---

# si-fem: verified field solvers for signal integrity

**What this is.** A set of small Python finite-element solvers for signal integrity: they compute how
PCB traces, connectors and waveguides carry high-speed signals. Every result is checked by a script against
an exact or closed-form answer. 

![Electric field in the 20 GHz waveguide combiner](figures/m3b_field.png)

*The 20 GHz waveguide combiner from the HFSS getting-started guide, solved in 3D. Power enters through ports 2
and 4 (right) and travels to the left. Left panel: port 4 leads port 2 by 90°, and all the power leaves through
port 1 (bottom left). Right panel: port 4 lags by 90°, and it all leaves through port 3 (top left).*

## What it does

- **Line parameters (RLGC)**: the per-unit-length resistance, inductance, conductance and capacitance
  that describe a trace, from a 2D cross-section.
- **Skin effect**: how resistance and inductance change with frequency as current crowds to the
  conductor surface.
- **Port modes**: the field patterns that enter and leave a structure (waveguide, coax, microstrip).
- **3D full-wave solver**: S-parameters of 3D structures, with first- or second-order Nédélec (edge)
  elements and lossy metal walls.
- **Channel model**: transmission lines, cascades, coupled lines, and eye diagrams from a bit pattern.

## Key results

| Result | Value |
| --- | --- |
| HFSS tutorial combiner, rebuilt from the public guide and judged against an independent 2D reference | reference accurate to 0.3 kHz; our 3D result 0.1 MHz from it with second-order elements (12 MHz with first order) |
| HFSS on the same case (aluminium walls) | 57 MHz high, about 1.0–1.1× its own convergence tolerance |
| Skin effect of a round wire, DC to 20 skin depths, against the exact Bessel solution | error ≤ 3.2×10⁻⁴ |
| Lossy waveguide walls, attenuation against Pozar's formula | 1.3 % (first order), 0.026 % (second order) |
| Second-order elements in 3D | same accuracy for 2.6 % of the solver memory (about 1/40) |
| Line parameters of a layered lossy coax, against exact formulas | within 4×10⁻⁸ |

![Combiner: transmissions near the crossing](figures/combiner_crossing.png)

*Combiner: |S₁₂| and |S₁₄| near the frequency where they cross (solid: perfect walls, dashed: aluminium walls).
Stars: crossing from a high-order 2D reference. Squares: our first-order 3D result on four meshes, moving towards it.
Red bar: HFSS with its own convergence tolerance. Second-order elements bring the 3D crossing within 0.1 MHz of the
reference; details in [VERIFICATION.md](VERIFICATION.md).*


## Design dashboard

The plots an SI engineer judges a PCB channel by, computed end to end with these solvers. The channel is a 20 cm
copper trace on an ordinary FR-4 board, 50 Ω except for a 6 mm stretch narrowed to 60 Ω (as between BGA pads), driven
at 16 and 32 Gb/s without equalisation; two coupled pairs add crosstalk and differential signalling. The 2D FEM gives
the line's C and G, the eddy-current solver its R(f) and L(f) with skin effect, a transmission-line model turns them
into S-parameters, and an inverse FFT gives the time-domain plots.

![What the dashboard simulates](figures/si_structure.png)

<table>
<tr>
<td width="50%"><img src="figures/si_insertion_return_loss.png" width="100%" alt="Insertion and return loss"></td>
<td width="50%"><img src="figures/si_tdr.png" width="100%" alt="TDR impedance profile"></td>
</tr>
<tr>
<td><em>Loss at the Nyquist frequency: 5.3 dB at 8 GHz, 10.2 dB at 16 GHz; circles: first 2 cm by 3D FEM.</em></td>
<td><em>TDR: the 60 Ω neck-down appears at 5 cm (reads 57.9 Ω: the section is shorter than the edge).</em></td>
</tr>
<tr>
<td><img src="figures/si_eye_32G.png" width="100%" alt="Eye diagram at 32 Gb/s"></td>
<td><img src="figures/si_crosstalk_time.png" width="100%" alt="Crosstalk voltage"></td>
</tr>
<tr>
<td><em>32 Gb/s eye without equalisation: 156 mV × 0.56 UI, passes an illustrative mask.</em></td>
<td><em>Crosstalk on a neighbouring trace, 10 cm: tripling the spacing cuts NEXT 3.5×, FEXT only 1.7×.</em></td>
</tr>
</table>

**[DASHBOARD.md](DASHBOARD.md): all eight panels at full size, how to read each one, the computation chain and the
model's limits.** Limits and mask are illustrative, not a standard; TDR, mask and crosstalk post-processing are
verified by check 21. Script: [examples/si_dashboard.py](examples/si_dashboard.py).

## Verification

Every result is gated by a scripted check against an exact or closed-form reference, with targets fixed
before the first run. All 21 checks have been run and none is pending: 16 pass fully; checks 9, 12, 18, 19 and 20
have twelve failing sub-checks between them (5/10, 16/19, 11/13, 12/13, 7/8), kept and explained. The main failure
of check 9 is a limit of its quasi-static reference, not of the 3D solver.

**[VERIFICATION.md](VERIFICATION.md)**: what each check tests, its result, figures, and why the failures fail.
[RESULTS.md](RESULTS.md) is the raw log of numbers and targets.

## The book

*Finite Elements for Signal Integrity* (273 pages, 9 chapters and a verification appendix) derives everything the code does, from
transmission lines to the combiner case study: [book/si_fem.pdf](book/si_fem.pdf).

## Run it

```sh
conda env create -f environment.yml && conda activate sifem
mkdir -p out figures && export PYTHONPATH=$PWD MPLBACKEND=Agg
python checks/check_01_coax.py    # one CHECK line per sub-check
```

The 2D checks run in under 4 GB. The 3D checks need 3–6 GB; the longest (12 and 17) take 24–36 minutes
on a 6-core workstation.

## Repository layout

| Folder | Contents |
| --- | --- |
| `sifem/` | the solvers; each module's docstring derives what it solves |
| `checks/` | `check_01` … `check_20`, one script per check (see VERIFICATION.md) |
| `book/` | LaTeX source and PDF of the book |
| `figures/` | figures written by the checks |
| `tools/` | optional remote runner and memory cap |

## Conventions

Time dependence e<sup>+jωt</sup>, SI units. S-parameters are power waves on power-normalised port
modes; each module states its impedance definition.

## Credits

Written by Jeremy Grebot with Claude (Anthropic) as an AI coding agent; every result is gated by the
checks above.

- **Earlier code by the author** (project `helmholtz-waveguide`): the assembly of `sifem/portmodes.py`
  (Whitney edge elements, element matrices, edge numbering, shift-invert eigen-solve) is adapted from its
  Lee–Sun–Cendes edge-element mode solver, with the PML removed, μᵣ, PEC/PMC segments, SI units, power
  normalisation and impedances added, and the time convention converted; one small mesh helper is copied
  as is. `rlgc_static.py` takes from its finite-volume electrostatics code only the idea of bracketing the
  open-domain answer between grounded and zero-flux box walls; no code. All other modules were written
  for this project.
- **Combiner**: geometry, materials and solver settings follow the public Ansys guide "Getting Started
  with HFSS: 20 GHz Waveguide Combiner"; the HFSS values quoted are from that guide. No vendor text or
  images are included.
- **Closed-form references**: Pozar (waveguide attenuation), Hammerstad–Jensen as quoted in the QUCS
  technical notes, exact Bessel and transmission-line solutions; see the docstrings and the book's
  bibliography.

## Licence

Code (`sifem/`, `checks/`, `tools/`, book build scripts): MIT, see [LICENSE](LICENSE).
Book (`book/`, including `si_fem.pdf`) and figures (`figures/`): CC BY 4.0, see [LICENSE-book](LICENSE-book).
Copyright 2026 Jeremy Grebot.
