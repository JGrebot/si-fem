# Brief for every agent working on si-fem

Read `CLAUDE.md`, then `PLAN.md`, then this file. You are one of several agents
run by an orchestrator; the user is an applied mathematician who must be able
to explain every line.

## Conventions (fixed; do not change)

- **Time dependence e^{+jωt}** (engineering / Touchstone / scikit-rf). Code uses
  `1j`. A wave travelling towards +z is `exp(-1j*beta*z)`, gamma = alpha + j beta
  with alpha, beta >= 0; Z = R + jωL, Y = G + jωC; lossy eps = eps' (1 - j tan d).
  Reused code from `~/dev/helmholtz-waveguide` uses e^{-iωt}: convert at the
  interface and say so in the docstring.
- **SI units** at every public interface (m, Hz, F/m, H/m, Ohm, S/m). Scaled
  units inside a solver are fine if the docstring says so.
- Constants: `scipy.constants` (`mu_0`, `epsilon_0`, `c`).
- S-parameters: power waves, power-normalised modes, reference impedance stated.
  Touchstone through scikit-rf.

## Layout

- `sifem/`: the library, one module per topic. **Each module starts with a
  docstring that derives what it solves** (strong form → weak form → discrete
  system → post-processing formula), states its assumptions and expected
  convergence order, and names any reused code.
- `checks/check_NN_<name>.py`: one script per check of the `PLAN.md` table.
  It prints one line per sub-check
  `CHECK NN.k  <quantity>  value=…  reference=…  error=…  target=…  PASS|FAIL`,
  writes its numbers to `out/check_NN.json`, its figure to `figures/`, and
  exits non-zero if any sub-check fails. Convergence studies print the observed
  order.
- `out/` is scratch (git-ignored). `figures/` is committed. `docs/` is
  git-ignored and contains copyrighted vendor material: read it, never copy text
  from it into the repo.

## Comparisons with HFSS

Whenever a result can be compared with HFSS, aim to match it very closely by replicating the HFSS model exactly
(materials, boundaries, symmetry, ports, frequency grid) and converging beyond HFSS's own tolerance; report the
difference with both uncertainties. Never tune a parameter to land on the HFSS number (see PLAN.md, Rules).

## Where code runs

- **All tests and simulations run on the desktop**, never on the laptop:
  `sh tools/remote.sh python checks/check_01_coax.py`
  (pushes the working tree, runs in the `sifem` env under a 4000M memory cap,
  pulls back `out/` and `figures/`). Raise the cap with `MEM=8000M` only for 3D
  runs, and say so. Exit 137 = killed by the cap: shrink the problem.
- The desktop has 6 cores and 15 GB; up to 3 agents share it. Keep 2D runs
  under the default cap; 3D runs one at a time.
- Do not leave background processes running.

## Ownership and git

- Edit **only** the files your task lists. Never edit `PLAN.md`, `BRIEF.md`,
  `RESULTS.md`, `README.md`, `CLAUDE.md`, or another agent's module.
- **Do not commit.** The orchestrator reruns your checks and commits.
- Never loosen a tolerance to pass. If a check fails, keep the failure, find
  the cause, and report it.

## Your final report (to the orchestrator)

1. Files created or changed.
2. The derivation in 5-10 lines (plain words, for the user).
3. Every check line as printed, and the exact command to rerun it.
4. Failures, limitations, anything you are unsure of.
5. A suggested `RESULTS.md` entry (check, number, target, PASS/FAIL).
