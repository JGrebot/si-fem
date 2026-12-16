# Style guide for the si-fem book

`book/si_fem.tex` (class `book`) documents the si-fem solvers as a **scientific textbook**: the physics of signal
integrity, the formulations, the discretisation, and the verification. Model: the density and tone of Pozar
(*Microwave Engineering*), Jin (*The Finite Element Method in Electromagnetics*), Monk, Collin, Paul
(*Analysis of Multiconductor Transmission Lines*). The user is an applied mathematician (Maxwell solvers, photonics)
who will use this book to explain every formulation; the reader
knows electromagnetism and numerical analysis but not SI practice.

## Book structure (one file per chapter, `book/chNN_<slug>.tex`)

| # | Chapter | Code | Checks |
| --- | --- | --- | --- |
| 1 | Signal integrity: the channel as a cascade of S-matrices | — | — |
| 2 | Transmission lines: telegrapher equations, RLGC, Z0, gamma | — | — |
| 3 | Line parameters from a static problem: C, G, L, Z0, coupled lines (physics, by-hand cases) | — | — |
| 4 | Computing C, G, L with finite elements, and how accurate it is | `mesh2d`, `fem2d`, `rlgc_static` | 1, 2 |
| 5 | Conductor loss and skin effect: R(f), L_int(f) | `eddy` | 3, 4 |
| 6 | Waveport modes and impedance definitions | `portmodes` | 5 |
| 7 | Three-dimensional FEM with waveports and S-parameters | `fem3d`, `sparams` | 6, 7, 8 |
| 8 | Case study: the 20 GHz waveguide combiner | M3b | 11-13 |
| 9 | A microstrip channel: line model, S-parameters, passivity, eye diagram | `tline`, `channel` | 9, 10, 14, 15 |
| A | Verification summary | — | all |

A chapter is written only when its code has passed its checks (see `RESULTS.md`).

## The user's verdict on the first pilot (most important section)

The first Chapter 3 (20 pages covering the physics of C, G, L *and* the finite-element computation) was judged
**too condensed and difficult to follow**. Concrete faults, all to be avoided:

1. Compressed derivations: a whole asymptotic argument in one paragraph; "the same argument applied to Ampere's law
   gives ..." instead of doing it. → Do every step. If a step takes half a page, it takes half a page.
2. Bold run-in headings ("**Strong form.**", "**The Maxwell capacitance matrix.**") turning sections into lists of
   facts. → Narrative paragraphs with transition sentences; `\subsection` where a heading is needed.
3. General before concrete: the N-conductor matrix before any simple case. → Always start from the simplest case
   worked by hand (parallel plates, then the coax), show the result, *then* generalise, saying what changes.
4. Back-references instead of statements ("by Equation (3.16)", "Section 3.4"). → Restate the equation or fact
   in words (or re-display it) where it is used; cross-references only as a supplement.
5. Too many ideas and symbols per page. → One idea per paragraph; introduce at most a few new symbols per section,
   recall their meaning when reused; a notation table at the start of each chapter.
6. Too much for one chapter. → Fewer topics per chapter, each given room (hence the split of old Chapter 3 into
   Chapters 3 and 4 above).

**Model of the approved style:** `docs/vendor/notes/hfss_waveguide_combiner.tex` (study notes the user wrote with
Claude and approved; read it before writing, do not copy its text). Its features: plain-language explanation of each
step before the formula; worked numbers "computed here" right after each formula; short sections; an
`In short.` summary box closing every section (2-4 sentences, what to remember); numbers rounded in the text.

Pace: a reader new to SI should follow every page without pencil and paper. Expect chapters of 20-30 pages for the
same amount of material that the pilot squeezed into 10.

## Chapter template

1. **Opening** (before the first `\section`): the engineering question, a picture of the physical situation, what
   the reader will learn, and the link to the previous and next chapters.
2. **Sections**: motivation → setting and assumptions (state the small parameter, e.g. cross-section ≪ wavelength) →
   derivation with every non-trivial step (name the identity or theorem) → key result (displayed, labelled) →
   physical interpretation and limiting cases → figure discussed in the text → transition.
3. **Discretisation sections** go from strong form to weak form to discrete system to post-processing, then state
   the expected convergence and *why* (e.g. energy-based capacitance converges as the square of the energy-norm
   error; pointwise flux only at first order).
4. **Worked examples** `\begin{example}[Title] ... \end{example}` with realistic SI numbers (FR-4 microstrip,
   50 Ω coax, WR42 at 20 GHz), step by step.
5. **Verification section** in each code chapter: the check, the exact or closed-form reference, the target, the
   observed error and convergence order, with the plot. Numbers come from `RESULTS.md` / the check scripts' output;
   failures and judgement calls are stated, never hidden.
6. **Implementation notes**: which module and function does what, in a short table (the book is also the code's
   documentation); no long code listings.
7. Every section ends with an `In short` box (environment `insummary` in the preamble).
8. **Key points** (`keypoints` environment, 5-8 items), **Further reading** (annotated, real references verified by web
   search; `book/refs.bib`), **Exercises** (4-6, with hint or answer).

## Writing rules

- Complete sentences, active voice, "we". One idea per paragraph. Define every symbol at first use. No marketing
  words. Honest about approximations.
- Conventions of the code (do not change): time dependence e^{+jωt}, `j` the imaginary unit, waves e^{-jβz},
  γ = α + jβ, Z = R + jωL, Y = G + jωC, SI units. Macros in `book/preamble.tex` (`\Ev`, `\Hv`, `\jj`, `\dd`, ...).
- Mention once (chapter 1) how this convention relates to the physics convention e^{-iωt} (i → −j).
- Do not copy text from `docs/` (copyrighted vendor material, git-ignored). Paraphrase ideas in your own words.

## Figures

- About one figure per 1-2 pages. Every structure gets a TikZ schematic (cross-sections with ε, σ, dimensions;
  port faces; the 3D geometry). Every key result gets a pgfplots plot.
- **Curves are computed, never drawn by hand**: data files `figures/data/<chapter>_<name>.dat` (whitespace
  columns with a header line) produced by scripts `book/scripts/<chapter>_<name>.py` that call the si-fem library
  or the formulas. Run the scripts on the desktop: `sh tools/remote.sh python book/scripts/....py` (the runner brings
  `figures/` back). Keep data small (≤ ~2000 points per plot, maps ≤ 60×60, or include a matplotlib PNG from
  `figures/` with `\includegraphics` for dense field maps and meshes).
- Colours defined in the preamble: `sblue`, `sred`, `sgreen`, `sgray`, `sorange`. Self-contained captions.

## Build

- LaTeX is built on the laptop (no TeX on the desktop):
  `cd book && MEM=2000M sh ../tools/limit.sh latexmk -pdf -interaction=nonstopmode si_fem.tex`.
- Requirements: no errors, no undefined references or citations, no overfull boxes > 10 pt. Look at the pages with
  the Read tool (`pages=`) to check layout and figures. Build artefacts are git-ignored; the PDF is committed by the
  orchestrator at milestones.

## Lessons from the pilot (Chapter 3)

- Labels carry a chapter prefix (`eq:qs-…`, `fig:qs-…` for chapter 3); scripts and data are named `chNN_…`.
- Chapters not yet written: plain "Chapter N" with a `% TODO cref` comment, or the placeholder chapter's label.
- Dense meshes or point clouds (thousands of segments): matplotlib vector PDF without text in `figures/data/`,
  axes and labels added by pgfplots; pgfplots on its own exhausts pdfTeX memory.
- Contour/segment data for pgfplots: separate segments by blank lines and use `empty line=jump` explicitly; check
  visually that no spurious straight segments join separate contours.
- Every number in the text must be traceable to a check script, `RESULTS.md`, or a `book/scripts/` script; say in
  the text when a book script uses coarser meshes than the check.
- 15-22 pages per chapter; long verification sections may justify the upper end.

## Parallel roll-out rules (several chapter agents at once)

- Each agent edits only its chapter file `book/chNN_<slug>.tex` (a stub exists: replace it, keep the label), its
  bibliography `book/refs_chNN.bib` (reuse keys already in `refs.bib` or another `refs_*.bib`; never duplicate a
  key), its scripts `book/scripts/chNN_*` and data `figures/data/chNN_*`. Never edit `si_fem.tex`, `preamble.tex`,
  `refs.bib`, other chapters or this file; ask the orchestrator in the report if a macro or package is missing.
- Build in your own directory so concurrent builds do not collide:
  `cd book && MEM=2000M sh ../tools/limit.sh latexmk -pdf -interaction=nonstopmode -outdir=build/chNN si_fem.tex`
  and read your pages from `book/build/chNN/si_fem.pdf`.
- Chapter labels: `ch:si`, `ch:tlines`, `ch:static`(3), `ch:fem-static`(4), `ch:skin`, `ch:ports`, `ch:fem3d`; look up
  the exact labels of chapters 3-4 in their files before citing them.
