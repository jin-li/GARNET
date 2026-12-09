# Adaptive BDF on LRA-2D: rendered benchmark report

> **Updated 2026-12-04**: see "Edition of 2026-12-04" below for the rerun with
> the blockwise norm on current code.
>
> **Caveat (2026-10-29).** Every adaptive run in this report used the joined
> ("concatenated") predictor error norm. Adaptive BDF now defaults to a
> blockwise norm (audit item O11), which changes step selection; see
> [adaptive-bdf-error-norm](../../../studies/adaptive-bdf-error-norm/). The stored histories
> and figures are unchanged records of the old norm and reproduce with
> `adaptive_bdf={..., "error_norm": "concatenated"}`.

## Edition of 2026-12-04: blockwise norm, current code

**Rerun.** Cost estimate from the stored metadata: the first edition's CPU
cases sum to ≈ 1,500 s of march time (≈ 25 min on the August host), so ≤ 1 h
expected with the blockwise norm on this shared host — under the 3 h budget;
all were rerun. `run_edition_20261204.py` (one process, `OMP_NUM_THREADS=2`,
`nice`, cores 0-5, commit `409c1e3`; other agents' uncommitted edits listed in
each JSON's provenance are in `garnet/benchmarks/` and in the SDP1/SDPN
solvers of `garnet/transient.py`, none on this diffusion path) ran 27 cases in
61.5 min of solver wall time: every first-edition CPU case with the default
(blockwise) norm and otherwise the stored arguments, the matched pair with
`error_norm="concatenated"` on current code (attribution), BDF5 at RTOL
3e-2 / 1e-2 / 3e-3 and BE at 1e-3 / 5e-6 (to bracket a matched error), a 1 cm
RTOL 1e-6 temporal check, and two extra timing repeats of the RTOL-1e-3 BDF5
runs. New records: `data-2026-12-04/*.json` (example payload + history +
provenance + argument list); the first-edition `data/`, `benchmark-summary.json`
and figures are unchanged. `make_figures_20261204.py` (called by `make`) writes
`figures/e1204_*` and `tables/e1204_*`; the PDF has a "what changed" box after
the abstract and a new Section 9 with old-vs-new tables. The Tesla T4 GPU gate
and the HP-MR transferability paragraph are first-edition records, **not
rerun** (no GPU locally; HP-MR is re-examined in `../../../studies/transient-acceleration/`).

| key number | first edition (concatenated) | 2026-12-04 (blockwise) |
|---|---|---|
| ANL, 1 cm cell-local RTOL 1e-5: max of t1/P1/P2/P(3 s) diff. | 1.90 % | 1.91 % (P(3 s)); P1 −0.25 % → +0.69 % |
| 1 cm P1 temporal error at RTOL 1e-5 (vs new 1 cm RTOL 1e-6) | −0.92 % | +0.01 % |
| BDF5 RTOL 1e-3 first-peak temporal error (cell 3.75 cm / assembly) | −3.11 % / −3.42 % | +0.017 % / −0.012 % |
| matched-error BE/BDF5 (cell 3.75 cm) | 4.80× inner, 5.10× CPU at ≈ 3 % (BE 1e-4 vs BDF5 1e-3) | 12.9–14.8× inner, 14.8–16.2× CPU at 0.20–0.23 % (BDF5 1e-2, 3e-3; BE interpolated 1e-4…5e-6) |
| same pair BE 1e-4 vs BDF5 1e-3 (no longer matched) | 15.8× steps, 4.80× inner | 4459/3 vs 236/16 steps, 6.7× inner, 6.9× CPU, BE 51× less accurate (−0.89 % vs +0.017 %) |
| paper controls (cell 3.75 cm, RTOL 1e-5): steps, march | 410/27, 28.62 s | 520/16, 39.3 s (FEMCORE FEM-4: 399/7, 29.1 s) |
| 1 cm run: steps, march | 391/29, 614.5 s | 524/18, 792 s |
| assembly ladder RTOL 1e-3/1e-4/1e-5/1e-6: accepted steps | 199/284/414/605 | 233/347/519/765 |
| error-scaled rejection at RTOL 1e-3 (inner vs factor two) | −5.6 % | +1.2 % |

Attribution: on current code the concatenated norm reproduces the first-edition
BE run exactly (3179/17 vs 3180/19 steps, same P1 to 6 digits), so BE's change
is the norm alone; BDF5 at RTOL 1e-3 moves from −3.11 % to −1.0 % with the old
norm (audit O12/O15 changes) and to +0.017 % with the blockwise norm.

Conclusions: ANL accuracy at 1 cm holds (the first-edition first peak was
closer to ANL partly by temporal-error cancellation); the matched-error BDF
advantage holds and grows (≈ 15× instead of 5×); "RTOL 1e-3 gives −3.4 % at
the first peak" and "error-scaled rejection saves 5.6 %" no longer hold; the
accepted-step count at paper controls is no longer close to FEMCORE's.

## First edition (2026-08-19)

The primary artifact is
[lra2d-adaptive-bdf.pdf](lra2d-adaptive-bdf.pdf). It evaluates
accuracy against the original ANL-7416/2 reference data, uses FEMCORE as a
secondary comparison, and reports temporal convergence plus an
accuracy-matched backward-Euler speedup. The updated accuracy study separates
Cherezov's element/assembly-average temperature approximation from cell-local
feedback and follows the latter from 15 cm to 1 cm FV resolution. It also
compares measured CPU time with Cherezov et al.'s published FEM-order ladder,
without forming a cross-host speedup. It also records the conservative
error-scaled rejection experiment and its three-sample CPU comparison. The
current edition also bounds transferability of the fivefold LRA result with a
matched adaptive-BE/BDF comparison on coupled 11-group HP-MR motion and a
repeated Tesla T4 preconditioner/performance gate.

Rebuild the figures and PDF from the stored machine-readable histories with:

```bash
cd vv/verification/code-to-code/lra2d-adaptive-bdf
make
```

Inputs and generated assets:

- `benchmark-summary.json`: aggregate ANL, FEMCORE, CPU, and matched-work data;
- `data/bdf5-cell-refine*-rtol-1e-5.json`: the cell-local spatial ladder;
- `data/*cell*rtol-1e-{3,4,6}.json`: matched-error and tight cell-local runs;
- `data/*.json`: complete histories and controller telemetry where requested;
- `data/rejection-policy-summary.json`: rejection-policy A/B work and timing
  samples;
- `make_figures.py`: deterministic figure generator;
- `report.tex`: LaTeX source;
- `figures/`: PDF and PNG renderings used by the report.

Test run at this checkpoint: `575 passed, 5 skipped, 13 deselected`; the
latest affected coupling/HP-MR/LRA/BDF regression is `119 passed`.
