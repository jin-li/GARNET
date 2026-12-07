# Neumann polynomial preconditioner on GPU (degree 0-3)

Status 2026-12-05: **prepared, not yet run on GPU.** The GH200 job is
`slurm/drafts/neumann_precond_gpu_sweep.sh` (Monday 2026-12-07). Only a
local CPU smoke run exists so far (below).

## Question

`tests/verification/test_preconditioner.py` (module docstring) and the
`precond_degree` docstring of `garnet/solver.py` motivate the Neumann
polynomial preconditioner (`garnet.linalg.neumann_preconditioner`) as a GPU
option: "degree-3 Neumann-PCG was the fastest GPU solver for 2e4-3e6
unknowns" (E et al., NED 320 (2017)); "Degree 1 or 3 is a good setting".
On CPU degree 3 cuts CG iterations but costs ~2x Jacobi wall time
(REVIEW_QUEUE.md, `test_preconditioner.py` row). Does the gain show up on a
GPU, and for which degree?

What existed before this record:
- Colab T4: degrees 1/2 only (1.36x / 1.16x, `docs/gpu_kernel_optimization_plan.md`;
  degree 1 1.20x in `docs/transient_performance_plan.md`).
- GH200, 2026-11-03 (`../garnet-vs-femffusion/data/perf/244313-20261103T110214-gpu-garnet-tune/`,
  r = 4, tol_k 1e-7, Anderson depth 4, best of 3): degrees 0/1/2 only.
  IAEA-3D: d1 1.39x, d2 1.68x faster than d0; HP-MR r4z50: d1 1.65x, d2 1.37x;
  Langenbuch: d1 1.03x, d2 1.27x. k spread across degrees up to 5e-7 at that
  tolerance (not matched-accuracy). **No GPU number for degree 3 anywhere.**

## What `run_sweep.py` measures

Two sections, each configuration best of N (default 3) with device
synchronization around every timed solve, one warm-up per configuration
first (CuPy kernel compilation), configurations interleaved within each
repeat.

| section | problem | sizes (`--preset gpu`) | rows |
|---|---|---|---|
| `cold` | one cold-start within-group CG solve, rtol 1e-10, 2-group PWR operator (the regime of `test_polyn_cuts_cold_cg_iterations`) | n^3 = 32^3, 96^3, 192^3 (3.3e4 .. 7.1e6 cells) | Jacobi (`precond=None`), Neumann d0..d3 |
| `eigen` | full k-eigenvalue solve (production path, `precond_degree=` on the solver) | IAEA-3D r = 2, 4, 8, 12 (4.4e4 .. 9.5e6 grid cells, 2 groups, Cartesian); HP-MR 3-D r4z50, r8z100 (2.6e5 / 2.1e6 cells, 11 groups with upscatter, triangular) | d0 (= Jacobi) .. d3 |

Per row:
- **accuracy** - eigen: `k_eff`, `dk` in pcm against **jacobi-tight** = the same
  mesh solved with degree 0 at a 10x tighter tolerance (tol_k 1e-9 /
  tol_source 1e-8, the tolerance of `test_polyn_eigenvalue_unchanged_fewer_inners`),
  max relative flux difference, and for IAEA also dk vs the published 1.02903
  (discretization error, context only). Rows with |dk| > 2e-8 are flagged
  `k MOVED` (benchmark skill: a preconditioner must not move k). Cold: max
  relative difference to the Jacobi solution and true relative residual.
- **cost** - best and all solve seconds, outer and inner (CG iteration)
  counts, operator applies = inners x (1 + degree). The one-off ~12-apply
  Lanczos damping estimate (`damping="auto"`) is inside the timed solve.
- **matched accuracy** (eigen) - each degree is solved once more at the
  reference tolerance (`@ref tol` line). Reason: on the CPU smoke run HP-MR
  degree 3 stopped 70 outers early at tol_k 1e-8 and landed 2.4e-7 off
  (flagged); at 1e-9 it reaches the reference to 1e-10. That is stopping
  noise of the Anderson outer loop, not a preconditioner bias, but it
  flatters the time. Judge speed-ups on rows whose k agrees.
- **provenance** - device name, CuPy/CUDA versions, git HEAD + dirty files
  (local) or the staged `PROVENANCE.txt` (cluster), Slurm job id.

On-purpose failure check: `--break-degree D` solves degree D at a 1e4x looser
tolerance. Done locally on IAEA r1 (D = 1): the row came out flagged
(dk = -6.13 pcm, `k MOVED`) - and it was the "fastest" row (2.5x), which is
exactly why no speed-up is read without its dk.

## How to run

```bash
# GH200 (Merlin login node; stages the working tree, one gh-hourly job,
# ~12-15 min expected, 40 min limit, writes a .done marker):
bash slurm/drafts/neumann_precond_gpu_sweep.sh          # SBATCH=echo for a dry run
# table from the record:
python benchmark-results/neumann-precond-gpu/run_sweep.py \
    --summarize results/neumann-precond-gpu/sweep-gh200-<stamp>.json
# local CPU smoke test (~4 min on one core, dominated by HP-MR r1z10):
OMP_NUM_THREADS=1 PYTHONPATH=. python benchmark-results/neumann-precond-gpu/run_sweep.py \
    --device cpu --preset smoke --repeats 2
```

Copy the JSON and the log into `data/` of this folder once the run is in.

## Verdict rules (decide before looking at the numbers)

Read the **eigen** section at matched accuracy (`@ref tol` lines, k agrees)
and the best-of-3 rows, on the large cases (IAEA r8/r12, HP-MR r8z100);
the cold section shows the test's regime. Noise band: the spread of
`t_all` (~2-5% on GH200 in the earlier records); a speed-up below 1.10x is
"no gain".

- **Confirmed (gain is on GPU):** degree 3 (or the best degree >= 1) is
  >= 1.10x faster than degree 0 on the large cases at matched accuracy, while
  the CPU smoke/CPU records show it slower. Test comment then:
  "On CPU degree 3 costs ~2x Jacobi wall time; on a GH200 it is X.Xx faster
  (IAEA-3D r12, HP-MR r8z100; benchmark-results/neumann-precond-gpu, job N)."
  If a lower degree wins clearly (as degree 1/2 did in the Nov tune), name
  that degree as the recommended GPU setting and fix "Degree 1 or 3 is a good
  setting" in `garnet/solver.py` accordingly.
- **Refuted:** degree 3 is not faster than degree 0 on GPU (<= 1.10x or
  slower) on the large cases. Test docstring then keeps the E et al. citation
  only as motivation and states: "degree 3 cuts CG iterations >= 2x but buys
  no wall time on CPU or GH200 (benchmark-results/neumann-precond-gpu); its
  value is the iteration count, which this test checks." Drop degree 3 from the
  `precond_degree` recommendation in `garnet/solver.py`.
- **Mixed / problem dependent** (e.g. HP-MR gains, IAEA does not; or cold
  gains, eigen does not): say which regime gains, quote both numbers, and keep
  the default at 0.
- **Any `k MOVED` at the reference tolerance** is a bug, not a trade-off:
  stop and investigate before any verdict.

Then update the `test_preconditioner.py` row of
`../vv-common/REVIEW_QUEUE.md` with the job id and the verdict.

## Local CPU smoke check (2026-12-05)

Laptop CPU (WSL), one core, `--preset smoke --repeats 2` (validates the code
paths, not a performance result; tiny meshes):
record: `data/smoke-cpu-20261205.json`, log `data/smoke-cpu-20261205.log`.

Source state: HEAD 409c1e3 + uncommitted tree. Tolerances: timing 1e-8/1e-7,
reference/@ref 1e-9/1e-8; best of 2 (single run at @ref tol). Total 182 s.

| case | config | k / dk vs jacobi-tight [pcm] | outers | inners | applies | t [s] | speed-up vs d0 |
|---|---|---|---|---|---|---|---|
| cube n16 (cold, rtol 1e-10) | jacobi | diff 0, res 7.8e-11 | - | 24 | 24 | 0.0040 | 1.00 |
| | d1 / d2 / d3 | diff <= 1.1e-10 | - | 14 / 12 / 10 | 28 / 36 / 40 | 0.0086 / 0.0122 / 0.0133 | 0.46 / 0.33 / 0.30 |
| IAEA-3D r1 | d0 | 1.0322967 / -0.0015 | 59 | 277 | 277 | 0.335 | 1.00 |
| | d1 | -0.0012 | 49 | 147 | 294 | 0.259 | 1.29 |
| | d2 | +0.0009 | 54 | 154 | 462 | 0.363 | 0.92 |
| | d3 | +0.0009 | 54 | 128 | 512 | 0.432 | 0.78 |
| HP-MR r1z10 | d0 | 1.1156433 / -0.0008 | 334 | 12373 | 12373 | 11.52 | 1.00 |
| | d1 | -0.0011 | 327 | 8570 | 17140 | 12.26 | 0.94 |
| | d2 | -0.0008 | 333 | 6262 | 18786 | 13.29 | 0.87 |
| | d3 | **-0.0240, k MOVED** | 264 | 3566 | 14264 | 10.04 | 1.15 |
| | d3 @ref tol | +0.0000 | 373 | 5365 | 21460 | 16.60 | 0.71 (d0 @ref 11.77 s) |

Reading: on CPU every degree cuts inners (d3: 2.4x on the cold solve, 2.3-3.5x
in the eigen solves) but applies grow, and wall time follows applies - the
known CPU picture. The HP-MR d3 row is the trap the matched-accuracy pass
exists for: at the timing tolerance it looks 1.15x faster only because it
stopped 70 outers early (2.4e-7 off in k); at the reference tolerance it
agrees to 1e-10 and is 0.71x. The IAEA r1 d1 gain (1.29x) is within the
noise of a 0.3 s solve on a shared laptop core and is not a result.
