# C5G7-TD 2D kinetics exercises

The primary artifact is [vv-c5g7-td.pdf](vv-c5g7-td.pdf) (7 pp): the unit-test
acceptance checks with their measured values, static worths of all 17 cases,
selected 4 s traces and a time-step check, pin-cell homogenized at one cell
per pin, and full-length 10 s traces of all 17 cases at 2 cells per pin
(Section 6). No published C5G7-TD trace is stored in the repository, so the
report is behavioural and self-convergence evidence only.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 30 min on one CPU thread)
```

Tests covered: `tests/benchmarks/test_c5g7_td.py`.

## Dynamic vs static reactivity: time-step ladder (2026-12-04)

`dt_ratio.py` (`OMP_NUM_THREADS=2 PYTHONPATH=../.. python dt_ratio.py [td0] [td3] [bdf2] [breaks]`)
writes `data/dt_ratio.json` (provenance inside; local WSL host, 2 threads,
uncommitted working tree on top of 1e5ac2a). Same setup as the test: one
cell per pin, backward Euler unless noted. It answers the review-queue
question whether the 8-10 % gap between the inverse-kinetics reactivity and
the static worth (`test_c5g7_td.py`, formerly pinned at 1.08 and 1.099) is a
time-step artefact. It is not:

- **Not dt-driven.** TD0-1 plain estimator (total power, fission-weighted
  beta) at t = 0.2 s against the test's old worth: 1.0827 / 1.0795 / 1.0780
  / 1.0773 / 1.0769 at dt = 0.04 / 0.02 / 0.01 / 0.005 / 0.0025 s (first
  order, limit about 1.0765). TD3-4 at 1 s: 1.1055 / 1.0985 / 1.0951 /
  1.0935 at dt = 0.2 / 0.1 / 0.05 / 0.025 s.
- **Factor k0 = 1.185 from the worth convention.** The transient divides
  nu Sigma_f by k0, so the perturbed state's reactivity in the transient's
  units is 1 - k0/k1 (TD0-1 -3505 pcm, TD3-4 -4753 pcm), not
  (k1 - k0)/(k1 k0) (-2958, -4011 pcm). Against 1 - k0/k1 the plain ratio is
  0.911 (TD0-1) and 0.927 (TD3-4).
- **The remaining 7-9 % is spatial weighting.** Weighting the amplitude and
  delayed sources by the adjoint of the *perturbed* state makes the
  inverse-kinetics reactivity equal 1 - k0/k1 for any flux shape (exact
  identity), and the measured ratio converges to 1 at first order: TD0-1
  1.0056 / 1.0027 / 1.0013 / 1.0006 / 1.0002, TD3-4 1.0120 / 1.0056 /
  1.0025 / 1.0010 on the ladders above. Weighting by the *initial* adjoint
  over-reads by 2.5 % (TD0-1) / 1.0 % (TD3-4), using the current flux in the
  fission-weighted beta moves the plain estimator by only 0.2 %. Including
  the prompt term d<w, phi/v>/dt moves the ratio by 1.4e-4 at 0.2 s and 1 s
  (1.5e-3 at 0.04 s with dt = 0.02 s).
- **BDF2 does not help here** (TD0-1 1.0067 / 1.0034 / 1.0016 at dt = 0.04 /
  0.02 / 0.01 s, first order, startup-limited), so the test stays on
  backward Euler with the bias stated.
- **TD3-4 recovery check.** The maximum |rho| after restoration sits just
  after 2 s, where the prompt-jump estimator's neglected d<w, phi/v>/dt term
  is large, and is not dt-convergent as a maximum
  (0.012 / 0.008 / 0.007 / 0.011 $ at dt = 0.2 / 0.1 / 0.05 / 0.025 s); with
  that term added (initial-adjoint weight) it converges, 0.016 / 0.008 /
  0.005 / 0.004 $, and at fixed t it falls like dt (3 s: 0.0019 to
  0.0009 $ from dt = 0.1 to 0.05 s).

The test now checks the adjoint-weighted identity (TD0-1 1.0025 +- 0.0025 at
dt = 0.02 s; TD3-4 1.0056 +- 0.004 at dt = 0.1 s) and the plain ratio against
1 - k0/k1 (0.911 +- 0.01, 0.927 +- 0.01). Negative controls (transient
kinetics only) are in the test docstrings and in `data/dt_ratio.json`
(`breaks`): decay x1.1 / x0.9 now miss the TD3-4 identity by 4.7x / 4.9x the
half-width (the recovery check alone: 1.6x / 2.2x).

## Record regenerated; TD3-4 recovery check replaced (2026-12-04, later)

- `run_cases.py checks` now computes the acceptance checks with the helpers
  of `tests/benchmarks/test_c5g7_td.py` itself (`data/checks.json`), and the
  PDF shows them: adjoint-weighted identities, plain ratios against
  1 - k0/k1, TD1 ordering (now at dt = 0.2 s), TD3-4 dip and recovery.
  `make_figures.py` adds the dt ladder (`tables/ladder.tex`,
  `tables/recovery.tex`, `tables/breaks.tex`, `figures/ladder.pdf`) from
  `data/dt_ratio.json`. `dt_ratio.py` was rerun in full for it (it now also
  stores the backward-Euler identity, `adj0BE` / `adj1BE`). Static worths,
  4 s traces and `dt.json` were not recomputed.
- **Backward-Euler (BE) identity.** Projecting the transient's own
  backward-Euler step equations (time term, precursor recursion) on the
  adjoint of the state at t_n gives rho_n = 1 - k0/k_n exactly, for any
  flux and any dt; only the within-step tolerance is left. TD3-4,
  dt = 0.1 s: rho/(1 - k0/k1) - 1 = -3.8e-7 at 1 s, and with the t = 0
  adjoint (the restored core) max |rho| = 3.9e-6 $ over 2-3 s (3.7e-6 /
  3.9e-6 at dt = 0.2 / 0.05 s). The continuous estimators read the step
  error instead: plain 0.0081 $, with the prompt term 0.0084 $.
- **New recovery check** (test 3 of `test_td3_density_dip_and_recovery`):
  BE identity with the t = 0 adjoint, max |rho| over t >= 2 s < 2e-5 $
  (5x the measured floor); new check (4): BE identity with the omega = 0.8
  adjoint at 1 s, |ratio - 1| < 1e-4. Breaks (transient kinetics only,
  dt = 0.1 s), (3) / (4)-1: decay x1.1 2.1e-2 $ / +1.9e-2; decay x1.01
  2.2e-3 $ / +1.9e-3; beta x1.05 5.5e-4 $ / -4.8e-2; velocities x1.05
  5.6e-4 $ / +2.5e-5 (not caught by (4)); **chi_delayed = chi_UO2
  6.0e-5 $ (3x the bound) / -3.2e-3 (32x)**. So the chi_delayed defect that
  passed every TD3-4 check is now caught cheaply on the same run (one more
  adjoint eigen-solve). The old plain-estimator check (< 0.012 $) was not
  dt-convergent (0.012 / 0.008 / 0.007 / 0.011 $) and caught decay x1.1 /
  x0.9 by only 1.6x / 2.2x and chi_delayed not at all.
- Test module time 80 s with the TD1 ordering at dt = 0.1 s (43 s of it);
  at dt = 0.2 s the TD1 powers move by < 0.002 against a smallest gap of
  0.025; the module then takes 57 s (TD3-4 24 s, TD1 22 s, TD0-1 6 s,
  shared host, 2 threads).

## Full-length traces: all 17 cases, 10 s, 2 cells/pin, dt = 0.01 s (2026-12-05)

`run_full.py <case> [s=2] [dt=0.01] [t_end=10]` (one run per call,
`data/full/<case>_s<s>_dt<dt>.json`; not part of `make data`) ran the
configuration planned for the GPU (`examples/c5g7_td.py <case> 2 gpu --t-end 10
--dt 0.01`) on CPU instead: 17 cases at s = 2, plus s = 1 (dt 0.01) for TD0-1,
TD0-2, TD1-1, TD2-1, TD3-4 and dt = 0.02 (s = 2) for TD0-1, TD3-4. Local WSL
host, one thread per run, three runs at once on cores 3-5 whose hyperthread
siblings were busy: 21-39 min and 4.6-7.4 M inners per case, 7.6 CPU-h for the
17 s = 2 runs (s = 1 runs 5-6 min). Self-convergence only (no external trace):

- k0 = 1.186501 at s = 2, 1.184903 at s = 1 (+160 pcm).
- Every case has its minimum at t = 1 s; P(10 s) = 0.83 (TD0-5) to 0.99
  (TD1-3), still rising (critical core, depleted precursors). TD1 ordering holds.
- s = 1 vs s = 2: up to 3.7 % (TD0-2 at 1 s; 2-3 % for TD0-1/TD1-1/TD2-1,
  0.8 % TD3-4), <= 0.4 % at 10 s.
- s = 4 for TD0-2 (204x204x7, 1.7 h on up to 4 threads of the idle host, 11.9 M
  inners; `mesh_order.py` -> data/mesh_order_TD0-2.json, tables/mesh_order.tex):
  observed order of P is 1.61-1.66 at every time (1.81 for k0), not 2. Against
  the Richardson limit s = 2 is off by up to 1.8 % (t = 1 s; 0.2 % at 10 s; k0
  -64 pcm) and s = 4 by up to 0.6 % (0.06 % at 10 s; k0 -18 pcm). The other
  cases moved less from s = 1 to 2, so their s = 2 errors are smaller.
- Why the order is below 2 (`mesh_order_steady.py`, data/mesh_order_steady/, 2.8 CPU-h):
  steady TD0-2 eigenvalue ladder s = 1..16, unrodded and rodded. Order of k rises
  1.81 -> 1.91 -> 1.97 (worth 1.69 -> 1.87 -> 1.95, pin rates 1.80 -> 1.98): pre-asymptotic,
  not a regularity limit. Uniform D_g (no D jumps at pin-cell corners) gives the same
  orders to 0.03, so corner singularities are ruled out. The s = 1-2-4 Richardson worth
  limit is within 0.7 pcm of the s = 8-16 one: the 1.8 % s = 2 estimate holds.
- dt 0.02 vs 0.01: <= 2.0e-3 (TD3-4 at the 2 s kink; TD0-1 8e-4) except the
  first step after the TD0 rod drop: 9.5 % at t = 0.02 s (one BE step cannot
  follow the prompt drop; the dt = 0.01 run reads 0.18 at 0.01 s, 0.149 at 0.02 s).
- The stored 4 s traces (s = 1, dt = 0.1 s) vs s = 1, dt = 0.01 s: 2.5 % (TD0-1,
  first step), 1.8 / 1.7 % (TD2-1 / TD3-4 at 2 s), 0.36 % (TD1-1): their
  time-step error is as large as their spatial error.

`make_figures.py` writes `tables/full.tex`, `tables/old_vs_fine.tex`,
`figures/full_traces.pdf` from `data/full/` (any subset). The 2026-12-04 PDF
already had the prompt-jump bracket replaced; no stale version remained.
