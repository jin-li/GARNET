# TP1: one NEACRP assembly with the four thermal-hydraulic adapters

Status: 2026-12-25. The criteria TP1-1 to TP1-11 of `docs/th_coupling.md`, section 8 were
fixed at 15:26, before any of these runs. `criteria()` of
`garnet/benchmarks/th_four_solvers.py` evaluates them with their written limits.

Where the criteria leave a choice, these are the pairings it judges:
- TP1-5 and TP1-9: GeN-Foam with `coolant="cell"` against `internal_matched`.
- TP1-5b and TP1-9b: GeN-Foam's default output against `internal_matched_mean`.

It also shows GeN-Foam's default output against `internal_matched` under TP1-5 and TP1-9, as
outside the allowed values because the two sides report unlike quantities.

Updated 2026-12-25 after 16:24: the specification's note of 16:24 and its criteria TP1-5b and
TP1-9b (written after the first runs and before the run they judge, `internal_matched_mean`).

Result:
- TP1-5 and TP1-9, as written before the runs, did not name the GeN-Foam output to compare.
  - With the adapter's default output they are outside the allowed values: critical boron
    10.27 ppm against 0.1 ppm, fuel temperature 2.95 K against 0.05 K, event (i) power 8.0e-3
    against 2e-3.
  - With GeN-Foam's raw cell output (`coolant="cell"`, my choice before the runs) they are
    inside.
  - TP1-5b and TP1-9b were added after the first runs. They compare the default output with a
    reference rebuilt to the same convention, so they test the adapter's rebuild and nothing
    more. They pass.
- Every other criterion with an allowed value passes: TP1-1 to TP1-4, TP1-7, TP1-8 and TP1-11.
- TP1-6 and TP1-10 are reported, without a criterion.

## The problem

- Neutronics: `build_neacrp_assembly("A2", position=(0, 1), refine=1, nz=57)`: the
  unrodded fuel assembly at row 0, column 1 of the quarter-core map, with its axial
  reflectors (30 cm each), reflective on its four sides, zero flux at bottom and top as in
  the benchmark. Rated power of one assembly, 2775 MW / 157 = 17.675 MW. Radial mesh 2 x 2
  cells (`refine = 1`, the coarsest the model builds; the assembly is homogeneous, so the
  solution does not depend on it), 57 axial cells of 7.4965 cm.
- Thermal side: `model.thermal_problem()`: one channel of 264 rods, the benchmark's thermal
  card (82.121 kg/s, inlet 559.15 K, 15.5 MPa, the KOMODO laws of the fuel and cladding),
  on the benchmark's 16 fuel layers, the same thermal mesh as the core runs of TP2 and TP3.
  Map `ChannelMap.from_grid(..., z_offset=30 cm)`; reflector cells get `nan` and the
  model's nearest-cell rule.
- Steady state: `coupled_steady` with the critical boron stepper, the host's defaults
  (tolerances 0.01 K, 0.001 K, 0.01 kg/m^3; relaxation 1; no Anderson), at most 50 iterations
  (TP1-1 allows 30, so a run that needs more is seen as a failure, not stopped).
- Transients: `coupled_transient`, implicit, windows of 50 ms to 2 s, the host's default
  tolerances and at most 30 passes, power rule "end"; the neutronics one BDF2 step per window
  (monolithic step solver, `tol_step = 1e-8`), the initial state with tolerances 1e-10 /
  1e-8; each run from its own steady state.
  - Event (i): the boron changed at t = 0 by -22.81 ppm. Sized once, on the internal solver's
    steady state (446.3638 ppm), with the TH fields frozen: +0.24996 $ (189.97 pcm, beta 760
    pcm; command `size`). The same -22.81 ppm is given to every run from its own critical
    boron. The NEACRP transient stepper takes the model's boron and the ejection's rods, so
    the event is a subclass in the new module (`BoronStepStepper`): its cross sections and
    its power edit use `boron + step` for t > 0 and the initial rod positions.
  - Event (ii): the inlet temperature lowered by 5 K at t = 0
    (`set_input("inlet_temperature", ...)` before the first window; the input is part of the
    participant's checkpoint, so a repeated window keeps it).
- Edits: `neacrp_coupled.edits`: fission power (integral of the power density over the
  model), Doppler temperature (fuel-volume weighted `0.3 T_centre + 0.7 T_surface`), mixed
  outlet temperature.

## The runs

| Run | Participant |
|---|---|
| `internal` | `make("internal", problem)` |
| `rattle` | `make("rattle", problem)` (the proved engine, `RATTLE_TH_KERNEL=<rattle-kernel>`) |
| `moose_thm` | `make("moose_thm", problem, runner=SpoolRunner(<spool>/moose), work_dir=<tp1>/cases)` |
| `genfoam` | `make("genfoam", problem, runner=SpoolRunner(<spool>/genfoam), work_dir=..., solid_reference_temperature={"fuel": 900, "clad": 600})`, otherwise its defaults (`coolant="mean"`, `max_time_step=0.01`) |
| `genfoam_cell` | the same with `coolant="cell"` |
| `internal_matched` | GARNET's solver with GeN-Foam's declared model: the solid laws replaced by the constants GeN-Foam's adapter derives from them (each law at 900 K or 600 K; checked equal to the adapter's own `_solids`), `omega = 1` (upwind coolant; `omega_t = 1` is the default), and each `advance` cut into GeN-Foam's equal steps of at most 0.01 s |
| `internal_matched_mean` | `internal_matched` with its coolant outputs rebuilt as GeN-Foam's default output is defined (TP1-5b, TP1-9b). For each cell it takes the enthalpy entering (for the first cell, the enthalpy at the inlet temperature of the solve) and the enthalpy leaving, both from the solver's face enthalpies. `coolant_temperature` is the IF97 temperature at their mean, at the problem's pressure. `coolant_density` is the IF97 density at that temperature (`garnet.th.water.LiquidWater`). The rod still exchanges heat with the water leaving the cell, and the outlet outputs are unchanged. It is written from GARNET's water functions, independently of the GeN-Foam adapter's own rebuild. It is a subclass, so the checkpoint is the base class's: the rollback probe and the bytes round trip are bit-equal. Uncoupled, at a tilted power with constant solids, its coolant temperature is bit-equal to that of GARNET's solver with `omega = 1/2` (which takes it at the mean enthalpy), and its density agrees to 4.5e-13 kg/m^3 (test `test_mean_coolant_rebuild_equals_the_mean_enthalpy_solver`) |

Thermal steps of the runs. One `advance(0.05)` a window for each, and inside it:
- `internal`, `rattle`, `moose_thm`: one implicit step of 50 ms. Rattle has `max_step=None`
  and MOOSE `max_time_step=None`.
- `genfoam`, `genfoam_cell`: GeN-Foam's `max_time_step = 0.01`, so five steps of 10 ms.
- `internal_matched`, `internal_matched_mean`: the same five steps of 10 ms.

## Commands

From `<workspace>/garnet` in the Python container (one thread). Placeholders in this file:
`<workspace>` is the workspace folder as the Python container sees it, `<tp1>` its folder
`work/tp1`, `<spool>` its folder of the solver workers' spool queues, `<rattle-kernel>` the
Rattle engine's folder as mounted in the Python container.

```
python -m garnet.benchmarks.th_four_solvers size --out <tp1>/results/size.json
python -m garnet.benchmarks.th_four_solvers run internal --out-dir <tp1>/results
python -m garnet.benchmarks.th_four_solvers run rattle --out-dir <tp1>/results
python -m garnet.benchmarks.th_four_solvers run internal_matched --out-dir <tp1>/results
python -m garnet.benchmarks.th_four_solvers run moose_thm --out-dir <tp1>/results \
    --adapter-option runner=spool:<spool>/moose --adapter-option work_dir=<tp1>/cases
python -m garnet.benchmarks.th_four_solvers run genfoam --out-dir <tp1>/results \
    --adapter-option runner=spool:<spool>/genfoam --adapter-option work_dir=<tp1>/cases
python -m garnet.benchmarks.th_four_solvers run genfoam_cell (the same options)
python -m garnet.benchmarks.th_four_solvers run internal_matched_mean --out-dir <tp1>/results
python -m garnet.benchmarks.th_four_solvers sensitivity --out <tp1>/sensitivity/sensitivity.json
python -m garnet.benchmarks.th_four_solvers report <tp1>/results
```

`run` writes `<run>_steady.json`, `<run>_event_i.json`, `<run>_event_ii.json` and
`<run>_event_i_repeat.json` (the records stay in `work/`, not in the repository). Their SHA-256 sums are in
`result-records.sha256` beside this record (paths relative to `<workspace>/work/`). A
participant that cannot be built because no worker is alive writes one record with
`status = "not run"` and the reason. Tests: `tests/benchmarks/test_th_four_solvers.py`.
The tests in the default run pass: 21 in 98 s, of which 19 need no file-based solver and 2
run GeN-Foam (TP1-5/TP1-9 on `coolant="cell"`, 49 s; TP1-5b/TP1-9b, 32 s). The MOOSE test
(TP1-4, TP1-8) is marked `slow` and passed in 397 s. The solver tests skip with the reason when
their worker is not alive.

Set-up tests, against expectations from outside the module:
- Point kinetics, event (i). The test computes two generation times: 2.03e-5 s flux-weighted
  (GARNET's flux) and 2.38e-5 s adjoint-weighted (transposed operator of the assembly's column
  in the test's own code; for comparison, 2.6e-5 s was found for the full core by another
  route). It takes the feedback as the static reactivity of the run's own window-end fields:
  -0.0082 $ at 0.05 s and -0.0174 $ at 0.1 s.
  - Second window (0.1 s), judged on the size of the step. Exact kinetics gives 1.3222. The
    solver's start (one BDF1 step, then BDF2) applied to the same kinetics leaves +0.0072 to
    +0.0082 of step error after two windows: the error has not decayed, because BDF2
    overshoots. The feedback held at window ends instead of linear moves the result by 0.0016.
    Band [1.3279, 1.3321], every end from these estimates; measured 1.3308, inside.
  - First window (0.05 s): only the sign and the upper end (exact kinetics without feedback,
    1.3424) are judged. Measured 1.3035, which is 0.0086 below the earlier one-step estimate
    of 1.3121 (made with a uniform 1 K Doppler coefficient). With the run's own feedback, the
    one-step values are 1.3065 (flux Lambda), 1.3030 (adjoint Lambda) and 1.3008 (2.6e-5 s).
    The measured value lies between the first two, so the feedback and the generation time
    explain the gap.
  - The test also checks the record's applied boron change against the run's boron history and
    the sized step.
- Inlet front. Event (ii) in the first thermal cell at 0.25 s: -4.978 K against -5 K, within
  0.118 K (the cell's own rise and the front's remainder). The record's applied inlet change
  (-5.000 K, input after minus before) must agree with that response within the same bound.
  Also P(2 s)/P0 = 1.161 > 1.
- Thermal steps. Steps per window pass, counted at the channel solver: internal 1 of 50 ms;
  `internal_matched` and `internal_matched_mean` 5 of 10 ms.
- Planted values. Every judged row (TP1-1 to TP1-5, TP1-5b, TP1-7 to TP1-9, TP1-9b) with
  each judged quantity at 0.9 and 1.1 of its limit, with both signs; one run with a different host tolerance (TP1-1). TP1-11 with a planted
  change of a window's convergence, of the repeat's power, and of each repeat feedback field
  with both signs.

Errors planted in copies of the module (work/tp1/plant/run_plants.sh), each caught by the
default selection:
- boron step sign flipped in `transient()`: the prompt-jump test;
- inlet step set to 0: the inlet-front test;
- the matched solver's `max_time_step` set to 1: the two thermal-step tests of the matched
  runs;
- `abs` dropped in `field_differences`: the limits test and the TP1-11 test;
- `abs` dropped in the TP1-2 balance: the limits test;
- the same-tolerance check of TP1-1 replaced by True: the limits test;
- `inlet_after` recorded as a copy of `inlet_before`: the inlet-front test.

An unplanted copy passes all of them.

## Criteria

Two readings of TP1-5 and TP1-9. As written, TP1-5 and TP1-9 do not say which coolant output of
the GeN-Foam adapter is compared.
- With `coolant="cell"` (the water leaving each cell, the quantity `internal_matched` reports):
  0.0012 ppm, 0.006 K, 3.5e-4 kg/m^3 and 3.2e-4 in the power. Inside the allowed 0.1 ppm,
  0.05 K, 0.05 kg/m^3 and 2e-3. This is the pairing I chose before the runs.
- With the adapter's default `coolant="mean"` (the temperature at the cell's mean enthalpy)
  against the same `internal_matched`: critical boron 10.27 ppm, fuel temperature 2.95 K,
  coolant temperature 2.48 K, coolant density 5.16 kg/m^3, event (i) power 8.0e-3. Outside the
  allowed values, because the two sides report different quantities. The coordinator found in
  the saved fields that the coolant difference is minus half of each cell's rise within 0.13 K.
- TP1-5b and TP1-9b judge the default output against `internal_matched_mean`, which reports
  the same quantity: 0.0014 ppm, 0.0059 K, 3.9e-4 kg/m^3 and 2.5e-4. They pass.

| Id | Subject | Measured | Allowed | Result |
|---|---|---|---|---|
| TP1-1 | internal | converged in 15 iterations | 30 iterations | pass |
| TP1-1 | rattle | converged in 15 iterations | 30 iterations | pass |
| TP1-1 | moose_thm | converged in 15 iterations | 30 iterations | pass |
| TP1-1 | genfoam | converged in 12 iterations | 30 iterations | pass |
| TP1-1 | genfoam_cell | converged in 14 iterations | 30 iterations | pass |
| TP1-1 | internal_matched | converged in 14 iterations | 30 iterations | pass |
| TP1-1 | internal_matched_mean | converged in 12 iterations | 30 iterations | pass |
| TP1-2 | internal | 0.00e+00 | 1.0e-12 | pass |
| TP1-2 | rattle | 1.48e-15 | 1.0e-13 | pass |
| TP1-2 | moose_thm | 1.14e-14 | 2.0e-08 | pass |
| TP1-2 | genfoam | 8.01e-15 | 1.0e-10 | pass |
| TP1-2 | genfoam_cell | 7.80e-15 | 1.0e-10 | pass |
| TP1-2 | internal_matched | 0.00e+00 | 1.0e-12 | pass |
| TP1-2 | internal_matched_mean | 2.11e-16 | 1.0e-12 | pass |
| TP1-3 | rattle vs internal | 0.000301 ppm; Tf 0.000404 K, Tc 3.56e-05 K, rho 0.000228 kg/m^3 | 0.01 ppm; 0.001 K, 0.001 kg/m^3 | pass |
| TP1-4 | moose_thm vs internal | 0.0144 ppm; Tf 0.00732 K, Tc 0.00376 K, rho 0.0075 kg/m^3 | 0.1 ppm; 0.05 K, 0.05 kg/m^3 | pass |
| TP1-5 | genfoam (coolant="cell") vs internal_matched | 0.00122 ppm; Tf 0.00604 K, Tc 8.51e-05 K, rho 0.000346 kg/m^3 | 0.1 ppm; 0.05 K, 0.05 kg/m^3 | pass |
| TP1-5 | genfoam (coolant="mean", default) vs internal_matched | 10.3 ppm; Tf 2.95 K, Tc 2.48 K, rho 5.16 kg/m^3 | 0.1 ppm; 0.05 K, 0.05 kg/m^3 | outside the allowed values (unlike quantities, see the note in the specification) |
| TP1-5b | genfoam (coolant="mean", default) vs internal_matched_mean | 0.0014 ppm; Tf 0.00585 K, Tc 9.85e-05 K, rho 0.000389 kg/m^3 | 0.1 ppm; 0.05 K, 0.05 kg/m^3 | pass |
| TP1-6 | genfoam vs internal | boron +1.400 ppm; Doppler -0.877 K | reported; no criterion | reported |
| TP1-6 | genfoam_cell vs internal | boron -8.867 ppm; Doppler -0.925 K | reported; no criterion | reported |
| TP1-7 | event (i), rattle vs internal | 3.37e-06 over 40 windows | 0.0001 relative | pass |
| TP1-8 | event (i), moose_thm vs internal | 1.38e-03 over 40 windows | 0.002 relative | pass |
| TP1-9 | event (i), genfoam (coolant="cell") vs internal_matched | 3.19e-04 over 40 windows | 0.002 relative | pass |
| TP1-9 | event (i), genfoam (coolant="mean", default) vs internal_matched | 7.96e-03 over 40 windows | 0.002 relative | outside the allowed values (unlike quantities, see the note in the specification) |
| TP1-9b | event (i), genfoam (coolant="mean", default) vs internal_matched_mean | 2.48e-04 over 40 windows | 0.002 relative | pass |
| TP1-10 | event (ii), rattle vs internal | largest 1.20e-06 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), moose_thm vs internal | largest 2.22e-02 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), genfoam vs internal | largest 6.43e-03 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), genfoam_cell vs internal | largest 1.78e-02 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), internal_matched vs internal | largest 1.28e-02 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), genfoam_cell vs internal_matched | largest 6.29e-03 over 40 windows | reported; no criterion | reported |
| TP1-10 | event (ii), genfoam vs internal_matched_mean | largest 5.61e-03 over 40 windows | reported; no criterion | reported |
| TP1-11 | internal | 120 of 120 windows converged; passes per window (i) 3..3, total 120; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (every window, 41 states); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | rattle | 120 of 120 windows converged; passes per window (i) 3..3, total 120; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (every window, 41 states); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | moose_thm | 120 of 120 windows converged; passes per window (i) 3..3, total 120; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (at 2 s only); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | genfoam | 120 of 120 windows converged; passes per window (i) 3..3, total 120; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (at 2 s only); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | genfoam_cell | 120 of 120 windows converged; passes per window (i) 2..3, total 119; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (at 2 s only); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | internal_matched | 120 of 120 windows converged; passes per window (i) 2..3, total 119; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (every window, 41 states); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |
| TP1-11 | internal_matched_mean | 120 of 120 windows converged; passes per window (i) 3..3, total 120; (ii) 3..3, total 120; repeat of (i) from the same steady state: largest relative power difference 0.0e+00, feedback fields 0.0e+00 K or kg/m^3 (every window, 41 states); rollback probe 0.0e+00 K or kg/m^3 | all windows converged; repeat bit-equal (deterministic) | pass |

TP1-11 rests on the host's own records: `converged` and the passes of every window. That a
repeated window starts from the same state is shown three ways. Every window of every run
took 2 or 3 passes, so each was rolled back and repeated 1 or 2 times, and a file-based
participant restores its state from its folder of restart files. A rollback probe before the
first window (save, a 50 ms step with 1.1 times the steady power, restore, the same step) gave
bit-equal feedback fields. Event (i) run a second time from the same steady state gave a
bit-equal power history (relative difference 0) for every adapter, and bit-equal feedback
fields. For the in-process runs the fields are compared in every window (their records now hold
the fields of each window). For the saved MOOSE and GeN-Foam records they are compared at 2 s
only, because those records hold the fields at the end only. All four adapters state
`deterministic = True`, so bit-equality is what TP1-11 asks of them here.

## Steady states and power histories

| Run | Critical boron (ppm) | Doppler (K) | Outlet (K) | Event (i): P/P0 at 0.1, 0.5, 1, 2 s | Event (ii): same |
|---|---|---|---|---|---|
| internal | 446.3638 | 808.823 | 597.2608 | 1.330829, 1.248334, 1.182090, 1.126080 | 1.033462, 1.205682, 1.230522, 1.160837 |
| rattle | 446.3635 | 808.823 | 597.2608 | 1.330828, 1.248330, 1.182089, 1.126080 | 1.033462, 1.205682, 1.230522, 1.160837 |
| moose_thm | 446.3494 | 808.822 | 597.2608 | 1.331515, 1.246963, 1.181160, 1.126034 | 1.018826, 1.203970, 1.235399, 1.160772 |
| genfoam | 447.7639 | 807.947 | 597.2608 | 1.331194, 1.243387, 1.174665, 1.121877 | 1.029495, 1.212570, 1.226715, 1.154609 |
| genfoam_cell | 437.4973 | 807.899 | 597.2608 | 1.331903, 1.238268, 1.165666, 1.114292 | 1.019032, 1.203192, 1.226734, 1.149620 |
| internal_matched | 437.4985 | 807.897 | 597.2608 | 1.331843, 1.237873, 1.165521, 1.114289 | 1.022132, 1.208171, 1.225557, 1.149114 |
| internal_matched_mean | 447.7653 | 807.945 | 597.2608 | 1.331149, 1.243079, 1.174534, 1.121862 | 1.032509, 1.216815, 1.225819, 1.154168 |

## "As it is": differences from the internal solver

Boron, Doppler and outlet: differences of the steady states. Events: `P_run / P_ref - 1` at
the times given. The outlet temperature differs by less than 1e-5 K for every run: it is fixed
by the power and the inlet. The GeN-Foam rows against `internal_matched` are included so that
the default's convention can be read beside the judged pairing.

| Run vs reference | Boron (ppm) | Doppler (K) | Outlet (K) | Event (i): P/P_ref - 1 at 0.1, 0.5, 1, 2 s | Event (ii): same |
|---|---|---|---|---|---|
| rattle vs internal | -0.0003 | -0.0002 | -0.00000 | -3.25e-07, -2.90e-06, -5.29e-07, -3.38e-07 | +3.95e-07, -2.47e-07, -1.79e-08, +1.88e-07 |
| moose_thm vs internal | -0.0144 | -0.0011 | -0.00000 | +5.16e-04, -1.10e-03, -7.86e-04, -4.07e-05 | -1.42e-02, -1.42e-03, +3.96e-03, -5.58e-05 |
| genfoam vs internal | +1.4001 | -0.8765 | +0.00000 | +2.75e-04, -3.96e-03, -6.28e-03, -3.73e-03 | -3.84e-03, +5.71e-03, -3.09e-03, -5.36e-03 |
| genfoam_cell vs internal | -8.8666 | -0.9245 | -0.00001 | +8.07e-04, -8.06e-03, -1.39e-02, -1.05e-02 | -1.40e-02, -2.07e-03, -3.08e-03, -9.66e-03 |
| internal_matched vs internal | -8.8653 | -0.9266 | -0.00001 | +7.62e-04, -8.38e-03, -1.40e-02, -1.05e-02 | -1.10e-02, +2.06e-03, -4.03e-03, -1.01e-02 |
| genfoam vs internal_matched | +10.2655 | +0.0501 | +0.00001 | -4.87e-04, +4.45e-03, +7.84e-03, +6.81e-03 | +7.20e-03, +3.64e-03, +9.45e-04, +4.78e-03 |
| genfoam_cell vs internal_matched | -0.0012 | +0.0020 | -0.00000 | +4.51e-05, +3.19e-04, +1.24e-04, +2.31e-06 | -3.03e-03, -4.12e-03, +9.60e-04, +4.40e-04 |
| internal_matched_mean vs internal_matched | +10.2669 | +0.0480 | +0.00001 | -5.21e-04, +4.21e-03, +7.73e-03, +6.80e-03 | +1.02e-02, +7.15e-03, +2.14e-04, +4.40e-03 |
| genfoam vs internal_matched_mean | -0.0014 | +0.0021 | -0.00000 | +3.41e-05, +2.48e-04, +1.11e-04, +1.27e-05 | -2.92e-03, -3.49e-03, +7.31e-04, +3.83e-04 |

Sensitivity to the thermal step, internal solver only (command `sensitivity`): events (i) and
(ii) with the run `internal` as it is (one thermal step of 50 ms a window) and with the host's
`thermal_max_step` at 10 ms and 2 ms. The neutronics, windows and tolerances are unchanged.

| Event | Thermal step | P/P0 at 0.1, 0.5, 1, 2 s | Change from the 50 ms step | Passes | Converged |
|---|---|---|---|---|---|
| (i) | 50 ms (one a window) | 1.330829, 1.248334, 1.182090, 1.126080 | +0.00e+00, +0.00e+00, +0.00e+00, +0.00e+00 | 120 | True |
| (ii) | 50 ms (one a window) | 1.033462, 1.205682, 1.230522, 1.160837 | +0.00e+00, +0.00e+00, +0.00e+00, +0.00e+00 | 120 | True |
| (i) | 10 ms | 1.331757, 1.247105, 1.180889, 1.125840 | +6.98e-04, -9.85e-04, -1.02e-03, -2.14e-04 | 120 | True |
| (ii) | 10 ms | 1.031442, 1.216319, 1.230483, 1.159133 | -1.95e-03, +8.82e-03, -3.15e-05, -1.47e-03 | 120 | True |
| (i) | 2 ms | 1.331986, 1.246828, 1.180647, 1.125792 | +8.69e-04, -1.21e-03, -1.22e-03, -2.56e-04 | 120 | True |
| (ii) | 2 ms | 1.030917, 1.218770, 1.230317, 1.158797 | -2.46e-03, +1.09e-02, -1.67e-04, -1.76e-03 | 120 | True |

What it shows:
- Event (i): the thermal step alone moves the internal solver's power by up to 1.0e-3 (10 ms)
  and 1.2e-3 (2 ms). MOOSE also takes one 50 ms step, and its difference from the internal
  solver has the same sign and size at 0.1, 0.5 and 1 s (+5.2e-4, -1.1e-3, -7.9e-4 against
  +8.7e-4, -1.2e-3, -1.2e-3 at 2 ms). This makes the time integration a likely large part of
  TP1-8's 1.4e-3, but it is not proof: MOOSE was not rerun with smaller steps.
- Event (ii): the thermal step moves the power by up to 1.1e-2 at 0.5 s, so the time step is of
  the size of the TP1-10 differences. It does not explain MOOSE's -1.4e-2 at 0.1 s, where the
  step accounts for only -2.5e-3.
- From 10 ms to 2 ms the change is about a quarter of that from 50 ms to 10 ms. The 10 ms steps
  of GeN-Foam and the matched solvers leave about 2e-4 (i) and 2e-3 (ii) of time-step error,
  and that error is common to both sides of TP1-9 and TP1-9b.

## Costs in this problem

Wall seconds on one thread; the file-based adapters share their worker with other jobs
(MOOSE: an independent check of the adapter ran on the same worker the whole time; GeN-Foam:
the core benchmark's GeN-Foam transient), so their times include waits in the queue. "s per
TH step" is the thermal wall time of a window pass, one `advance(0.05)`. The repeat of event
(i) with MOOSE ran when the queue was emptier: 413 s against 763 s for the same 120 steps, about
3.4 s per step. The slow test, later still, gave 2.8 s per steady solve (47 s for the 15
iterations) and 339 s for event (i), about 2.8 s per step, with an identical power history (the
same 1.38e-3 against the internal solver). The cost of MOOSE alone on its worker was not
measured. The cost of a GeN-Foam call here, 0.17
to 0.20 s, is likewise an upper bound.

| Run | Steady: iterations, s per TH solve (largest) | Event (i): passes / windows, s per TH step | Event (ii): passes / windows, s per TH step | Wall s (steady, i, ii, repeat) |
|---|---|---|---|---|
| internal | 15, 0.0009 (0.0016) | 120 / 40 (3.00 per window), 0.0017 | 120 / 40 (3.00 per window), 0.0015 | 1.0, 3.8, 3.2, 3.1 |
| rattle | 15, 0.0035 (0.0057) | 120 / 40 (3.00 per window), 0.0037 | 120 / 40 (3.00 per window), 0.0045 | 0.9, 3.8, 5.2, 5.5 |
| moose_thm | 15, 6.7422 (10.2818) | 120 / 40 (3.00 per window), 6.3247 | 120 / 40 (3.00 per window), 6.0735 | 112.1, 762.8, 732.4, 413.3 |
| genfoam | 12, 0.2049 (0.2258) | 120 / 40 (3.00 per window), 0.1717 | 120 / 40 (3.00 per window), 0.1695 | 3.4, 24.1, 24.4, 22.0 |
| genfoam_cell | 14, 0.1909 (0.2104) | 119 / 40 (2.98 per window), 0.1814 | 120 / 40 (3.00 per window), 0.1963 | 3.7, 26.4, 27.8, 32.7 |
| internal_matched | 14, 0.0007 (0.0010) | 119 / 40 (2.98 per window), 0.0043 | 120 / 40 (3.00 per window), 0.0041 | 0.9, 3.5, 3.4, 4.0 |
| internal_matched_mean | 12, 0.0009 (0.0009) | 120 / 40 (3.00 per window), 0.0056 | 120 / 40 (3.00 per window), 0.0052 | 0.8, 4.4, 4.1, 3.5 |

## What each run applied

Read from the records, not from the module's constants. The boron change comes from each
run's boron history (first window minus t = 0). The inlet change comes from the participant's
input before and after the event (in-process runs, rerun after 17:00 with this record key).
For the saved MOOSE and GeN-Foam records, which were not rerun, it is reconstructed from their
t = 0 outlet edit: `T_in' = T(h(T_out,0) - h(T_out,steady) + h(T_in))`.

| Run | Event | Boron change (ppm), from the boron history | Inlet change (K) | Inlet change from |
|---|---|---|---|---|
| genfoam | (i) | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| genfoam | (i) repeat | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| genfoam | (ii) | +0.0000 | -5.000000 | reconstructed from the t = 0 outlet edit |
| genfoam_cell | (i) | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| genfoam_cell | (i) repeat | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| genfoam_cell | (ii) | +0.0000 | -5.000000 | reconstructed from the t = 0 outlet edit |
| internal | (i) | -22.8100 | +0.000000 | participant input |
| internal | (i) repeat | -22.8100 | +0.000000 | participant input |
| internal | (ii) | +0.0000 | -5.000000 | participant input |
| internal_matched | (i) | -22.8100 | +0.000000 | participant input |
| internal_matched | (i) repeat | -22.8100 | +0.000000 | participant input |
| internal_matched | (ii) | +0.0000 | -5.000000 | participant input |
| internal_matched_mean | (i) | -22.8100 | +0.000000 | participant input |
| internal_matched_mean | (i) repeat | -22.8100 | +0.000000 | participant input |
| internal_matched_mean | (ii) | +0.0000 | -5.000000 | participant input |
| moose_thm | (i) | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| moose_thm | (i) repeat | -22.8100 | +0.000000 | reconstructed from the t = 0 outlet edit |
| moose_thm | (ii) | +0.0000 | -5.000000 | reconstructed from the t = 0 outlet edit |
| rattle | (i) | -22.8100 | +0.000000 | participant input |
| rattle | (i) repeat | -22.8100 | +0.000000 | participant input |
| rattle | (ii) | +0.0000 | -5.000000 | participant input |

## What could not be determined

- Where MOOSE's 1.4e-3 in event (i) and its 1.4e-2 at 0.1 s in event (ii) come from. Three
  causes were not taken apart: its axial refinement (4 elements a cell), its compressible
  finite volumes (the mass flow is not held along the channel during a transient, as the
  internal solver holds it), and its time integration. The sensitivity table makes the time
  step a likely large part of event (i), but MOOSE was not rerun with smaller steps. In steady
  state MOOSE is within 0.014 ppm and 0.0075 K.
- What, beyond the time step, makes up the event (ii) differences of the file-based adapters
  (up to 2.2e-2 for MOOSE; 5.6e-3 for GeN-Foam's default against `internal_matched_mean` with
  the same 10 ms steps). TP1-10 expects such differences from how each solver smears a
  temperature front. The thermal-step sensitivity was measured for the internal solver only.
- The cost of the file-based adapters without other jobs on their workers (see costs).
- Sensitivity to the window width and to the neutronics step (one BDF2 step of 50 ms a window)
  was not measured. It is the same for every adapter and does not enter the comparisons.
- The outlet edit of the t = 0 row of event (ii) uses the lowered inlet with the steady
  enthalpy rise, because the input is set before the first window. That row is the state at
  t = 0+, and no criterion uses it.

## Found on the way

- Defect in garnet/benchmarks/neacrp.py. `NEACRPTransientStepper._raw_power_density` takes its
  cross sections from `model.transient_problem_at`, not from the function the stepper was given
  by `set_problem`. A stepper given another problem (here a boron step) would step with one set
  of cross sections and edit the power with another.
  - Workaround: `BoronStepStepper._raw_power_density` in th_four_solvers.py computes the power
    from its own `problem_at_time`.
  - Why it is a workaround: neacrp.py could not be edited while the long benchmark jobs import
    it. The fix is planned after those jobs end, and the override can then be removed.
  - Note of 2026-12-28: the fix is in the final sources (patch of 2026-12-25 18:55, in the
    worktree since 2026-12-26 02:22). `_raw_power_density` takes its cross sections from the
    function the flux solve uses (`solver.problem_at`), the override in th_four_solvers.py is
    removed, and `test_power_edit_uses_the_problem_function_given_to_set_problem` in
    tests/benchmarks/test_neacrp.py tests it. The two entries above describe the state before.
