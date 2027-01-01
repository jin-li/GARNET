# TH coupling: mesh map, host, conformance tests, Rattle adapter

Record of what was run on 2026-12-25 for `garnet/th/mapping.py`, `garnet/th/driver.py`,
`garnet/th/conformance.py` and `garnet/th/adapters/rattle.py` (design: `docs/th_coupling.md`).
Experimental feature. CPU only, one thread; Python 3.12.16, numpy 2.5.5, scipy 1.18.1,
pytest 9.2.0, iapws 1.5.5; Rattle thermal engine of its specification 2.0, found through
`RATTLE_TH_KERNEL`.

```bash
RATTLE_TH_KERNEL=<kernel folder> python -m pytest -q -s \
    tests/verification/test_th_mapping.py tests/verification/test_th_driver.py \
    tests/verification/test_th_conformance_rattle.py \
    tests/verification/test_th_conformance_internal.py tests/verification/test_th_adapters.py
```

| Run | Result |
|---|---|
| with the engine (afternoon) | 128 passed in 47 s |
| without `RATTLE_TH_KERNEL` (afternoon) | 92 passed, 36 skipped in 20 s |
| morning, first three files | 70 passed; 42 passed, 28 skipped without the engine |

Section 0 lists what changed in the afternoon; the tables below give the morning's numbers
where the afternoon did not change them.

## 0. Changes of the afternoon of 2026-12-25

Two of eight errors planted by hand were caught by no test: a transient step of the Rattle
adapter that gave every channel the fuel state of channel 0, and a mesh map that did not
subtract `z_faces[0]`. The first passed because the suite's transients started from a state
in which the two channels were bit-equal (the second channel is a half assembly: half the
rods, half the flow, half the power, so the same power per rod and the same mass flux) and
every transient row scaled the power uniformly; the second because no test used a TH mesh
whose first face is not at zero.

- Conformance suite: the four transient tests (fixed point, relaxation, rollback, bytes) start
  from `transient_start(problem)`: power per rod 1.0 to 0.6 of the reference across the
  channels, tilted towards the inlet (`reference_power(tilt=-0.3)`), inlets 2 K apart. The
  relaxation's power step is +0 % at the inlet to +20 % at the outlet (the axial shape
  changes). New row "fixed point: independence" (from the fixed-point test, allowed value
  the adapter's `independence`): the first fixed-point step repeated from the same snapshot
  with +10 % power in channel 0; no other channel may change (no row with one channel).
  `TESTS` names, `check_*`, `run_all` arguments unchanged; the relaxation's `steps` and `dt`
  were already arguments, reached through `run_all(options={"relaxation": ...})` (now
  tested).
- Solver calls of the whole suite on its reference problem (steady solves + transient steps,
  counted, `work/core-followup/count_calls.py`): 18 + 59 = 77 before, 18 + 60 = 78 after.
- New rows on the reference problem: Rattle fixed point 9.1e-13 K (was 6.8e-13),
  independence 0, relaxation 3.0e-12 K, inertia 3.6e-3; internal fixed point 4.5e-13 K,
  independence 0, relaxation 4.9e-12 K. Since the channels now relax at two rates, the
  internal adapter's "one mode" test runs on one channel.
- Mesh map: a TH mesh from 1.2 m (and a matching one from 0.5 m), with `z_offset` 0 and
  7.5 cm, gives the map of the same mesh shifted to zero, bit for bit.
- Registry `garnet.th.adapters.make(name, problem, **options)`, `NAMES`; an adapter's module
  is imported when it is asked for (`tests/verification/test_th_adapters.py`).
- The five real-case tests of `test_th_driver.py` run with the internal participant as well,
  tolerances unchanged; all pass (numbers in that file's docstring: k 4.2e-8 above Rattle's,
  the same iteration counts and gap ratios to three digits).

Six errors planted in a copy of the tree (`work/core-followup/plants.py`), each caught:

| Plant | Where | Caught by (rows of the suite with the Rattle executable; tests) |
|---|---|---|
| P1 every channel gets channel 0's fuel state in a step | `rattle.py` `_step` | fixed point 379 K, relaxation 204 K; 7 tests |
| P2 `z_faces[0]` not subtracted | `mapping.py` `extruded` | `test_a_th_mesh_whose_first_face_is_not_at_zero` [0, 7.5 cm] |
| P3 channels of the state reversed in a step | `rattle.py` `_step` | fixed point 379 K, relaxation 142 K; 8 tests |
| P4 rod state read upside down in a step | `rattle.py` `_step` | fixed point 162 K, relaxation 36.6 K; 9 tests |
| P5 the other channels get 5 % of channel 0's power change | `rattle.py` `_step` | fixed point: independence 0.016 K; 6 tests |
| P6 a step returns the old state (outputs right, no memory) | `rattle.py` `_step` | relaxation 51.6 K; 9 tests |

With the morning's suite P1, P3 and P5 failed no row; P4 failed fixed point (42.1 K) and
relaxation, P6 relaxation (50.3 K).

Numbers marked (script) were measured with one-off scripts that are not kept; all others are
printed or asserted by the tests.

## 1. Mesh map (`test_th_mapping.py`, 18 tests)

| Check | Measured |
|---|---|
| Power conserved, six random cases (non-matching axial meshes, 15 to 76 % of the power outside every channel) | relative defect 2.2e-16 in a TH cell, 2.8e-16 in the total, 4.3e-16 for mapped plus unmapped |
| Matching meshes (12 TH cells on cells 1 to 12 of a 2 x 2 x 14 grid) | 5 of 13 faces differ in the last bits, by 5.7e-14 cm at most; with the snap 12 axial overlaps, fields reproduced with error 0; without it 17 overlaps and 9.1e-13 K |
| Half-size channel, fill values, mean over the overlapping part, r-z annuli, overlap volumes of a mesh that is not extruded | asserted to round-off |
| Refused | wrong shape, non-finite field, TH mesh outside the neutronics mesh, a channel without a cell, overlaps larger than a cell; the conservation check fails when a map is spoiled |

## 2. Host with mock solvers (`test_th_driver.py`, 22 tests)

The mock pair has a closed-form coupled problem (eigenvalue of the map
`lambda = -V q0 (g_f a_f + g_c a_c + g_rho b)`, fixed point `P* = V q0 / (1 - lambda)`).

| Check | Predicted | Measured |
|---|---|---|
| Contraction, `omega` = 1.0, 0.6, 0.9 | 0.50, 0.10, 0.35 | within 0, 5.1e-12, 1.9e-11; 17, 6, 12 iterations |
| Fixed point, three `omega`, two starts | closed form | within 8.7e-10 K (tolerance 1e-9 K) |
| Non-matching meshes, four settings | direct linear solve of the assembled system | within 1.0e-9 K; 57 % of the power unmapped |
| Asymptotic residual ratio, non-matching | spectral radius 0.916520252307 | 0.916520252308 |
| Anderson (depth 6) | same fixed point | 18 iterations against 356; 16 against 316 on the non-matching meshes |
| Explicit windows | staggered recursion | amplitude 8.7e-15, temperature rise 1.4e-12 K (power at the end, mean power, 4 thermal sub-steps); with 3 neutronics and 2 thermal sub-steps within 1e-12 and 1e-10 K (asserted) |
| Implicit windows | monolithic backward Euler (scalar root) | amplitude 3.4e-12, rise 7.3e-10 K; 7 to 9 passes |
| Explicit against implicit, 2 s in 10 to 160 windows | first order: ratio 2 | amplitude gaps 7.62e-2 to 4.50e-3, ratios 2.039, 2.034, 2.026, 2.016; rise 24.9 to 2.05 K, ratios 1.741, 1.854, 1.922, 1.960 |
| Negative controls of the implicit check (healthy: 2.9e-12, 3.3e-10 K) | must fail | amplitude not restored: 4.05 and 104.6 K; temperature not restored: 0.329 and 57.9 K; a restore that does nothing is refused by the rollback controller |

Also asserted: the result is an evaluated state (k, flux and power bit-equal to a solve with
the returned fields); a divergent map is flagged and not raised; a window in which a solver
raises leaves both solvers at its start.

## 3. Conformance of the Rattle adapter (`test_th_conformance_rattle.py`, 34 tests)

Reference problem: one PWR assembly per channel, two channels (the second a half assembly),
12 cells, 17.7 MW in a chopped cosine. Both engines (the proved executable and the Python
reference) give the same numbers in every row, and the same output bytes in steady state,
transient steps, sub-stepped steps and across a checkpoint written with the other engine.

| Test | Measured | Allowed | Unit |
|---|---|---|---|
| shapes | 0 | 0 | violations |
| zero power | 1.137e-13 | 1e-11 | K |
| balance | 2.222e-15 | 1e-13 | relative |
| causality | 0 | 0 | K |
| independence | 0 | 0 | K |
| rod: pellet, gap, cladding | 3.775e-15 | 1e-11 | relative |
| rod: film | 6.232e-07 | 5e-06 | relative |
| rod: average | 5.000e-03 | 5.000e-03 | relative |
| rod: conductivity integral | 1.098e-05 | 1e-04 | relative |
| fixed point | 9.095e-13 | 1e-10 | K |
| fixed point: independence | 0 | 0 | K |
| relaxation: inertia | 3.593e-03 | 0.5 | fraction |
| relaxation | 2.956e-12 | 1e-09 | K |
| rollback | 0 | 0 | K |
| bytes | 0 | 0 | K |
| water: coolant temperature | 3.064e-05 | 1e-03 | K |
| water: coolant density | 8.644e-05 | 1e-03 | K |
| water: outlet enthalpy rise | 3.982e-05 | 1e-03 | K |

The suite takes 0.24 s with the executable and 1.15 s with the Python reference (19
participants, 77 engine calls; morning) (script). Since the afternoon 78 engine calls.

The row "rod: average" is not a pass of the general statement: the engine's
`fuel_temperature_average` is its nodal quadrature, and its rise over the surface temperature
is below the exact `q' / (8 pi k_fuel)` by the fraction `1 / (2 n^2)` for `n` fuel rings
(5.0e-3, 1.19 K, for 10 rings; measured -2.0e-2, -5.0e-3, -1.25e-3, -3.125e-4 for 5, 10, 20,
40 rings (script)). The adapter states that value as allowed and lists it in `limitations`.
The Doppler temperature does not use the average and is exact to round-off.

Eighteen defects planted in copies of the adapter; each is caught, by these rows (the last
five added in the afternoon):

| Defect | Rows that fail |
|---|---|
| `output()` hands out the stored array | shapes |
| inlet temperature input ignored | zero power |
| enthalpy rise with the wrong sign | balance; water: outlet enthalpy rise |
| heat released in the coolant left out | balance; water: coolant temperature, density |
| cells reported from the outlet downward | causality (both rows); water: coolant temperature, density |
| channels reported in reverse order | zero power; balance; independence (both rows) |
| centre and surface temperature swapped | rod: pellet, gap, cladding; average; conductivity integral |
| Doppler weight reversed | rod: pellet, gap, cladding |
| Nusselt number 10 % high | rod: film |
| transient film 5 % above the steady one | fixed point; relaxation |
| transient step without memory | relaxation: inertia |
| state written in place, snapshot a reference | rollback |
| checkpoint bytes are a handle | bytes (both rows) |
| every channel starts a step from channel 0's fuel state | fixed point; relaxation |
| state channels swapped in a step | fixed point; relaxation |
| inlet temperature of channel 0 for every channel in a step | fixed point; relaxation |
| the others feel a tenth of channel 0's power change | fixed point: independence |
| a step keeps the steady axial power shape | relaxation |

A test that fails does not hide the rows of the others (asserted). Without
`garnet/th/water.py` (its import made to fail) the three water rows say "not checked", the
film is compared with the adapter's own coefficient (3.3e-15) and the other rows pass
(asserted).

## 4. The adapter's own numerics

| Check | Measured |
|---|---|
| Conductivity-integral tables against closed forms | exact at the knots (1e-12 relative); between knots within `max |dk/dT| dT^2 / 8` |
| Fuel centre against the conductivity-integral balance, 257 / 1025 / 4096 knots | 2.5e-2 / 1.6e-3 / 1.1e-4 K with the problem's law (second order in the knot spacing); 2.5e-3 K with the smooth law at the default 1025, of which 0.9e-3 K is the problem's own table |
| Table sizes (water / Reynolds / solid), default 1025 / 4096 / 1025 (script) | coolant temperature 7.7e-4 K at 257 knots, 3.1e-5 at 1025, 2.0e-6 at 4096; film 1.0e-4 with 129 Reynolds knots, 1.4e-6 with 1025, 6.2e-7 with 4096 |
| The suite on nine other problems and states: 3 x 7, 1 x 30, 5 x 24 cells; flow x 0.6 and x 1.5; inlet 520 and 570 K; 12 MPa; 7 MPa with inlet 500 K (script) | film 1.8e-7 to 4.2e-6 (allowed 5e-6), coolant temperature to 9.3e-5 K, density to 8.9e-5 K, enthalpy rise to 8.1e-5 K (allowed 1e-3 K), conductivity integral to 2.3e-5 (allowed 1e-4). At flow x 0.6 and at 12 MPa the outlet is 0.8 K and 1.6 K below saturation: the tests that add power there are refused by the adapter and reported as failed rows ("the test raised ThermalSolveError") |
| Transient of 2 s after +30 % power, engine steps 0.5 to 1/32 s, against a step of 1/1024 s | 1.52, 0.77, 0.39, 0.19, 0.096 K: ratios 1.970, 1.992, 2.006, 2.009 (first order) |
| `max_step` | the sub-steps are engine steps of one call, same bytes as the same steps asked one by one |
| A state outside the tables | refused with the engine's text; the participant stays where it was |
| Margin to saturation (617.94 K at 15.5 MPa) of the reference problem (script) | outlet 597.31 K, 20.6 K below; at 1.3 times the power 606.96 K, 11.0 K below |

Wall time of `advance()` with the default tables, medians of seven calls, two runs (script):

| Problem | Engine | Steady | One transient step | Ten engine steps in one call |
|---|---|---|---|---|
| 2 channels x 12 cells | executable | 2.9 to 3.4 ms | 2.7 to 2.9 ms | 2.3 to 3.5 ms |
| 2 channels x 12 cells | Python reference | 5.2 to 5.3 ms | 6.1 to 7.5 ms | 14 to 17 ms |
| 157 channels x 18 cells | executable | 9.6 to 11.3 ms | 25 to 27 ms | 38 to 40 ms |
| 157 channels x 18 cells | Python reference | 87 to 88 ms | 229 to 242 ms | 1.26 to 1.37 s |

Of the 2.9 ms of the small steady case about 2.7 ms are the engine call itself. The first
participant at a pressure takes 0.6 s (water tables). Save or restore 0.02 to 0.04 ms;
checkpoint 6.0 kB and 0.57 MB.

## 5. Host with real solvers (`test_th_driver.py`, 5 tests x 2 participants; the Rattle half skipped without the engine)

Steady: GARNET's two-group diffusion eigenvalue solver (`EigenStepper`), four assemblies of
slightly different enrichment (2 x 2 x 14 cells: 12 fuel cells between two reflector cells,
zero flux at the top and bottom, reflective sides), cross sections depending on the three
fields, 70.8 MW; Rattle with four channels of 8 cells, so the axial meshes do not match.

| Check | Measured |
|---|---|
| Default tolerances (0.01 K, 0.001 K, 0.01 kg/m^3) | converged in 11 iterations, 0.4 s; k from 1.261015 at the zero-power fields to 1.239101; fuel up to 994.5 K |
| Mapped power against the requested 70.8 MW, every iteration | within 1e-12 relative, and less than 1e-9 of it outside the channels (asserted) |
| Participant's energy balance, every iteration | within its `balance_tolerance` of 1e-13 (asserted) |
| Evaluated state | k and flux are the stepper's last solve; a new stepper given the returned fields gives the same k (1e-8) and power (1e-6) |
| Tolerances 1e-5 K, 1e-6 K, 1e-5 kg/m^3: plain, `omega` = 0.7, a hot uniform start, both, Anderson (depth 5) | 17, 17, 17, 17, 9 iterations; k = 1.239101377 in all five; fields within 6.7e-6 K, 1.7e-7 K, 3.7e-7 kg/m^3 of the plain run |
| Jacobian of the map at the fixed point (finite differences of the two solvers, without the host) | rank 31 of 96 as predicted (32 TH cell powers with a fixed sum): 31st eigenvalue 1.9e-3, 32nd 5.7e-5 |
| Contraction of the plain iteration | spectral radius 0.32508 (a complex pair, period 5.83 iterations); measured geometric mean over two periods 0.32400 |
| Contraction under relaxation | predicted `1 - omega` (the other eigenvalues give 0.2987 and 0.4990 at most); measured 0.3006 to 0.3043 at 0.7 and 0.5016 to 0.5042 at 0.5 |

The last two rows use eigenvalue solves with `tol_source = 1e-11`. With the stepper's default
(`tol_k = 1e-10`, `tol_source = 1e-9`) the fuel residual follows the same rates down to about
5e-7 K and then falls by 0.971 an iteration, the rate of the warm-started eigenvalue solve
(two outer iterations a solve); with `tol_source = 1e-11` that happens at about 9e-9 K
(script). Coupling tolerances must stay above this floor; the defaults are four orders above.

Transient, mock neutronics: the Rattle participant (reference problem of section 3) as the
thermal side of the mock amplitude, a reactivity step of 0.01, 4 s in 8, 16, 32, 64 windows.

| Check | Measured |
|---|---|
| Implicit windows, tolerances 1e-7 K, 1e-8 K, 1e-7 kg/m^3 | every window converged, 13, 8, 5, 4 passes at most; the thermal clock counts accepted steps only and every pass was one engine call |
| Explicit against implicit | amplitude gaps 4.41e-2, 2.49e-2, 1.33e-2, 6.87e-3 (ratios 1.771, 1.872, 1.938); peak fuel temperature 6.32, 3.87, 2.18, 1.16 K (ratios 1.633, 1.778, 1.879): the distance of the ratio from 2 halves with the window |
| `omega` = 0.8 or Anderson (depth 4) inside the windows | same end state: power within 1e-8 relative, fuel within 1e-5 K |
| `power="mean"` | each thermal step received the mean of the mapped powers at the window's start and end (1e-13) |

Transient, real solvers on both sides: GARNET's transient diffusion solver
(`DiffusionTransientStepper`, backward Euler, monolithic step solver, two delayed families,
`tol_step = 1e-8`) for the four assemblies of the steady problem and the Rattle participant,
from their coupled steady state (tolerances 1e-6 K, 1e-7 K, 1e-6 kg/m^3). The power density is
given to the host by a reader (`power_density=`): the fission-energy edit, scaled once at
t = 0.

| Check | Measured |
|---|---|
| Initial state | the transient solver's k at t = 0 equals the steady host's within 3e-12; power in the TH cells within 2.9e-9 relative (script) |
| Null transient, 4 windows of 0.05 s, explicit and implicit | power within 3.9e-11 of the initial power; fields within 1.6e-8 K, 5.3e-10 K, 1.4e-9 kg/m^3 |
| Thermal absorption of the fuel -0.3 % at t > 0, 1 s in 8, 16, 32 windows | power at 1 s: explicit 1.256554, 1.250160, 1.247327; implicit 1.260003, 1.252701, 1.248824 of the initial power (8, 6, 4 passes at most); peak fuel temperature 1034.0 K |
| Explicit against implicit | largest power gap at the eight shared times 9.65e-2, 4.97e-2, 2.51e-2 (ratios 1.941, 1.982); peak fuel temperature at 1 s 4.011, 1.978, 0.983 K (ratios 2.028, 2.012) |
| The same with 64 and 128 windows, implicit tolerances 1e-6 K (script) | temperature gap ratios 2.004, 2.000; power gap at 1 s 3.45e-3, 2.54e-3, 1.50e-3, 8.04e-4, 4.16e-4 (ratios 1.358, 1.698, 1.862, 1.932: the gap changes sign near 0.9 s); each scheme alone converges at first order (implicit: ratios of successive differences 1.88, 1.94, 1.97; explicit 2.26, 2.16, 2.09) |

With the transient solver's default fixed-point step solver the same event did not converge
in a step of 0.25 s (200 sweeps; `tol_step` 1e-10 and 1e-8) (script): the test uses
`step_solver="monolithic"`. The host raised the solver's error; that it leaves both solvers
at the start of the window is asserted with the mock solvers.

## 6. Not covered

- The transient host with a GARNET kinetics solver was run on this one small problem, with
  one backward-Euler step in each window. Sub-steps inside a window (`neutronics_max_step`,
  `thermal_max_step`) were run with the mock solvers only; adaptive steps inside a window
  were not run.
- The host behind `PreciceAdapter` or `MooseExternalApp` has not been run.
- The real steady problem is small (4 channels); no core-size coupled run is recorded here.
- The solid laws, densities and geometry of the reference problem were written from memory
  of the NEACRP benchmark. They equal those `garnet/benchmarks/neacrp.py` takes from the
  KOMODO code (compared by reading, 2026-12-25); they were not checked against the
  benchmark's document. No test depends on their being the benchmark's.
- GPU: not run.
