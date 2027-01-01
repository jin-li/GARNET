# TH coupling: GARNET's own solver (water properties, rod and channel, adapter)

Record of what was run on 2026-12-25 for `garnet/th/water.py`, `garnet/th/channel.py` and
`garnet/th/adapters/internal.py` (design: `docs/th_coupling.md`; the discrete equations are
those of sections 3 to 6 of the Rattle thermal engine's specification, without mixing).
Experimental feature. CPU only, one thread; Python 3.12.16, numpy 2.5.5, scipy 1.18.1,
pytest 9.2.0; optional: iapws 1.5.5 and the Python reference of the Rattle thermal engine,
found through `GARNET_TH_TWIN` (the folder that holds its `frontend.py`).

```bash
python -m pytest -q -rP tests/verification/test_th_water.py \
    tests/verification/test_th_channel.py tests/verification/test_th_conformance_internal.py
python -m pytest -q -rP -m "slow or not slow" -k timing tests/verification/test_th_channel.py
```

| Run | Result |
|---|---|
| the three files | 143 passed, 1 deselected (the 50 000-channel timing, marked `slow`) in 15 s |
| without the engine | 140 passed, 3 skipped |
| without `iapws` | 137 passed, 6 skipped (three comparisons with the package; the three code-to-code tests, whose engine builds its water tables with it) |
| the two timing tests | 2 passed in 12 s |

Numbers marked (script) were measured with one-off scripts that are not kept; all others are
printed or asserted by the tests.

## 1. Water (`test_th_water.py`, 64 tests)

IAPWS-IF97 region 1 and region 4, the 2008 viscosity (without critical enhancement) and the
2011 thermal conductivity with the critical enhancement in its industrial form (0.88 % of the
conductivity at 565 K and 3.05 % at 615 K, 15.5 MPa (script)).

Provenance: the 152 coefficients and the 44 check values were typed from memory of the
releases; no copy of the documents was at hand. The rows below are what speaks for them. A
comparison with the documents themselves has not been made.

| Check | Measured |
|---|---|
| The 44 check values as typed into the test (IF97 tables 5, 7, 35, 36; viscosity table 4; conductivity table 4 and the two industrial region-1 values) | all reproduced to the digits printed, by the functions and by the one-pressure class |
| The same 44 values computed by `iapws` | all equal to the digits printed; ten of the IF97 values are also quoted in that package's documentation strings (script) |
| `iapws`, 500 K to 615 K at 15.5 MPa, 231 states | density 1.50e-14, enthalpy 6.11e-15, c_p 1.05e-13, viscosity 1.89e-14, conductivity 2.22e-14, Prandtl number 1.15e-13 (relative); T(p, h) 2.3e-12 K |
| `iapws`, whole range: region 1 from the saturation line to 100 MPa (360 states); the saturation line (400 points each way); viscosity and conductivity from 273 K to 1173 K and 0 to 1200 kg/m^3 (1518 states) | v 2.7e-14, h 5.2e-14, s 5.2e-14, c_p 4.0e-13, c_v 2.8e-12, speed of sound 1.8e-12; backward equation 2.8e-12 K; the liquid's density 7.2e-14, viscosity 8.2e-14, conductivity with the enhancement 1.3e-13, Prandtl number 1.9e-13; saturation pressure 8.0e-15, saturation temperature 1.1e-11 K; viscosity 1.3e-14, conductivity 2.9e-14 |
| Backward equation T(p, h) against the basic equation, 0.1 to 100 MPa | 23.57 mK at most (the release states 25 mK) |
| T(p, h(p, T)) - T after the two Newton steps, six pressures | 1.7e-12 K (one-pressure class), 3.6e-12 K (functions) (script); asserted below 1e-10 K |
| c_p against a fourth-order difference quotient of h | 4.9e-11 (script); asserted below 1e-9 |
| (dh/dp)_T = v - T (dv/dT)_p; d rho / dp; c_p - c_v, by central differences | 2.2e-7, 8.1e-10, 4.1e-7 (script): the truncation of the differences |
| The saturation equations invert each other, 273.15 K to the critical point | 2.2e-11 K (script) |
| One-pressure evaluation against the sum as printed | within 1.6 (h) and 5.4 (v) units of rounding of the sum of the terms' absolute values on the two sets of states tried (script); asserted 16 and 48 |
| U(h), the integral of the density over the enthalpy, against adaptive quadrature | 5.8e-14 (script) |

The largest differences from `iapws` in c_v and the speed of sound are at 613 K to 623 K
near saturation, where the terms of the basic equation cancel (the sum of their absolute
values is up to 500 times the sum).

## 2. Steady state (`test_th_channel.py`, 39 tests with sections 3, 4 and 7)

A pin cell of a 17 x 17 assembly: rod 9.5 mm, pitch 12.6 mm, 3.658 m, 15.5 MPa, inlet
565.15 K, 3700 kg/(m^2 s), 17.86 kW/m on average in a chopped cosine.

| Check | Measured |
|---|---|
| Energy balance, five channels with random power shapes on uneven cells | 2.2e-16 |
| Closed forms with constant conductivities: film, cladding, gap, pellet, average; rings (1, 1), (4, 3), (10, 2) | 1.5e-14, 9.7e-15, 1.8e-15, 2.0e-15, 2.2e-15 relative |
| Conductivity integral with `k = 1.05 + 2150 / (T - 73.15)`, centre up to 1827 K at 33.1 kW/m | the law as the problem defines it, a table: 2.8e-15 and 4.2e-15 for 257 and 1025 points (script; asserted 1e-12); against the function: 5.99e-5 and 3.74e-6, ratio 16.0 (the table); a table of 200001 points against adaptive quadrature of the function: 9.9e-11 |
| Average fuel temperature with that law (reference: T(r) by root finding, Gauss-Legendre) | 3.883, 0.9932, 0.2497, 0.06251 K too high for 4, 8, 16, 32 rings: orders 1.97, 1.99, 2.00 |
| Order in the cell height, 8 to 64 cells, against the continuous solution | coolant 0.2833, 0.07302, 0.01846, 0.004637 K: orders 1.956, 1.984, 1.993; centre 4.711, 1.187, 0.2971, 0.07428 K: orders 1.988, 1.999, 2.000; with `omega = 1`: 1.001, 0.998, 1.000 |
| Zero power | every temperature within 1.1e-13 K of the inlet temperature |
| Coolant at saturation | refused with the channel and the cell named, in a steady state and in a transient; solved at (1 - 1e-9) of the power that saturates the outlet and refused at (1 + 1e-9); at 17.5 MPa the end of region 1 is named |
| Wall above saturation | solved with the single-phase film; 13 cells counted, superheat 5.695 K |
| Material laws: value, integral, inverse of uneven tables on both look-up paths | to rounding (asserted) |

## 3. Transient

| Check | Measured |
|---|---|
| A steady state under 100 steps of 1 ms, 0.1 s, 10 s; constant and tabulated solids | 2.3e-13, 2.3e-13, 4.5e-13 K |
| The step's linear equations, written out in the test, at the new state: from a steady state and in mid-transient, steps of 0.02 s to 20 s that move the fuel by up to 284 K, weights (1/2, 1) and (0.7, 0.4), three blocks of levels | 4.5e-14 of the linear power (rod rows) or the cell power (coolant) at most |
| Implicit Euler equations with the film coefficient and coolant mass of the old state | residual of second order in the change: orders 1.94 to 1.99 (changes halved three times); rod rows with constant properties 1.6e-14 |
| 32, 7, 3 blocks of levels against one, 20 steps | 1.1e-12, 4.5e-13, 4.5e-13 K |
| Rod of one heat capacity (conductivities 1e15 W/(m K)): exponential, tau = 0.19281 s | 0.22793, 0.11517, 0.057888, 0.029020 K at 2 tau for 16 to 128 steps: orders 0.985, 0.992, 0.996; 3.5e-12 K from the closed form of implicit Euler |
| Slowest radial mode of the pellet (Bessel, Biot number 57.84, rate 0.299890 1/s) | 8.008e-3, 2.014e-3, 5.043e-4 relative for 8, 16, 32 rings: orders 1.991, 1.998 |
| Energy accounting over 2 s with power, mass flow and inlet temperature changing, tabulated solids, 25 to 400 steps | (stored + removed - generated) / generated: 1.719e-4, 8.412e-5, 4.159e-5, 2.067e-5, 1.031e-5: orders 1.031, 1.016, 1.008, 1.004; the stored energy changes by 0.250 of the generated |
| The fields at the end of that transient with 40, 80, 160, 320 steps: differences between successive runs | centre (moved by 104.0 K) 0.5637, 0.2720, 0.1335 K: orders 1.051, 1.027; Doppler 0.2943, 0.1436, 0.07092 K: 1.035, 1.018; cladding surface 0.04457, 0.02261, 0.01138 K: 0.979, 0.990; coolant 0.02168, 0.01140, 0.005868 K: 0.928, 0.958 |
| Step of the inlet temperature (0.1 K; coolant velocity 4.9838 m/s) | new coolant in the channel after 0.2 s and 0.4 s: 0.99687 m and 1.99376 m (velocity x time 0.99676 m, 1.99352 m; between the bounds of the two densities to 1e-9); half-height speed 4.9842, 4.9844, 4.9845 m/s for 64, 128, 256 cells and its distance from velocity x time 0.0127, 0.0064, 0.0033 m; monotone. With `omega_t = 1/2` the front undershoots by 21 % (script) |

## 4. Code to code: the Rattle thermal engine (3 tests, skipped without it)

The engine's reference pin cell (32 cells, 8 fuel rings, 2 cladding rings), the gap
conductance on the pellet surface (`r_gap` given to the engine's front end, which otherwise
puts it at the mean gap radius). The engine takes the same step (same weights, same single
linearisation) and reads water and solid properties from tables; this solver evaluates
functions. Largest differences, K unless said:

| Case | Engine's tables | Coolant | Density, kg/m^3 | Film, W/(m^2 K) | Cladding surface | Pellet surface | Centre | Doppler | Face enthalpy, J/kg |
|---|---|---|---|---|---|---|---|---|---|
| steady, constant solids | 1025 | 6.96e-5 | 1.71e-4 | 5.64e-2 | 6.40e-5 | 6.40e-5 | 6.40e-5 | 6.40e-5 | 6.98e-10 |
| steady, constant solids | 4096 | 4.41e-6 | 1.08e-5 | 3.54e-3 | 4.52e-6 | 4.52e-6 | 4.52e-6 | 4.52e-6 | 6.98e-10 |
| transient, constant solids | 1025 | 9.81e-5 | 2.60e-4 | 8.31e-2 | 4.12e-4 | 1.34e-4 | 6.40e-5 | 1.12e-4 | 1.04e-1 |
| transient, constant solids | 4096 | 7.37e-6 | 2.35e-5 | 5.14e-3 | 1.07e-4 | 3.20e-5 | 5.14e-6 | 2.27e-5 | 3.04e-2 |
| steady, laws | 4096 water, 1025 solid | 4.41e-6 | 1.08e-5 | 3.54e-3 | 4.52e-6 | 1.79e-4 | 1.32e-3 | 5.12e-4 | 6.98e-10 |
| steady, laws | 4096, 4096 | 4.41e-6 | 1.08e-5 | 3.54e-3 | 4.52e-6 | 1.28e-5 | 9.11e-5 | 3.29e-5 | 6.98e-10 |
| transient, laws | 4096, 1025 | 4.60e-5 | 1.78e-4 | 1.13e-2 | 7.09e-4 | 5.17e-3 | 1.84e-2 | 6.62e-3 | 3.57e-1 |
| transient, laws | 4096, 4096 | 1.51e-5 | 5.83e-5 | 5.65e-3 | 1.75e-4 | 1.45e-3 | 4.18e-3 | 1.55e-3 | 1.06e-1 |

Transients: power times 1.5 at once, mass flow down 10 % and inlet up 3 K over the first
second, 60 (laws: 40) steps of 0.05 s; the peak centre temperature moves by 202.7 K and
151.5 K. Laws: Fink's UO2 and MATPRO Zircaloy as the engine's front end has them, 2.6 % of
the power released in the coolant; this solver takes them as tables of 16385 points.

What the differences are: the engine's tables. Where a table gives a value the difference
falls with the square of its spacing (from 1025 to 4096 points by a factor 15.8 in the
steady state, 14.5 for the centre with the laws, 13.3 for the coolant in a transient);
where its slope is used it falls with the spacing itself (a factor 3.9 for the cladding
surface in a transient: the lagged heat capacity of the coolant is the slope of the
engine's temperature table; 4.4 for the centre with the laws: the engine's conductivity is
constant between its points). 4096 points is the engine's limit.
The steady face enthalpies are the same running sums in both. The tests assert four times
the values measured at 4096 points, and the ratios.

The average fuel temperature is compared in the engine's weights (node volumes; same
agreement as the other columns). The engine's own average is below this solver's
(trapezoidal rule in r^2, exact for a parabola) by `(T_centre - T_surface) / (4 n^2)` for
`n` rings: up to 2.649 K here.

## 5. Conformance (`test_th_conformance_internal.py`, 41 tests)

**Note of 2026-12-28.** The values of this section's table were measured with the conformance
suite as it stood in the morning of 2026-12-25. That afternoon the suite's transient tests were
given another starting state and another power step, which changes the measured values of the
internal adapter on the reference problem: fixed point 4.5e-13 K and relaxation 4.9e-12 K
(`core.md`, section 0). A run of 2026-12-28 printed 4.547e-13 K, 4.948e-12 K and an inertia of
3.594e-3. The allowed values are unchanged, and the table below is kept as it was written.
The test counts given in the section headings of this record are likewise those of its date.

The shared suite on its reference problem, and the largest value on four other meshes (one
channel; 5 x 30; 3 x 7 with rings (3, 1); 2 x 12 with one fuel ring and no direct heating).
With `block_cells` 1 and 15 and `omega_t` 0.5 and 0.75 every row passes as well (asserted).

| Test | Reference problem | Other meshes | Allowed | Unit |
|---|---|---|---|---|
| shapes | 0 | 0 | 0 | violations |
| zero power | 2.274e-13 | 2.274e-13 | 1e-10 | K |
| balance | 1.169e-16 | 4.209e-16 | 1e-12 | relative |
| causality | 0 | 0 | 0 | K |
| independence | 0 | 0 (not checked with one channel) | 0 | K |
| rod: pellet, gap, cladding | 3.775e-15 | 3.775e-15 | 1e-12 | relative |
| rod: film | 3.331e-15 | 3.775e-15 | 1e-12 | relative |
| rod: average | 4.441e-16 | 8.882e-16 | 1e-12 | relative |
| rod: conductivity integral | 6.106e-15 | 1.377e-14 | 1e-11 | relative |
| fixed point | 2.274e-13 | 4.547e-13 | 1e-10 | K |
| relaxation: inertia | 3.420e-3 | 3.689e-3 | 0.5 | fraction |
| relaxation | 3.183e-12 | 5.684e-12; one fuel ring: 6.42e-10 after the suite's 40 steps, 4.547e-13 after 60 | 1e-9 | K |
| rollback | 0 | 0 | 0 | K |
| bytes | 0 | 0 | 0 | K |
| water: coolant temperature | 1.137e-13 | 1.137e-13 | 1e-10 | K |
| water: coolant density | 2.387e-13 | 2.446e-13 | 1e-10 | K |
| water: outlet enthalpy rise | 3.201e-14 | 3.658e-14 | 1e-10 | K |

- Relaxation: what is left after the suite's 40 steps of 5 s is the tail of the rod's slowest
  mode under implicit Euler, not rounding: 1.93e-5, 7.74e-9, 3.18e-12 K after 20, 30, 40
  steps (rate 0.237 1/s), 4.5e-13 K after 60 and 80. A rod of one ring is slower (0.182 1/s:
  2.63e-4, 4.12e-7, 6.42e-10 K) and would fail the stated 1e-9 K with a slightly slower rod;
  the test of that mesh gives it 60 steps.
- The suite's water rows use `garnet.th.water`, the module this solver uses. For this adapter
  they show that the properties are taken at the cell's mean enthalpy (and the film row that
  the film is Dittus-Boelter), not that the water is right; that is section 1.
- With `omega` other than 1/2 the adapter does not state `water`, says so in `limitations`,
  and the suite leaves those rows unjudged (asserted).
- Eleven adapters with a defect built in each fail the test it concerns: 1e-9 K in a
  temperature (zero power, fixed point, water: 1.0e-9 K against 1e-10 K allowed), 1e-6 J/kg
  in the enthalpy rise (balance 5.2e-12 against 1e-12), 1e-8 K in the centre or the average
  and 1e-9 K in the cladding surface (rod: 2.1e-11, 4.2e-11, 4.4e-11 against 1e-12),
  1e-8 kg/m^3 in the density (5.5e-9 K against 1e-10 K), 1e-8 K in a step (relaxation), an
  output that depends on the number of calls by 1e-12 K a call (rollback 5.0e-12 K, bytes
  1.9e-12 K, against 0). Cross-talk between channels and an influence from above fail
  independence and causality.
- Also asserted: every output of the contract is given; a refused solve leaves the
  participant as it was; diagnostics count the cells with the wall above saturation (0 and
  10 at 1.0 and 1.3 times the power); a checkpoint of other weights or another mesh is
  refused; a window through `RollbackController` is bit-equal; the energy accounting through
  the participant is first order (8.385e-5, 4.237e-5, 2.130e-5: orders 0.985, 0.992); the
  package imports and solves with `iapws` blocked.

## 6. Behind the host (script)

No test of these three files drives the adapter through `garnet/th/driver.py`. One run by a
script: the four-assembly case of `tests/verification/test_th_driver.py` (GARNET's diffusion
solver, 2 x 2 x 14 cells; 4 channels of 8 cells, 10 fuel rings), with this adapter in the
place of the Rattle adapter, and the Rattle adapter (its executable engine) on the same case.

| Run | This adapter | Rattle adapter | Difference |
|---|---|---|---|
| `coupled_steady`, tolerances 1e-6 K, 1e-7 K, 1e-6 kg/m^3 | converged in 19 iterations; k 1.239101418; peak fuel temperature 994.5103 K; balance 2.1e-16 | 19 iterations; k 1.239101376; 994.5104 K | k 4.2e-8; fuel temperature 4.8e-4 K, coolant temperature 3.9e-5 K, density 2.4e-4 kg/m^3; power 7.8e-7 relative |
| `coupled_transient` without an event, 4 windows of 0.05 s, both schemes | power within 9.6e-11, fields within 1.8e-8 K, 4.7e-10 K, 1.2e-9 kg/m^3 | 3.9e-11; 1.6e-8 K, 5.3e-10 K, 1.4e-9 kg/m^3 | |
| thermal absorption of the fuel lower by 0.3 %, implicit windows: P/P0 at 1 s for 8, 16, 32 windows | 1.260000, 1.252702, 1.248821 (all windows converged) | 1.260003, 1.252701, 1.248824 | 3.2e-6, 9.9e-7, 2.8e-6; fuel temperature at 1 s 3.6e-3, 3.4e-3, 2.4e-3 K |
| the same: explicit against implicit windows, the largest gap in P/P0 at the eight times the runs share, and the gap in the peak fuel temperature at 1 s | 0.0965, 0.0497, 0.0251 (ratios 1.94, 1.98); 4.01, 1.98, 0.99 K (2.03, 2.01) | 0.0965, 0.0497, 0.0251; 4.01, 1.98, 0.98 K | |

A thermal solve of this case took 0.7 ms in the steady iteration (the Rattle adapter's
2.8 ms). The differences between the two adapters are of the size that section 4 finds for
the engine's tables.

## 7. Timings (one core, NumPy; printed, not asserted)

Best of 20 calls (3 for the large case); the range of eight (four) runs at load averages of
4 to 5 on a 32-core machine. At a load average of 10 the same tests took up to twice as
long.

| Problem | Solids | Steady | One transient step |
|---|---|---|---|
| 193 channels x 32 cells | constant | 1.1 to 1.4 ms (0.18 to 0.22 microseconds a cell) | 2.6 to 3.9 ms (0.42 to 0.63) |
| 193 channels x 32 cells | tables | 1.6 to 2.3 ms (0.25 to 0.38) | 4.4 to 7.2 ms (0.71 to 1.16) |
| 50 000 channels x 32 cells | constant | 0.31 to 0.37 s (0.19 to 0.23) | 0.82 to 0.97 s (0.52 to 0.60) |
| 50 000 channels x 32 cells | tables | 0.48 to 0.56 s (0.30 to 0.35) | 1.39 to 1.59 s (0.87 to 1.0) |

The large case takes 0.97 GB at its largest (tables; a steady solve and one step) (script).
Of a step with constant solids half is the water properties (evaluated twice for each
cell); with tables they are about 30 % and the table look-ups 40 % (profile, script).

## 8. Can the tests fail? (script)

37 single changes made to the loaded modules, never on disk: a coefficient of each water
formulation changed by 1e-7 to 2e-6, one Newton step instead of two, the gap conductance at
a radius 0.5 nm larger, the Nusselt constant by 4e-8, a linear in place of the logarithmic
cladding conductance, volumes, storage, each term of the transient's linear system by 1e-6
to 1e-2, the weights, the block recurrence, the checks of range. With the engine absent
every one fails at least one test. Three things this showed:

- Before the test of the step's linear equations existed, two changes of the transient
  linearisation (the lower-face term of the film row by 1 %; the lagged film coefficient
  taken with the problem's mass flow instead of the step's) failed the code-to-code tests
  only. They now fail without the engine, and a change of the pivot's `omega_t` term fails
  that test and no other.
- A change of 1e-6 in one coefficient of the saturation equations moves no printed digit of
  the release's check values; only the comparisons with `iapws` catch it.
- Assertions of the water tests at 1e-13 sat within 1 % of the value measured (9.9e-14);
  they were replaced by bounds in units of rounding of the sums of the terms.

## 9. Not covered

- The coefficients and check values of the water formulations have not been compared with
  the IAPWS documents themselves (section 1).
- The array module `xp` other than NumPy (CuPy) has not been run.
- The error of the time step is measured against closed forms of linear problems (one heat
  capacity, the radial mode), through the energy accounting and by self-convergence. The
  engine takes the same linearised step, so the comparison with it does not measure it, and
  no solver that iterates the nonlinearity within a step was compared.
- The channel tests run at 15.5 MPa (and at 17.5 MPa for the end of region 1 only).
- `fuel_temperature_average` is second order in the ring width for a temperature-dependent
  conductivity: 1.0 K too high at 8 rings and 0.6 K at 10 for 30.6 kW/m.
- The run behind the host (section 6) is a script, not a test, and on four channels; no
  core-size coupled run is recorded here.
