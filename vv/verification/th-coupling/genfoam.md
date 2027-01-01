# TH coupling: the GeN-Foam adapter

Record of what was run on 2026-12-25 for `garnet/th/adapters/genfoam.py` and
`tests/benchmarks/test_th_genfoam.py` (design: `docs/th_coupling.md`, sections 2, 3, 6 and 7).
Experimental feature. CPU only. GARNET side: Python 3.12.16, numpy 2.5.5, scipy 1.18.1,
pytest 9.2.0, one thread. GeN-Foam: tag `GeN-Foam-final` on OpenFOAM v2506, run by the worker
loop `tools/th_spool_worker.sh` in the GeN-Foam container, one process on one core for each
run. Every number below is printed (`measured: ...`) or asserted by a test of the file unless it
is marked otherwise. In the commands, `<spool>` stands for the folder that holds the solver
workers' spool queues in the workspace.

```bash
# the GeN-Foam tests, through the spool (about 10 minutes)
GARNET_GENFOAM_SPOOL=<spool>/genfoam python -m pytest -q -rs -s \
    tests/benchmarks/test_th_genfoam.py
# with the Rattle engine for its one comparison
RATTLE_TH_KERNEL=<kernel folder> GARNET_GENFOAM_SPOOL=... python -m pytest -q -s -k rattle \
    tests/benchmarks/test_th_genfoam.py
# without GeN-Foam: the file, reader and state tests only
python -m pytest -q tests/benchmarks/test_th_genfoam.py
```

| Run | Result |
|---|---|
| through the spool with `RATTLE_TH_KERNEL`, the whole file (final conformance suite) | 75 passed in 576 s |
| the same without `RATTLE_TH_KERNEL` | 74 passed, 1 skipped (the Rattle comparison) |
| without GeN-Foam | 20 passed, 55 skipped in 3.3 s |

## 1. What the adapter does

It writes a GeN-Foam case from the `ThermalProblem` in plain Python (no OpenFOAM tool, no
blockMesh), runs `GeN-Foam` through a runner (`SpoolRunner` here), and reads the result files.

- Mesh: one region; every channel is its own column of hexahedra with no point or face in common
  with any other, cross-section `flow_area + n_rods pi r_co^2`, the problem's axial cells cut
  into `axial_refinement` parts; a guard column of one cell without power comes first (below).
- Porous medium: `volumeFraction = n_rods pi r_co^2 / cross-section`, `Dh` the problem's,
  `NusseltReynoldsPrandtlPower` (0.023 Re^0.8 Pr^0.4), friction 0.184 Re^-0.2. A fractional rod
  count enters only through these ratios.
- Rod: `nuclearFuelPin` with the problem's radii and gap conductance, `fuel_rings + 1` pellet
  nodes, two cladding nodes. Its cladding conductivity and heat capacity are scaled so that the
  two nodes have the problem's logarithmic conductance and total heat capacity
  (`effective_cladding`). Constant solid properties only (below).
- Water: tables against temperature from `garnet.th.water` (IF97 region 1, IAPWS 2008/2011)
  every 0.25 K at the problem's pressure, linear in GeN-Foam; energy variable
  `sensibleInternalEnergy`, which for this equation of state is the enthalpy at that pressure.
- Power: `(1 - f) P` uniformly in the pellet (`powerDensityNeutronics`), `f P` in the coolant
  (`powerDensityNeutronicsToLiquid`).
- Steady: pseudo-time steps of 1e4 s (8 a run, 10 outer iterations each) until no temperature
  changes by more than 1e-9 K over a step; transient: one run for each `advance(dt)`, implicit
  Euler in steps of at most `max_time_step` (0.01 s), 8 outer iterations.
- State: a folder of the restart fields (`T`, `U`, `p`, `p_rgh`, the fluxes, the pin's radial
  temperatures and surface values), written once and never changed; the participant holds an
  immutable handle (`GeNFoamState`) whose folder goes with its last reference.
  `state_to_bytes` packs the files, `state_from_bytes` unpacks them into a new folder.
- Outputs: the contract's required and optional outputs; `coolant_temperature` at the mean of
  the enthalpies entering and leaving a cell (GeN-Foam's upwind cell value is the water leaving
  it), `fuel_temperature_average` by the trapezoidal rule in r^2 over the pin's nodes.

Repaired today: the readers of OpenFOAM lists. `_read_internal` and `_read_patch` now read every
form OpenFOAM v2506 writes (`uniform v`, `N(...)` on one line, the count on its own line, `N{v}`
for equal values, vectors on one line or one per line) and refuse a list of another length, an
unended list or a non-number. The test file had no test that ran without GeN-Foam; it now has 20
(section 6).

## 2. Limitations (the adapter's `limitations`, with their measured sizes)

| Departure from the thermal problem | Size |
|---|---|
| Constant solids: a law is replaced by its value at `solid_reference_temperature` (refused without it) | reference problem (laws) at 900 K / 600 K against GARNET's solver with the laws: pellet centre -48 to +37 K, Doppler -14 to +11 K, average -2 to +23 K, surface and cladding <= 0.5 K; conductivity-integral row 0.268 |
| Upwind convection: the rod exchanges heat with the water leaving its GeN-Foam cell | every rod temperature high by half a cell's coolant rise: +0.54 to +2.28 K on the reference problem (12 cells), halves with each doubling of `axial_refinement` (2.17, 1.08, 0.54 K) |
| Film coefficient at the water leaving the cell, Reynolds number from the cell-centre velocity | +1e-3 to +5e-3 relative against GARNET's solver (182 W/(m^2 K)); -0.12 to -0.006 K in the rod temperatures; with the same scheme 34 W/(m^2 K); in the cell below a cell with +50 % power +2.1e-3 (0.05 K in its rod): causality holds for the coolant, not the rod |
| Continuity and momentum solved: mass flow differs along a channel in a transient | outlet over inlet up to +2.4 % while an inlet step of +10 K passes; +0.31 % after +20 % power; pressure drop 37.7 kPa (no property reads it) |
| Cladding: two nodes; the inner node holds 40 % of the capacity (half the thickness: 48 %) | 0.18 K at the cladding's inner surface 0.1 s after +50 % power against a fine radial mesh; without the compensation the difference across the cladding is 0.136 % low and the rod stores 2.3 % less heat |
| Pellet: 11 equally spaced nodes | exact in a steady state (8e-15); in a transient as far from a fine mesh (40/32 rings) as GARNET's solver with 10 rings: 0.38 K at 0.1 s |
| Implicit Euler, 8 outer iterations a step | first order: halving 0.01 s changes the temperatures by 0.02/0.04/0.10 K at 0.2/1/5 s after +50 % power; 8 outer iterations against 30: 5e-6 K (steps of 0.01 s) |
| Water tables, linear between knots every 0.25 K | 3.2e-6 (density), 3.4e-5 (c_p) relative; 3.2e-4 K in an enthalpy difference over the whole liquid range; 3e-5 K and 9e-5 K against IF97 on the reference problem |
| Steady state by pseudo-time iteration | rounding-level dependence on the start (1e-12 K): zero power, causality, independence, rod, fixed point stated to 1e-10 instead of 0 |
| One linear system for all columns | independence 4e-12 K (4 channels) to 7e-12 K (50 channels) in a steady state, 0 in a transient step |
| Pin model's first cell in the first step of a run | taken out by the guard cell; without it 0.19 K in one step where 0.096 K is right, 1.9 K after 20 advances |
| Single-phase liquid only | a coolant outside the table's liquid range raises ThermalSolveError; a wall above saturation keeps the single-phase film |

**Note of 2026-12-28, on GeN-Foam versions.** The option `effective_cladding` does two things:
it gives the two cladding nodes the logarithmic conductance, and it compensates a defect of
`nuclearFuelPin` in the version tested here (tag `GeN-Foam-final`, commit 652b3da), which
computes the area of the first cladding node with the pellet's node spacing, so that the
cladding nodes carry less heat capacity than the cladding's cross-section gives
(`_pin_node_areas` holds both area sums). The successor repository, foamForNuclear, has the
same lines on its branch `master` (read at e8808664) and corrected ones on its branch `develop`
(read at fe710b6 of 2026-12-26; the changes page of its documentation names the correction).
With a corrected version the adapter's compensation is wrong: it would raise the cladding's
heat capacity by the ratio of the two area sums. The adapter has no option for such a version
and was not run with one; until it has, it is to be used with `GeN-Foam-final` or a version
that has the same lines.

## 3. Conformance (`garnet.th.conformance`, final suite of 2026-12-25 afternoon)

`test_conformance[*]`: the reference problem (2 channels of 12 cells, the laws at 900 K / 600 K),
adapter defaults, `relaxation` with the default 40 steps of 5 s.

| Row | Measured | Allowed | Why this allowed value |
|---|---|---|---|
| shapes | 0 | 0 | |
| zero power | 8.0e-13 K | 1e-10 K | steady iteration's rounding (1e-12 K measured) |
| balance | 4.9e-15 | 1e-10 | |
| causality | 0 K | 1e-10 K | as zero power |
| independence | 4.2e-12 K | 1e-10 K (contract 0) | one linear system for all columns |
| rod: pellet, gap, cladding | 3.8e-15 | 1e-10 | |
| rod: film | 0.0982 | 0.112 | half the transfer units of a GeN-Foam cell, computed for the problem (upwind; limitation 2) |
| rod: average | 1.6e-15 | 1e-10 | |
| rod: conductivity integral | 0.268 | 0.28 | constant solids; value measured on this problem with these temperatures, not a bound for another |
| fixed point | 4.7e-12 K | 1e-10 K | |
| fixed point: independence | 0 K | 1e-10 K | |
| relaxation: inertia | 4.3e-3 | 0.5 | |
| relaxation | 8.1e-11 K | 1e-8 K | stalls at (time constant / step) x rounding; 8.9e-12 K with steps of 0.1 s |
| rollback | 0 (bit-equal) | 0 | |
| bytes | 0 (bit-equal) | 0 | |
| water: coolant temperature, density, outlet rise | 3.2e-5, 8.5e-5, 3.3e-5 K | 1.43e-3 K | twice the tables' enthalpy and density errors over the whole liquid range (a priori) |

`test_conformance_on_other_meshes` (`run_all`; 3 channels of 7 cells with 3 fuel rings; 1 channel;
two GeN-Foam cells to a cell; relaxation 30 steps of 5 s): every row passes; the largest values
are film 0.168 of 0.185 (7 cells), conductivity integral 0.215 / 0.268 / 0.268, independence
5.1e-12 K, fixed point 4.8e-12 K, relaxation 9.3e-12 K (steps of 0.1 s). With `coolant="cell"` the film row is 2.3e-3 of 5.1e-3 and the water rows show the
half cell (2.28 K, and 2.31 K in density) and are not stated.

## 4. Code to code: GARNET's own solver (`test_code_to_code_on_the_reference_problem`)

The reference problem with the adapter's defaults against `InternalParticipant` with its
defaults (omega = 1/2, the laws). Transient: +10 % power, 2 s, steps of 0.01 s on both sides
(GeN-Foam in advances of 0.1 s).

| Output | Steady | 2 s | Cause, measured |
|---|---|---|---|
| fuel_temperature_centre | 45.0 K | 47.6 K | constant solids 47.1 K (49.7 K at 2 s) |
| fuel_temperature_average | 24.8 K | 24.7 K | constant solids 23.6 K |
| fuel_temperature (Doppler) | 12.2 K | 12.0 K | constant solids 13.8 K (14.0 K) |
| fuel_temperature_surface, clad_temperature_inner | 2.56 K | 3.48, 3.02 K | constant solids 0.47 K (1.32, 0.85 K at 2 s: the constant heat capacity) + the half cell |
| clad_temperature_outer | 2.17 K | 2.39 K | half a GeN-Foam cell's coolant rise 0.54 to 2.28 K, film coefficient -0.12 to -0.006 K, rest 3.2e-5 K; 1.08 K and 0.54 K with 2 and 4 cells to a cell |
| heat_transfer_coefficient | 182 W/(m^2 K) | 210 | evaluated at the water leaving the cell (+1e-3 to +5e-3); 34 with the same scheme (its Reynolds number) |
| coolant_density | 2.1e-4 kg/m^3 | 0.203 kg/m^3 | at 2 s the constant solids (0.23 kg/m^3 between GARNET's solver with and without the laws: the rod's heat capacity releases heat at another rate); GeN-Foam's own part 0.031 kg/m^3 |
| coolant_temperature | 3.2e-5 K | 0.076 K | |
| outlet_enthalpy_rise | 5e-10 J/kg | 405 J/kg | constant solids 477 J/kg |

What the transient adds to the steady difference (GeN-Foam against GARNET's solver with the
same constants): at most 0.085 K (cladding surface) and 0.031 kg/m^3; with the same convection
scheme (omega = 1, `coolant="cell"`) the whole difference at 2 s is 0.007 K and 0.016 kg/m^3
(GeN-Foam's mass flow along the channel and its film coefficient). Time integration: half the
time step changes both codes by 0.0159 K, alike to 2e-3 K: the same implicit Euler. Water
tables: a table four times finer changes no output by more than 2e-4 (K, kg/m^3) and the film
coefficient by 0.03 W/(m^2 K). The earlier comparisons on two channels of 8 cells with
constant solids (power step +50 %, inlet step +10 K, fine radial mesh, the Rattle engine:
rod temperatures less the half cell and the film term 3.9e-5 K) are in the test output.

## 5. Cost (`test_cost`, through the spool, fastest of 3 or 5)

From the run before the last; the last run gave the same within 10 % (50 channels: steady 0.554 s, start-up 0.090 s).

| Channels of 16 cells | Steady solve | of it: files / start-up / solve | One transient step | Each further step in one advance | Checkpoint bytes |
|---|---|---|---|---|---|
| 1 | 0.115 s | 0.004 / 0.055 / 0.056 | 0.065 s | 5.7 ms | 14.8 kB |
| 4 | 0.145 s | 0.013 / 0.064 / 0.068 | 0.076 s | 6.7 ms | 33.5 kB |
| 50 | 0.597 s | 0.091 / 0.078 / 0.427 | 0.155 s | 43 ms | 332 kB |

Every `advance()` starts one GeN-Foam process (the steady solve may start more, up to
`steady_max_runs`; one was enough in every solve measured, also from a uniform start). The
start-up is the spool (0.010 s fastest, 0.020 s median, a job running `true`), the start of the
GeN-Foam process (0.051 s fastest for `GeN-Foam -help`; one-off script
`work/genfoam/spool_latency.py`), and the reading and writing of the case. It dominates a
single transient step up to a few channels (0.055 of 0.065 s with one channel) and is half of
it with 50; the steady solve is dominated by its 8 pseudo-time steps from 4 channels on, and
with 50 channels by GeN-Foam's own time (0.44 s). What would remove the start-up: one GeN-Foam
process kept alive across `advance()` calls, taking each new input from a file or socket
between time steps (a function object compiled into GeN-Foam, or a preCICE adapter on both
sides). That is a C++ build in the solver's container and a second protocol for the state, not
small; it was not built.

## 6. Tests

- Without a solver (20): the import uses numpy and scipy only; without GeN-Foam exactly the tests
  that run it are skipped and the others pass; the OpenFOAM list forms (8 forms and 4 refusals);
  patch values; lists of lists; writers and readers round trip bit-equal; the mesh as written
  (closed cells, face orientation, cell volumes, patch order, no shared point, zones); the
  dictionaries (fraction, Dh, pin geometry, cladding compensation, power integrals 1e-13, the
  water tables to the last digit); water tables against `garnet.th.water` (errors fall as the
  square of the knot spacing); the state handle; checkpoint bytes byte for byte in the same and
  a new participant, another problem refused; a failed run with a fake runner changes nothing.
- With GeN-Foam (55): case and checkMesh, energy balance, other pressures, zero power, causality,
  independence, rod differences, cladding, stored heat, fixed point, relaxation, steady
  continuation, rollback, state folders, bytes, continued runs, guard cell, temperature-dependent
  solids, failed runs (exit code, time-out, missing or broken files, beyond saturation, no
  steady end), time step and outer iterations, mass flow, the earlier validated case and its
  three transients, GARNET's solver (steady, transient, laws, reference problem), the Rattle
  engine, the conformance suite (11 tests, other meshes, `coolant="cell"`), cost.
