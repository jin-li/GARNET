# Coupling with thermal-hydraulic solvers (experimental)

This document specifies one interface through which GARNET's neutronics is coupled with a
thermal-hydraulic (TH) solver of a water-cooled core, and lists the solvers that implement it.
It builds on the protocol of [coupling.md](coupling.md), section 8: a solver that is a
`garnet.rollback.Steppable` with named inputs can be driven by any host. What is added here is
the TH side: a solver-neutral description of the thermal problem, the names and units of the
exchanged fields, the map between the two meshes, a host that runs both solvers in one process,
and a set of tests that every TH solver must pass behind the interface.

Status: experimental. Nothing here changes an existing module.

## 1. One interface, one adapter per solver

The interface has four parts. Only the last one is written per solver.

| Part | Module | What it fixes |
|---|---|---|
| Thermal problem | `garnet/th/problem.py` | Geometry, flow, rod, material laws and closures of the thermal problem, in SI units, independent of any solver |
| Participant contract | `garnet/th/participant.py` | Inputs, outputs, clock, checkpoint: what a TH solver must do when it is driven |
| Mesh map and host | `garnet/th/mapping.py`, `garnet/th/driver.py` | Power from neutronics cells to TH cells, TH fields back to neutronics cells; the steady and transient coupling iterations |
| Adapter | `garnet/th/adapters/<solver>.py` | Translates the thermal problem into the solver's own input, runs it, reads its results, keeps its state |

Adapters: `internal` (GARNET's own rod-and-channel solver, `garnet/th/channel.py`), `rattle`
(the proved engine, an external executable), `moose_thm` (MOOSE's thermal-hydraulics module, an
external executable driven through input files) and `genfoam` (GeN-Foam, likewise).

What the interface cannot make equal is said by each adapter in `limitations` (for example a
solver that takes only constant solid properties) and measured by the comparisons of section 8.

The four adapters side by side (measured on 2026-12-25; the records under
`vv/verification/th-coupling/` have the detail, and each adapter's `limitations` the full list):

| | `internal` | `rattle` | `moose_thm` | `genfoam` |
|---|---|---|---|---|
| How the solver runs | in process | in process, through the engine's own Python layer | input files and a runner; one MOOSE process per channel and call | input files and a runner; one GeN-Foam process per call |
| Extra options a caller must give | none | the engine's folder (or `RATTLE_TH_KERNEL`) | `runner`, `work_dir` | `runner`, `work_dir`, and reference temperatures for the solids |
| Solid properties | the problem's laws | the problem's laws as tables | the problem's laws | constants only: the laws at the reference temperatures |
| Coolant | enthalpy balance, second order in a steady state | the same | compressible finite volumes, 4 elements a cell | first-order upwind; the output is rebuilt to the cell's mean enthalpy |
| What the rod exchanges heat with | the cell's mean coolant temperature | the same | the fluid of each element | the water leaving the cell, up to half a cell's rise warmer |
| Steady energy balance it states | 1e-12 | 1e-13 | 2e-8 | 1e-10 |
| Conformance rows where its tolerance is looser than the default (section 7) | none | `film` 5e-6 | `zero_power` 3e-8 K, `causality` 2e-5 K, `film` 2.5e-4 | `independence` 1e-10 K, `film` 0.112 |
| Rows without a default, as it states them: `average`, `integral`, `water` | 1e-12, 1e-11, 1e-10 | 5e-3, 1e-4, 1e-3 | 1e-9, 1e-6, 4e-3 | 1e-10, 0.28, 1.4e-3 |
| One call, one channel of 16 cells (the one-assembly problem TP1, from its run records, machine under load) | 0.9 ms a steady solve, 1.5 to 1.7 ms a time step | 3.5 ms, 3.7 to 4.9 ms | 6.7 s, 3.4 to 6.3 s (1.6 s a time step and 2 to 6 s a steady solve on a free machine, `moose-thm.md`) | 0.20 s, 0.16 to 0.23 s |
| One call, 47 channels of 16 cells (NEACRP case A2, from the run records) | 1.3 ms a steady solve, 2.8 ms a time step | 7 ms, 14 ms | 22 s, 14 s | 1.1 s, 0.45 s |
| Critical boron against `internal`, one assembly (TP1) | | -0.0003 ppm | -0.014 ppm | +1.40 ppm |
| Critical boron against `internal`, NEACRP case A2 | | -0.0003 ppm | -0.014 ppm | +5.2 ppm |
| Doppler temperature against `internal`, case A2, steady | | -0.0002 K | -0.002 K | -7.9 K |
| Highest fuel centre temperature against `internal`, case A2, steady | | -0.001 K | -0.04 K | -226 K |

The interface makes the call, the units, the meshes, the definitions of the outputs and the
handling of state the same for all four. It does not make the solvers' models the same: GeN-Foam
with constant solid properties stays 5 ppm and 8 K (Doppler temperature) away from the others in
the benchmark's full-power case and gives a highest fuel centre temperature 226 K lower, and
says so (the record's reading of the cause, with the share of each effect not measured: the
conductivity of the fuel at its reference temperature of 900 K is far above the one at the
centre of the hottest rod). Where a solver's own cell value is not the
quantity the contract defines, the adapter converts it (GeN-Foam's upwind cell value against the
temperature at the cell's mean enthalpy: 10.3 ppm in the critical boron of one assembly on the
benchmark's thermal mesh, section 8).

## 2. The thermal problem (`ThermalProblem`)

Closed parallel channels, single-phase water flowing upward, one representative fuel rod for
each channel. All quantities are SI. Arrays over channels have length `n_channels`; `z_faces`
has `n_cells + 1` entries, ascending, with the inlet at `z_faces[0]`.

| Field | Unit | Meaning |
|---|---|---|
| `z_faces` | m | Axial cell faces of the heated length |
| `n_rods` | - | Fuel rods in each channel (may be fractional: a half assembly) |
| `flow_area` | m² | Flow area of each channel |
| `hydraulic_diameter` | m | Of each channel; used in the Reynolds and Nusselt numbers |
| `mass_flow` | kg/s | Of each channel, constant along it |
| `inlet_temperature` | K | Of each channel |
| `pressure` | Pa | One value; water properties are evaluated at it |
| `rod.fuel_radius`, `rod.gap_width`, `rod.clad_thickness` | m | Pellet radius, gap width, cladding thickness |
| `rod.fuel`, `rod.clad` | W/(m K), J/(m³ K) | `conductivity` and `volumetric_heat_capacity`, each a constant or a `Table` of temperature (piecewise linear, held constant outside its range) |
| `rod.gap_conductance` | W/(m² K) | Between pellet surface and cladding inner surface, per unit pellet surface |
| `rod.doppler_weight` | - | `a` in `T_doppler = (1 - a) T_centre + a T_surface` |
| `rod.direct_fraction` | - | Fraction of a cell's power released in the coolant; the rest is released in the pellet, uniformly over its cross-section |
| `rod.fuel_rings`, `rod.clad_rings` | - | Requested radial resolution; a solver may use its own |
| `heat_transfer` | - | `"dittus-boelter"`: `Nu = 0.023 Re^0.8 Pr^0.4` with bulk properties, heat-transfer area the cladding outer surface |
| `water` | - | `"if97"`: IAPWS-IF97 at `pressure`, with the IAPWS viscosity and conductivity formulations |

The heated perimeter of a channel is `n_rods * 2 pi r_co` with `r_co = fuel_radius + gap_width +
clad_thickness`. Axial conduction in rod and coolant is neglected. Mixing between channels is
not part of version 1 of the problem.

## 3. The participant contract (`ThermalParticipant`)

A participant is a `Steppable` (`time`, `advance`, `save_state`, `restore_state`,
`state_to_bytes`, `state_from_bytes`) with `set_input(name, values)` and `output(name)`.
Arrays over the TH mesh have shape `(n_channels, n_cells)`.

Inputs:

| Name | Shape | Unit | Meaning |
|---|---|---|---|
| `power` | `(n_channels, n_cells)` | W | Heat released in each cell (rod and coolant together). Required |
| `mass_flow` | `(n_channels,)` | kg/s | Replaces the problem's value. Optional |
| `inlet_temperature` | `(n_channels,)` | K | Replaces the problem's value. Optional |

Outputs:

| Name | Shape | Unit | Required |
|---|---|---|---|
| `fuel_temperature` | cells | K | yes: the Doppler temperature of section 2 |
| `coolant_temperature` | cells | K | yes: bulk temperature at the cell's mean enthalpy |
| `coolant_density` | cells | kg/m³ | yes |
| `fuel_temperature_average` | cells | K | optional: the mean over the pellet cross-section. A solver that reports a nodal sum instead states the difference in `limitations` and in its `conformance` values |
| `fuel_temperature_centre`, `fuel_temperature_surface` | cells | K | optional |
| `clad_temperature_inner`, `clad_temperature_outer` | cells | K | optional |
| `heat_transfer_coefficient` | cells | W/(m² K) | optional |
| `outlet_temperature` | channels | K | optional |
| `outlet_enthalpy_rise` | channels | J/kg | yes: enthalpy at the outlet minus enthalpy at the inlet, of the enthalpy the solver's energy equation carries (the total enthalpy for a solver that models kinetic energy), so that `mass_flow * outlet_enthalpy_rise` is the heat carried away |

Semantics:

- `mode` is `"steady"` or `"transient"`. In steady mode `advance(dt)` solves the steady state of
  the current inputs and moves the clock by `dt` (pseudo time). In transient mode it integrates
  from the current state over `dt` with the inputs held at their current values (they are the
  values at the end of the step). `start_transient()` switches the mode; the last steady state
  is the initial state. The clock keeps the pseudo time of the steady solves unless
  `start_transient(time=...)` sets it, for example to the neutronics clock.
- A snapshot from `save_state()` can be restored any number of times, and later steps do not
  change it. `state_to_bytes()` gives the same state for a host that stores it itself.
- The same state and inputs give the same outputs.
- `limitations` lists, in words, where the participant departs from the thermal problem.
- `balance_tolerance` is the relative steady energy balance the participant guarantees:
  `sum(mass_flow * outlet_enthalpy_rise)` equals `sum(power)` within it. `balance()` gives the
  relative difference for the last solve, with the inputs that solve was made with. During a
  transient it is not small: it is the heat being stored in rod and coolant.
- A solve that fails raises `ThermalSolveError` and changes nothing. A state outside a solver's
  model (for example boiling in a single-phase solver) is such a failure, not a clamped result.

The base class in `garnet/th/participant.py` keeps the clock, the inputs, the outputs and the
checkpoint; an adapter implements `_solve_steady(inputs)` and `_step(state, inputs, dt)`.

## 4. The mesh map (`ChannelMap`)

Neutronics cells and TH cells are related by overlap volumes. For a Cartesian or extruded
neutronics mesh the map is a channel number for each radial cell (-1: no channel) and the
overlap lengths of the two axial meshes.

- Power: `P[c, k] = sum over neutronics cells j of overlap(c, k, j) * q_j`, with `q` in W/cm³.
  The sum of `P` equals the integral of `q` over the mapped cells; the map checks this.
- Fields: a neutronics cell receives the overlap-weighted mean of the TH cells it lies in; a
  cell with no channel receives a fill value.
- A neutronics cell that lies only partly in the TH mesh (an axial reflector cell that reaches
  into the heated length, for example) receives the mean over the overlapping part. Its power is
  mapped for that part only; the rest is reported as `unmapped_power` and reaches no channel.
- The axial meshes need not match. Faces of the two meshes that are meant to coincide are
  snapped together (centimetres on one side, metres on the other), so that matching meshes
  hand fields over bit for bit.
- Units: neutronics lengths in cm and power density in W/cm³ (GARNET's), TH lengths in m.

## 5. The host (`garnet/th/driver.py`)

`coupled_steady` iterates `x -> neutronics -> power -> TH -> G(x)` on the TH fields `x`
(`fuel_temperature`, `coolant_temperature`, `coolant_density`), with constant relaxation or
Anderson acceleration on `x`. It stops when `max |G(x) - x|` is below a tolerance given per
field, and returns the evaluated state: `k`, flux and power belong to the `x` they were computed
with, and the TH response `G(x)` is within the tolerances of it.

- The test is on the residual `G(x) - x`, not on the size of the last step (under relaxation the
  step is smaller than the residual).
- Default tolerances: 0.01 K (fuel temperature), 0.001 K (coolant temperature), 0.01 kg/m³.
  They must stay above what the two solvers resolve with their own stopping tests.
- Starting fields: those given, else the participant's present fields, else its answer to zero
  power.
- An iteration that does not converge in `max_iterations` is returned with `converged = False`;
  nothing is raised. A `ThermalSolveError` is not caught.

`coupled_transient` marches in windows. Explicit: the neutronics advances over the window with
the TH fields of the window start, then the TH solver advances with the window's power.
Implicit: both solvers are rolled back to the window start and the window is repeated until the
TH fields at its end stop changing. Both use `RollbackController`.

- The explicit scheme lags the feedback by one window (first order in the window width). The
  implicit scheme gives the neutronics the TH fields at the window end.
- The power a window's thermal step receives is the mapped power at the window end (`power =
  "end"`, the default) or the mean of start and end (`power = "mean"`), which deposits the
  energy of a fast power change at second order in the window width.
- An implicit window that does not converge in `max_iterations` passes is accepted as it is and
  recorded with `converged = False`. If a solver raises inside a window, both solvers are put
  back to the start of that window and the exception is raised again.
- Times in the result are on the neutronics clock.

Both hosts take `monitor(neutronics, thermal) -> dict`: scalars the caller wants in the history
of every iteration or window (the boron of a critical-boron search, a peak temperature). Under a
boron search `k` is 1 by construction and the boron is the result; the host does not know it,
the monitor carries it. `coupled_transient` also takes `on_window(window)`, called once when a
window has been accepted, for progress lines of a long run; it changes no result.

Starting a transient takes three steps, in this order: hand the steady TH fields to the
transient neutronics stepper (`apply_feedback(neutronics, fields, channel_map, fill)`, the
mapping step the hosts use themselves), initialise that stepper, and call
`thermal.start_transient(time=...)` with the neutronics start time.

`fill` values are handed to the neutronics unchanged; what they mean belongs to the problem. A
problem may accept `nan` as "no value here" (the NEACRP model then uses the nearest cell of the
column that has one).

The neutronics side is any stepper with named inputs: its `problem_at(inputs)` receives the
three fields on the neutronics cells and returns the cross sections. How cross sections depend
on them belongs to the problem (a benchmark's formula, a library), not to the coupling.

The same participants can sit behind `PreciceAdapter` or `MooseExternalApp`, because they are
`Steppable`; that has not been run.

## 6. External solvers (`garnet/th/runner.py`)

An adapter of an external solver writes input files into a case folder, asks a runner to run a
command there, and reads the result files. `LocalRunner` starts the command as a subprocess.
`SpoolRunner` writes a job file into a spool folder and waits for a worker loop
(`tools/th_spool_worker.sh`) that runs where the solver is installed, for example in the
solver's container. The state of such a participant is a folder of restart files that is never
changed once written.

The two file-based adapters (`moose_thm`, `genfoam`) take two options that the in-process ones
do not: `runner` (a runner object) and `work_dir` (the folder for their case and state folders).
`adapters.make("genfoam", problem)` without them is an error; this is the one place where the
call is not the same for every solver.

How the spool behaves:

- One worker serves one spool folder and runs one job at a time, the oldest first. It renews
  `worker.alive` every 2 s, also while a job runs. Several clients may share a spool: their jobs
  queue. A second worker needs a spool folder of its own.
- A queued job waits as long as the worker is alive or busy. `run()` raises `RunnerError` only
  if no worker was alive or busy for `start_timeout` (60 s) in a row, or if the job was queued
  longer than `queue_timeout` (3600 s; `None` for no limit). In both cases the job is withdrawn.
- A job with a `timeout` is stopped by the worker when it runs longer; `run()` then raises.
- An adapter turns a `RunnerError` into `ThermalSolveError`, and a failed solve changes nothing
  (section 3), so the host can retry the window or stop.

Cost. Each call of a file-based adapter starts the solver anew: it writes the input, starts one
or more solver processes, and reads the results. For MOOSE 1.3 s of the 1.6 s of a one-channel
time step is the start of the process; for GeN-Foam a call costs 0.1 to 0.2 s. The interface
does not prescribe this: an adapter that keeps a solver process alive between calls, or that
talks to it through a coupling library, fits the same contract. Neither was built.

## 7. Conformance tests (`garnet/th/conformance.py`)

Every adapter is run through the same tests (`run_all`); each can fail. A test compares a
measured number with the value the adapter states in its `conformance` dictionary. The defaults
of the base class are those of a solver that follows the thermal problem exactly; an adapter
that needs a looser value overrides the entry and says why in `limitations`.

| Test | Statement |
|---|---|
| shapes | Outputs have the documented shapes and finite values, and `output()` hands out copies |
| zero power | With no power every temperature equals the inlet temperature |
| balance | Steady state: `sum(mass_flow * outlet_enthalpy_rise) = sum(power)` within `balance_tolerance` |
| causality | Steady state: power added in cell `k` changes no coolant value below `k` |
| independence | Steady state: power added in one channel changes nothing in another |
| rod | Constant conductivities, uniform power: the pellet, gap and cladding differences equal their formulas (`T_centre - T_surface = q' / (4 pi k_fuel)` and so on). Further rows: the film difference against Dittus-Boelter with IAPWS properties (`film`), the pellet average (`average`), and the pellet difference with a temperature-dependent conductivity against its conductivity integral (`integral`) |
| water | Coolant temperature, density and outlet enthalpy rise against IAPWS-IF97 at the cell's mean enthalpy (`water`) |
| fixed point | After `start_transient()` a step with unchanged inputs changes nothing. Further row: a step with the power of one channel raised changes nothing in the other channels |
| relaxation | After a change of power the transient tends to the new steady state. Further row: the first short step covers less than half the way (a step without memory fails) |
| rollback | Save, step with other inputs, restore, step: equal to the step without the detour |
| bytes | `state_from_bytes(state_to_bytes())` restores the same state |

The transient tests start from a steady state that differs from channel to channel (power per
rod, inlet temperature) and is not symmetric in height, so that a state stored for the wrong
channel or upside down is noticed. The rows in brackets (`film`, `average`, `integral`, `water`)
are judged only for an adapter that states a value for them; `film` falls back to `rod`.
`garnet/th/water.py` is the reference of the `film` and `water` rows for every adapter; its own
evidence is `tests/verification/test_th_water.py`. On the reference problem the suite makes 18
steady solves and 60 transient steps; the number and width of the relaxation steps are options.

## 8. Test problems and what each must show

Public data only: the NEACRP 3-D PWR rod-ejection benchmark (Finnemann and Galati,
NEACRP-L-335), with the cross sections, rod data, kinetics data and thermal card taken from the
sample inputs of the MIT-licensed code KOMODO (`garnet/benchmarks/neacrp.py`). The published
reference solution is the one tabulated in `REFERENCES` there.

The criteria below were written on 2026-12-25 at 14:28, before any of the runs they judge (the
only coupled results known then were two smoke runs: case A2 steady on the mesh r=4, nz=57 with
1174.1 ppm, and the first 0.3 s of case A1). A criterion that fails stays in the record as
failed; none is changed after the run.

Known limit of the neutronics, measured without feedback: on GARNET's uniform finite-volume
mesh the rod worth of the zero-power cases is off by -3.1 % (A1), +0.7 % (B1), +0.9 % (C1) at
r=4, nz=28, and by -1.0 %, -0.2 %, -0.4 % at r=8, nz=57. In a super-prompt-critical ejection the
power peak follows about the square of (worth - beta), and A1's worth is 1.08 beta: there a 1 %
error of the worth is a 14 % error of (worth - beta). The peak of the zero-power cases therefore
tests the neutronics mesh more than the coupling, and no criterion is put on it.

### TP1, one assembly, all four adapters

One fuel assembly of the NEACRP core with its axial reflectors, reflective on the sides, at the
rated power of one assembly (2775 MW / 157), one TH channel; the same host calls with each
adapter from `garnet.th.adapters.make`. These criteria were written on 2026-12-25 at 15:26, after
the uncoupled comparisons of the two file-based adapters with the internal solver and before
any TP1 run. What was known then: uncoupled, MOOSE agrees with the internal solver within
0.004 K in steady state and 0.06 K in the feedback fields after a 2 s transient; GeN-Foam takes
constant solid properties only and is 12 K away in the Doppler temperature, with the coolant
within 1e-4 K; in the benchmark's case A2 on r=2 GeN-Foam's critical boron is 5.0 ppm above the
internal solver's.

"Matched" means: the internal solver given the model an adapter declares for itself (for
GeN-Foam: the same constant solid properties and the upwind options of the internal solver), so
that what is left is the adapter's handling of the solver, not the solver's model.

Steady state with critical boron search, each adapter on its own:

| Id | Statement | Allowed |
|---|---|---|
| TP1-1 | Each of the four adapters converges with the same host call and tolerances | 30 iterations |
| TP1-2 | Each adapter's energy balance | its own `balance_tolerance` |
| TP1-3 | Rattle against internal: critical boron; each TH field | 0.01 ppm; 0.001 K, 0.001 kg/m³ |
| TP1-4 | MOOSE against internal: critical boron; each TH field | 0.1 ppm; 0.05 K, 0.05 kg/m³ |
| TP1-5 | GeN-Foam against the matched internal solver: critical boron; each TH field | 0.1 ppm; 0.05 K, 0.05 kg/m³ |
| TP1-6 | GeN-Foam against the internal solver as it is: critical boron, Doppler temperature | reported; no criterion (declared limitation) |

Transients of 2 s in implicit windows of 50 ms, each adapter from its own steady state:
(i) a reactivity step of about 0.25 $ at t = 0 (the same change of the model for every adapter);
(ii) the inlet temperature lowered by 5 K at t = 0.

| Id | Statement | Allowed |
|---|---|---|
| TP1-7 | Event (i), Rattle against internal: power in every window | 1e-4 relative |
| TP1-8 | Event (i), MOOSE against internal: power in every window | 2e-3 relative |
| TP1-9 | Event (i), GeN-Foam against the matched internal solver: power in every window | 2e-3 relative |
| TP1-10 | Event (ii), all adapters: power history next to the internal solver's | reported; no criterion (the solvers differ in how they smear a temperature front) |
| TP1-11 | Every window of every adapter converges, and an implicit window that is repeated starts from the same state (the file-based adapters restore theirs from files) | all windows converged |

Note of 2026-12-25 16:24, written after the TP1 runs. TP1-5 and TP1-9 as written above do not
say which coolant output of the GeN-Foam adapter is compared, and the two possible outputs are
different quantities. The internal solver with its upwind weight (`omega = 1`) reports the
temperature of the water leaving a cell, which is what GeN-Foam's own cells hold; the adapter's
default output (`coolant="mean"`) is rebuilt to the contract's definition, the temperature at
the cell's mean enthalpy. The worker evaluated both criteria with the adapter's `coolant="cell"`,
the pairing in which both sides report the same quantity (its choice, made before its runs, after
the adapter's uncoupled test): 0.0012 ppm, 0.006 K, 3.5e-4 kg/m³ and 3.2e-4, inside the allowed
values. With the adapter's default output the same comparison gives 10.27 ppm, 2.95 K in the
fuel temperature, 2.48 K in the coolant temperature, 5.2 kg/m³ and 8.0e-3, outside them: as
written, with the output the adapter gives by default, TP1-5 and TP1-9 are not met. In the saved coolant temperatures this difference is half of each cell's temperature
rise within 0.13 K (the cells of the benchmark's thermal mesh are up to 30 cm high and heat the
water by up to 5 K). Both results stay in the record. To judge the adapter with the output it
gives by default, two criteria were added at the time of this note, before the run that
evaluates them. They were written after the result above was known, and they compare the
default output with a reference rebuilt to the same convention: they test the adapter's rebuild
of the output, nothing more.

| Id | Statement | Allowed |
|---|---|---|
| TP1-5b | GeN-Foam with its default output against the matched internal solver whose coolant outputs are rebuilt in the same way (temperature at the mean of the enthalpies entering and leaving a cell, density at that temperature): critical boron; each TH field | 0.1 ppm; 0.05 K, 0.05 kg/m³ |
| TP1-9b | Event (i), the same pair: power in every window | 2e-3 relative |

### TP2, NEACRP hot full power, steady state with critical boron (cases A2, B2, C2)

| Id | Statement | Allowed |
|---|---|---|
| TP2-1 | Internal and Rattle adapters, same mesh: critical boron | 0.05 ppm |
| TP2-2 | Internal and Rattle adapters, same mesh: each TH field | 0.05 K, 0.05 kg/m³ |
| TP2-3 | Meshes r = 2, 4, 8 (nz = 57): the change of the critical boron from one mesh to the next shrinks | by 2 or more |
| TP2-4 | Critical boron at r = 8 against the published 1160.6, 1189.4, 1160.6 ppm | 10 ppm |
| TP2-5 | Energy: heat carried by the coolant against mapped power; unmapped power against total | 1e-10; 1e-4 |

**Note of 2026-12-25 19:12, after the r = 8 runs of A2 and B2.** TP2-3 is met for A2 with no
margin (changes of 17.10 and 8.45 ppm, ratio 2.023) and is not met for B2 (16.990 and 8.496 ppm,
ratio 1.9998 against 2 required). It stays recorded as failed for B2. The threshold was badly
chosen: the uncoupled model had shown ratios of 2.08 and 2.20 on these meshes for cases B1 and C1
before the criterion was written (`neacrp-neutronics.md`, section 3.3), and 2.84 and 3.24 for
case A1 up to r = 16. What the failure shows is that on r = 2, 4, 8 the error still falls with
the mesh width and not yet with its square. A limit of the mesh refinement is therefore given as
a band, between the series continued at its observed ratio and at ratio 4: critical boron
1157.4 to 1162.8 ppm for A2 (published 1160.6) and 1184.6 to 1190.2 ppm for B2 (published 1189.4).
TP2-4 is met for both (1165.64 ppm, +5.04; 1193.05 ppm, +3.65).

**Note of 2026-12-26 05:00, after the r = 8 run of C2.** On the half core C2 reproduces A2's
steady state on every mesh (on r = 8: critical boron within 2e-10 ppm, highest centre temperature
within 2e-8 K). TP2-3 and TP2-4 are therefore met for C2 with A2's numbers: ratio 2.023, and
1165.64 ppm, +5.04.

### TP3, NEACRP rod ejection (5 s)

Mesh r = 4, nz = 57 unless said otherwise; implicit windows of KOMODO's widths (full power:
10 ms to 1 s, then 100 ms; zero power: 5 ms to 1 s, then 50 ms).

| Id | Statement | Allowed |
|---|---|---|
| TP3-1 | Case A2, internal and Rattle adapters: total power in every window | 1e-4 relative |
| TP3-2 | Case A2, internal and Rattle adapters at 5 s: each TH field | 0.05 K, 0.05 kg/m³ |
| TP3-3 | Case A2, first 0.5 s, mesh r = 2, windows of 20, 10, 5 ms: the gap between explicit and implicit windows in the power at 0.5 s shrinks with the window | ratio between 1.6 and 2.4 |
| TP3-4 | Full-power cases against the published reference: maximum power (108.0, 106.3, 107.1 % for A2, B2, C2) | 1.0 % of rated power |
| TP3-5 | Full-power cases: time of the maximum (0.10, 0.12, 0.10 s) | 0.03 s |
| TP3-6 | Full-power cases: power at 5 s (103.5, 103.8, 103.0 %) | 0.5 % of rated power |
| TP3-7 | Full-power cases: core-average Doppler temperature at 5 s (554.6, 552.0, 553.5 °C) | 5 K |
| TP3-8 | Full-power cases: highest fuel centre temperature at 5 s (1691.8, 1588.1, 1733.5 °C) | 25 K |
| TP3-9 | Full-power cases: core outlet temperature at 5 s (324.6, 324.7, 324.5 °C) | 1 K |
| TP3-10 | Zero-power cases: power at 5 s (19.6, 32.0, 14.6 % for A1, B1, C1) | 2 % of rated power |
| TP3-11 | Zero-power cases: core-average Doppler temperature at 5 s (324.3, 349.9, 315.9 °C) | 10 K |
| TP3-12 | Zero-power cases: maximum power and its time are reported next to the reference (117.9 % at 0.56 s, 244.1 % at 0.52 s, 477.3 % at 0.27 s) with the rod worth of the same mesh | no criterion (see above) |

Note of 2027-01-01: since this date `REFERENCES` holds the report's digits of Table 3.1 for the rod
worth (821.8, 89.5, 831.0, 99.1, 958.0, 78.1 pcm) and of Table 3.2 for the time of the maximum
of B1 and C1 (0.517 and 0.268 s). The row TP3-12 was written with the rounded values and no
verdict changes; `report` now prints the new digits in the rows TP3-12 and TP4-6.

Definitions used, since the benchmark report itself was not at hand: power is the total fission
power over the rated 2775 MW; the Doppler temperature of a cell is `0.3 T_centre + 0.7
T_surface` and its core average is weighted with the fuel volume; the outlet temperature is the
temperature of the mixed outlet flow (flow-weighted enthalpy); the centre temperature is that of
the average rod of an assembly layer.

**Note of 2026-12-25 18:52, after the runs of cases A2 and B2.** TP3-8 is not met on the mesh it
was written for: 1665.2 °C for A2 (26.6 K low) and 1560.3 °C for B2 (27.8 K low), with 25 K
allowed. It stays recorded as failed. What was measured afterwards:

- The shortfall is already in the steady state before the ejection (1645.2 and 1548.2 °C); the
  rise during the 5 s is 20.0 K and 12.1 K.
- No cause was found in this model's rod solution. The steady centre temperature does not depend
  on the number of radial rings (10, 20 and 40 agree to 1e-12 K), the material laws equal
  KOMODO's within 6e-6, and KOMODO's convention for the gap (conductance on the cladding's inner
  radius) would lower the value by another 4.4 K. The rod model and the gap convention of the
  reference code are not known. (Revised 2026-12-26 05:00: this item first began "It is not the
  rod model", which claims more than was checked.)
- It follows the radial mesh of the neutronics. Case A2, steady, r = 2, 4, 8: 1618.89, 1645.20,
  1657.71 °C. The change halves with the mesh width (26.32 K, then 12.51 K). The limit of the
  refinement lies between the series continued at this ratio and at ratio 4: 1661.9 to
  1669.0 °C. The power of the hottest cell over the core mean is 2.1619, 2.1931, 2.2078, with the
  limit between 2.2128 and 2.2211; a published table gives 2.221 for this state. The hottest cell
  gains 18.3 K per 1 % of power. (Revised 19:12: the first version of this note gave only the
  upper ends, 1669.0 °C and 2.2211, as if they were the limits.)
- A finer thermal layout adds to it. With 2 x 2 channels per assembly on r = 4 (option
  `th_split` of the benchmark model), the values at 5 s are 1682.4 °C (9.4 K low) and 1572.2 °C
  (15.9 K low); every other TP3 quantity moves by less than 0.4 K or 0.01 % of rated power.

Read together: on r = 4 the hottest assembly's power is 0.9 to 1.3 % below its mesh limit, which
is 17 to 24 K of A2's shortfall of 26.6 K and 15 to 22 K of B2's 27.8 K. Which rod the reference reports, the assembly's or a quarter
assembly's, was not determined. At the mesh limit both readings fall inside the allowance (A2: 1 to 10 K low and 7
to 16 K high; B2: 5 to 12 K low, and between 1 K low and 7 K high); for A2 the published power
of the hottest cell lies at the upper end of the band of the assembly reading and 0.5 to 0.9 %
below the band of the quarter-assembly reading. The record
(`vv/verification/th-coupling/neacrp-coupled.md`, section 5) shows how each of these numbers was
computed.

One criterion is added to test this explanation with a run that can fail. It was written before
its run and after TP3-8's failure was known, and it does not replace TP3-8.

| Id | Statement | Allowed |
|---|---|---|
| TP3-8b | Case A2 on r = 8 (nz = 57, one channel per assembly, the same windows): highest fuel centre temperature at 5 s against 1691.8 °C. Expected from the steady state on r = 8 and the rise on r = 4: 1677.7 to 1678.5 °C | 25 K |

**Note of 2026-12-26 05:00, after the runs of TP3-8b and of cases C1 and C2.** TP3-8b is met:
1678.35 °C on r = 8, 13.4 K below the published 1691.8 °C, and inside the range written down
before the run. The steady state on r = 8 lies 12.51 K above the one on r = 4, and the rise
during the 5 s is 20.64 K against 20.02 K. The other quantities of A2 on r = 8: maximum power
108.03 % at 0.09 s, power at 5 s 103.61 %, Doppler temperature 553.63 °C, outlet 325.22 °C; all
inside their allowances, as on r = 4. TP3-8 stays recorded as failed for A2 and B2: it was
written for r = 4.

Case C2 meets all its criteria on r = 4, TP3-8 with 1713.3 °C (20.2 K low). That pass is no
evidence against the mesh error: C2 starts from A2's steady state, and its centre temperature
rises by 68.1 K during the 5 s, the ejected rod being off centre (record, section 5). Case C1
meets TP3-10 and TP3-11 (15.37 %, 317.6 °C); its maximum power is 474.6 % at 0.245 s with a rod
worth of 967 pcm (published 477.3 % at 0.27 s, 958 pcm).

With these runs every row of TP2 and TP3 has a result: 40 met, 3 not met (TP3-8 for A2 and B2,
TP2-3 for B2), and the 3 rows of TP3-12 reported without a criterion.

### TP4, NEACRP rod ejection on the mesh r = 8

**Written 2026-12-28, before the runs.** Cases B2, A1, B1 and C1 are run on r = 8 (nz = 57, one
channel per assembly, the same windows, internal thermal solver), as case A2 was for TP3-8b.
Case B2 tests the explanation of TP3-8's failure a second time. The zero-power cases test the
statement that their power pulse follows the margin between the worth of the ejected rod and the
delayed fraction (760 pcm). The criteria of TP3 keep their mesh, r = 4, and their results.

| Id | Statement | Allowed |
|---|---|---|
| TP4-1 | Case B2: maximum power, its time, power at 5 s, core-average Doppler temperature and core outlet temperature at 5 s, against the published reference | as TP3-4, TP3-5, TP3-6, TP3-7, TP3-9 |
| TP4-2 | Case B2: highest fuel centre temperature at 5 s against 1588.1 °C. Expected from the steady state on r = 8 (1559.72 °C) and the rise on r = 4 (12.11 K, or up to 3 % more, as in A2): 1571.8 to 1572.2 °C | 25 K |
| TP4-3 | Cases A1, B1, C1: power and core-average Doppler temperature at 5 s against the published reference | as TP3-10, TP3-11 |
| TP4-4 | Cases A1, B1, C1: the rod worth computed in the run against the uncoupled model on the same mesh (813.57, 829.27, 954.5 pcm; `vv/verification/th-coupling/neacrp-neutronics.md`, sections 3.2 and 3.4) | 1 pcm |
| TP4-5 | Cases A1, B1, C1: the maximum power moves from its value on r = 4 the way the margin moves: above 73.64 % for A1 (margin 36.5 pcm on r = 4, 53.6 pcm expected on r = 8), below 301.97 % for B1 (77.3, then 69.3 pcm), below 474.56 % for C1 (207.4, then 194.5 pcm) | the direction |
| TP4-6 | Cases A1, B1, C1: maximum power and its time, reported next to the reference and to the forecast below | no criterion |

Forecast for TP4-6, with its basis:

| Case | Margin (pcm): r = 4, r = 8 expected, reference | Maximum power: r = 4, forecast for r = 8, published | Its time: r = 4, forecast for r = 8, published |
|---|---|---|---|
| A1 | 36.5, 53.6, 62 | 73.6 %, 104 to 121 %, 117.9 % | 0.685 s, 0.50 to 0.59 s, 0.56 s |
| B1 | 77.3, 69.3, 71.0 | 302.0 %, 242 to 271 %, 244.1 % | 0.465 s, 0.51 to 0.54 s, 0.52 s |
| C1 | 207.4, 194.5, 198 | 474.6 %, 417 to 445 %, 477.3 % | 0.245 s, 0.255 to 0.28 s, 0.27 s |

The maximum is taken to grow with the margin to a power n: 0.9 to 1.3 for A1, 1 to 2 for B1 and
for C1. The square law of a fast excursion (n = 2) is the upper end. For A1 it does not hold:
the run on r = 4 gave 62 % of the published maximum with 59 % of the published margin, which is
n = 0.9, where the square law had given 35 %; the estimate made before any coupled run
(`neacrp-neutronics.md`, section 7: "on r = 8 some 25 % below") rested on that law. The time of
the maximum is taken between two readings: the time after the end of the ejection (0.1 s)
scaled with the inverse of the margin, and the straight line in the inverse margin through this
model's point on r = 4 and the reference's.

If the forecast for C1 holds, its agreement on r = 4 (474.6 against 477.3 %) was in part a
coincidence: a rod worth 9 pcm too high together with a pulse that is lower than the
reference's at equal margin.

Until the `report` command prints the rows of TP4, they are computed from the records by the
rules of the TP3 rows they name.

Note of 2026-12-28, later the same day and still before any of the four runs had ended: the
`report` command prints the rows of TP4 (`criteria_tp4` of `garnet/benchmarks/neacrp_coupled.py`).
It takes the reference values and the allowed values of TP4-1 to TP4-3 from the definitions of the
TP3 rows, reads a record as those rows do, and takes the numbers that TP4 introduces from the
table and the forecast above.

**Note of 2026-12-30, after the four runs.** Every row of TP4 with an allowed value is met. Of what
was written down before the runs, two things were missed: the range for B2's highest centre
temperature by 0.05 K, and the time of B1's maximum by 0.015 s. The forecast for C1 held (428.6 % at
0.255 s), so its agreement on r = 4 was in part a coincidence, as said above. Record:
`vv/verification/th-coupling/neacrp-fine-mesh.md`.

### TP5, time step of case C1

**Written 2026-12-30, before the runs.** The runs of TP3 and TP4 use KOMODO's windows: 5 ms in
the first second, one BDF2 step of the neutronics in a window, and a thermal step that receives
the power at the window's end (`power = "end"`). In case C1 the power grows by a factor of 1.5
in one such window. Two errors of the time scheme then act on the maximum power, with opposite
signs:

- **The neutronics step, second order.** For the exact growth rate w, BDF2 with the step h shows
  ln(1 / (2 − sqrt(1 + 2 w h))) / h. The stored run of C1 on r = 4 shows 90.08 per second between
  0.13 and 0.19 s, which belongs to an exact rate of 85.68: 5.1 % too fast (on r = 8: 4.6 %,
  `neacrp-fine-mesh.md`, section 5.3). Growing too fast raises the maximum.
- **The thermal step, first order.** With `power = "end"` the fuel receives in a window the
  window's width times the power at its end. While the power grows, this is more than the energy
  released, so the Doppler feedback comes early and the maximum is lower. The stored run shows
  the rule at work: from 0.18 to 0.21 s the rise of the core-average Doppler temperature in a
  window, divided by the power at the window's end, stays between 0.00538 and 0.00541 K per % of
  rated power, while divided by the mean of start and end it falls from 0.00660 to 0.00645.

Which of the two is larger was not known. The runs below halve the window, change the power
rule, and halve the neutronics step alone. All are case C1 on r = 4 (nz = 57, one channel per
assembly, internal thermal solver, implicit windows) from 0 to 0.5 s, from the sources of the
commit that adds this section, each on one thread of an Intel Core Ultra 7 265KF:

| Run | Window | Neutronics step | Power rule | Options of `neacrp_coupled.py transient C1` |
|---|---|---|---|---|
| T0 | 5 ms | 5 ms | end | `--window 0.005 --t-end 0.5` |
| T1 | 2.5 ms | 2.5 ms | end | `--window 0.0025 --t-end 0.5` |
| T2 | 1.25 ms | 1.25 ms | end | `--window 0.00125 --t-end 0.5` |
| T3 | 5 ms | 5 ms | mean | `--window 0.005 --t-end 0.5 --power-rule mean` |
| T4 | 2.5 ms | 2.5 ms | mean | `--window 0.0025 --t-end 0.5 --power-rule mean` |
| T5 | 5 ms | 2.5 ms | end | `--window 0.005 --step 0.0025 --t-end 0.5` |

**Note of 2026-12-31.** Since the commit of 2026-12-31 the default of `--power-rule` in
`neacrp_coupled` is `mean`. The options of T0, T1, T2 and T5 above relied on the old default;
add `--power-rule end` to repeat those runs. The same holds for the runs of TP3 and TP4. The
driver `coupled_transient` keeps its default `end`.

"The maximum" of a run is here the vertex of the parabola through the logarithm of the power at
the window end with the highest power and at its two neighbours, so that the place of the window
ends does not enter; the highest value at a window end is reported beside it. The growth rate is
the logarithm of the ratio of the powers at 0.19 and 0.13 s, divided by 0.06 s.

| Id | Statement | Allowed |
|---|---|---|
| TP5-1 | Run T0 against the stored run of TP3 (`tr_C1_r4_implicit_internal`: another processor, the sources of 26 December): total power at every window end up to 0.5 s | 1e-4 relative |
| TP5-2 | Runs T1 and T2: growth rate against what BDF2 shows for the exact rate 85.68 per second, which is 86.84 and 85.98 per second | 0.5 per second |
| TP5-3 | Runs T0, T1, T2: the maximum rises as the window shrinks, and the ratio (T1 − T0) / (T2 − T1) of the differences of the maxima is that of a first-order error | the direction; ratio between 1.6 and 2.4 |
| TP5-4 | The two power rules lead to the same maximum for a vanishing window: 2 T2 − T1 (first order, end) against (4 T4 − T3) / 3 (second order, mean) | 2 % of the first |
| TP5-5 | Run T5: with the neutronics step alone halved, the maximum lies below that of T0 | the direction |
| TP5-6 | Every window of the six runs converges | all windows converged |
| TP5-7 | Maximum, its time and the power at 0.5 s of every run, next to the forecast below | no criterion |

Forecast, with its basis. A point-kinetics model with the time scheme of the coupled run: BDF2
for the power and the six precursor groups of the benchmark, the rod worth of the stored run
(967.36 pcm) put in linearly over 0.1 s, a feedback proportional to the energy that the thermal
step has received by the power rule, and the window's fixed point solved as the implicit scheme
does. Three numbers are fitted to the stored run with 5 ms: the generation time (2.473e-5 s) to
its growth rate, the feedback coefficient to its maximum, and a factor on the initial power
(1.42) to the time of its maximum. The model then follows the stored run between 0.10 and 0.35 s
within 0.20 in the logarithm of the power (0.10 rms); at 0.30 s it has 63.8 % where the run has
77.8 %. The ranges are therefore a judgement, not a calculation.

| Run | Maximum: model, range | Its time (vertex) | Growth rate |
|---|---|---|---|
| T0 | 475.4 % (fitted; highest window end 474.56 %) | 0.246 s | 90.08 per second (stored run) |
| T1 | 514 %, 499 to 528 % | 0.251 s | 86.7 to 86.8 |
| T2 | 534 %, 513 to 551 % | 0.252 s | 85.9 to 86.0 |
| T3 | 540 %, 518 to 556 % | 0.246 s | as T0 |
| T4 | 550 %, 528 to 566 % | 0.251 s | as T1 |
| T5 | 453 %, 442 to 466 % | 0.251 s | as T1 |

In the model the limit of a vanishing window is 554 %, the ratio of TP5-3 is 1.94, and the two
limits of TP5-4 are 554.3 and 553.4 %. Run T5 falls because it removes only the error that
raises the maximum. The power at 0.5 s hardly moves in the model (27.1 to 26.3 %).

If the forecast holds, the maxima of the zero-power cases recorded under TP3 and TP4 lie below
the limit of a vanishing window, by about 14 % in C1 on r = 4, and the growth that is too fast
(`neacrp-fine-mesh.md`, section 5.3) is the smaller of the two errors. The criteria of TP3 and
TP4 keep their windows and their results.

**Note of 2026-12-31, after the six runs.** The six rows of TP5 with an allowed value are met, and
each of the five maxima with a forecast range lies inside it. The maxima are 475.38, 513.30 and
532.70 % (T0 to T2), 537.32 and 547.70 % (T3, T4) and 453.80 % (T5). The two limits of TP5-4 are
552.10 and 551.16 %. The maximum with KOMODO's windows and the end rule therefore lies 13.7 to
13.9 % below the limit of a vanishing window, and with the mean rule 2.5 to 2.7 %. The forecast
of the power at 0.5 s (27.1 to 26.3 %) was missed: it is 22.6 to 23.4 %. Record:
`vv/verification/th-coupling/neacrp-time-step.md`.

### TP6, the six cases with the mean power, internal and Rattle adapters

**Written 2026-12-31, before the runs** (and before the last four runs of TP5 had ended: their
maxima were known, their verdicts were not). TP5 shows that the power rule of TP3 and TP4
(`power = "end"`) lowers the maximum of case C1 on r = 4 by about 14 % at KOMODO's windows, and
that the mean of the powers at the start and the end of a window (`power = "mean"`) leaves
2.6 % at the same windows and the same cost. The six cases are therefore run again with the mean
power, each with the internal solver and with the Rattle adapter:

```bash
python -m garnet.benchmarks.neacrp_coupled transient CASE --adapter ADAPTER --refine 4 --nz 57 \
    --scheme implicit --power-rule mean --out ...
```

CASE is A1, A2, B1, B2, C1, C2 and ADAPTER is `internal` or `rattle`: twelve runs, 0 to 5 s,
KOMODO's windows (TP3), one channel per assembly, each on one thread of an Intel Core Ultra 7
265KF, from the sources of the commit that adds this section. The Rattle adapter uses one fixed
copy of its engine for all six runs; the commit of the engine and the SHA-256 of its executable
are recorded beside each result. Maximum, growth and definitions as in TP3 and TP5.

| Id | Statement | Allowed |
|---|---|---|
| TP6-1 | Each case, internal and Rattle adapters: total power at every window end | 1e-4 relative |
| TP6-2 | Each case, internal and Rattle adapters at 5 s: each TH field | 0.05 K, 0.05 kg/m³ |
| TP6-3 | Case C1, internal: total power at every window end up to 0.5 s against run T3 of TP5 (the same scheme, started with `--window 0.005 --t-end 0.5`) | 1e-4 relative |
| TP6-4 | Each internal run against the stored run of TP3 with the end power: critical boron of the steady state; rod worth computed in the run (zero-power cases) | 0.001 ppm; 0.01 pcm |
| TP6-5 | Zero-power cases: the maximum with the mean power lies above that of the stored run with the end power (73.64, 302.33, 475.38 % for A1, B1, C1) | the direction |
| TP6-6 | Full-power cases against the published reference: maximum power, its time, power at 5 s, core-average Doppler temperature, highest fuel centre temperature and core outlet temperature at 5 s | as TP3-4 to TP3-9 |
| TP6-7 | Zero-power cases against the published reference: power and core-average Doppler temperature at 5 s | as TP3-10, TP3-11 |
| TP6-8 | Every window of the twelve runs converges | all windows converged |
| TP6-9 | Zero-power cases: maximum and its time next to the forecast below and to the reference; every case: the cost of a run and of a thermal call with each adapter | no criterion |

Forecast, with its basis.

- **The two adapters (TP6-1, TP6-2).** The stored pair of case A2 with the end power agrees
  within 1.8e-7 in the power of every window and, at 5 s, within 8.4e-4 K (fuel), 5.3e-5 K
  (coolant) and 3.0e-4 kg/m³. A trial with the mean power (case A2, r = 2, 0.2 s, both adapters,
  2026-12-31) gives 1.5e-7. Expected: below 1e-5 in the full-power cases. The zero-power cases
  are the harder ones, since the pulse multiplies a difference in the feedback; expected below
  2e-5, not known.
- **C1 against T3 (TP6-3).** The same windows and the same rule up to 0.5 s: expected equal
  within 1e-9, as run T0 of TP5 repeated the stored run within 1.1e-11.
- **Maxima of the zero-power cases (TP6-5, TP6-9).** C1 is known from run T3. For A1 and B1 the
  point-kinetics model of TP5 was fitted to the stored runs on r = 4 (generation time 2.606e-5
  and 2.472e-5 s; it follows the stored pulse within 0.12 and 0.03 in the logarithm of the
  power). For C1 the same model had forecast the change from the end power to the mean power as
  +13.5 % where +13.0 % was measured; the central values below are lowered by that proportion,
  and the ranges are a judgement.

  | Case | Stored, end power (vertex) | Mean power: forecast, range | Its time |
  |---|---|---|---|
  | A1 | 73.64 % at 0.6845 s | 75.8 %, 75.4 to 76.2 % (+2.9 %) | 0.684 s, 0.681 to 0.687 s |
  | B1 | 302.33 % at 0.4628 s | 318.7 %, 317.0 to 320.8 % (+5.4 %) | 0.463 s, 0.461 to 0.464 s |
  | C1 | 475.38 % at 0.2462 s | 537.32 % (run T3) | 0.2462 s (run T3) |

  In the model the limit of a vanishing window is 75.9 % for A1 and 320.5 % for B1, so that the
  mean power at 5 ms leaves 0.1 % and 0.4 % (C1: 2.6 %, measured).
- **Zero-power cases at 5 s (TP6-7).** Not from the model, which has no heat leaving the fuel
  and is poor after the pulse. From runs T0 and T3 at 0.5 s: with the mean power C1 has 0.36 %
  of rated power less and a Doppler temperature 1.10 K higher. Expected at 5 s, against the
  stored 19.75, 33.68 and 15.37 % and 324.01, 354.16 and 317.65 °C: the power lower by 0 to
  0.15, 0 to 0.4 and 0 to 0.4 % of rated power, the Doppler temperature higher by 0 to 0.4, 0 to
  1.3 and 0 to 1.1 K (A1, B1, C1). A rough estimate; the verdicts of TP3-10 and TP3-11 should
  not change.
- **Full-power cases (TP6-6).** The power rule hardly acts: the power rises by 8 % in ten
  windows. The trial on r = 2 has a maximum 0.022 % of rated power higher with the mean power
  (107.353 against 107.331 %), and at 0.2 s the power 0.024 % higher and the Doppler temperature
  0.022 K lower. Expected on r = 4, against the stored runs (maxima 107.800, 106.586, 107.619 %
  at 0.09, 0.10, 0.10 s): maxima higher by 0 to 0.05 % of rated power at the same window ends;
  at 5 s the power within 0.03 % of rated power and the temperatures within 0.05 K of the stored
  values. The verdicts of TP3-4 to TP3-9 should not change; TP3-8 stays failed as recorded.
- **Cost.** A pass of the neutronics costs about 1.5 times that of the stored runs when eight
  runs share the processor's eight fast cores (TP5: 130 s against 84 s in the first 0.5 s of
  C1). Expected: 13 h for C1, 11 h for C2, 5 to 6 h for A1 and B1, 2 to 2.5 h for A2 and B2; the
  mean power needs fewer passes than the end power (198 against 215 in TP5). A thermal call of
  the Rattle adapter costs several times that of the internal solver (it starts its executable
  at every call) and stays far below a pass of the neutronics.

If the forecast holds, the maxima of A1, B1 and C1 on r = 4 with the mean power are the ones to
set beside the published values, with the rod worth of the mesh; the results of TP3 and TP4
keep their place as the record of the end power.

**Note of 2026-12-31, after the twelve runs.** Seven of the eight rows of TP6 with an allowed
value are met. TP6-6 is not met through the centre temperature of A2 and B2, which lies 26.55 and
27.81 K below the published value with both adapters, as TP3-8 had recorded. The two adapters
agree in the power at every window end within 4.2e-5 (C1), 2.6e-5 (A1), 1.4e-5 (B1) and 2e-7
(the full-power cases). The maxima are 75.95 % at 0.684 s (A1), 319.23 % at 0.463 s (B1) and
537.32 % at 0.246 s (C1), each inside its forecast. Four items of the forecast were missed: the
difference of the adapters in A1 and C1 (below 2e-5 was expected), the Doppler temperature of A1
at 5 s (0.006 K lower than in the stored run, not higher), the centre temperature of C2 at 5 s
(0.12 K higher than in the stored run, where 0.05 K was expected) and the cost (a pass of the
neutronics cost 1.8 to 2.2 times that of the stored runs in eleven of the twelve runs; C1 took
15.6 h). Record:
`vv/verification/th-coupling/neacrp-mean-power.md`.

Results are recorded in `vv/verification/th-coupling/`.

### TP7, fuel density of case B1

**Written 2026-12-31, before the run on r = 4.** The specification gives the UO2 density without
dishing, 10412 kg/m³, and a pellet dishing of 1.248 %. The data file has 10412 kg/m³, as KOMODO
has; with the dishing taken off the density is 10282 kg/m³
(`vv/verification/th-coupling/neacrp-neutronics.md`, section 1.5). The density enters the model
only through the heat capacity of the fuel per volume. Which value the reference solution used
is not known. This test measures what the choice changes. It does not decide the choice, and
the data file stays as it is.

One run, case B1 as in TP6 with the internal solver:

```bash
python -m garnet.benchmarks.neacrp_coupled transient B1 --adapter internal --refine 4 --nz 57 \
    --scheme implicit --power-rule mean --out ...
```

It is made from the sources of the TP6 runs with one number changed:
`thermal.komodo_source.constants.fuel_density.value` of
`garnet/benchmarks/data/neacrp_pwr.json` is 10282.0 instead of 10412.0. It is compared with the
TP6 run of B1 with the internal solver (the same commit, the same options, 10412 kg/m³). A
record lists a digest of each source file, the data file among them, so the two records show
the one file that differs.

| Id | Statement | Allowed |
|---|---|---|
| TP7-1 | Steady state against the TP6 run: critical boron; static rod worth computed in the run. A heat capacity does not enter a steady state | 0.001 ppm; 0.01 pcm |
| TP7-2 | Every window converges | all windows converged |
| TP7-3 | The maximum power lies below that of the TP6 run (319.23 %) | the direction |
| TP7-4 | Maximum and its time, energy released by 5 s, power and temperatures at 5 s: the changes next to the forecast below | no criterion |

Forecast, with its basis.

- **Theory, written down before any run.** For a prompt excursion the maximum is proportional to
  the heat capacity of the fuel (Nordheim-Fuchs), so a density 1.25 % lower gives a maximum
  1.25 % lower. B1 has 1.10 $ and its rod leaves in 0.1 s, so the range was set at 0.9 to
  1.5 %; the time of the maximum earlier by 0 to 2 ms; the power at 5 s lower by 0 to 1.25 % of
  its value; the Doppler temperature at 5 s within 0.3 K.
- **A pair on r = 2** (B1, nz = 57, the same options, once with each density, 2026-12-31). The
  critical boron, the multiplication factors and the rod worth are equal in every digit
  (1285.491431 ppm, 846.995873 pcm). Both runs have 280 windows and 543 passes, all converged.
  With 10282 kg/m³ the maximum is 376.44 % against 380.25 % (-1.00 %) and comes 0.24 ms
  earlier. The power is lower by more than 1e-4 of its value from 0.295 s on, most at 0.475 s
  (-1.40 %), and at 5 s by 0.25 % of its value (33.814 against 33.897 %). The energy released
  by 5 s is 0.65 % less. At 5 s the Doppler temperature is 0.14 K lower, the highest centre
  temperature 0.52 K lower and the outlet temperature 0.03 K lower. All of this lies inside the
  ranges from theory.
- **Expected on r = 4**, against the TP6 run (319.23 % at 0.4629 s; at 5 s 33.660 %, 354.23,
  575.44 and 298.50 °C; rod worth 837.33 pcm, 9.7 pcm less than on r = 2): the maximum lower by
  1.0 % of its value, range 0.85 to 1.10 % (316.0 %, 315.7 to 316.5 %); its time earlier by 0.1
  to 0.5 ms; the energy released by 5 s lower by 0.5 to 0.8 %; at 5 s the power lower by 0.15
  to 0.35 % of its value (0.05 to 0.12 % of rated power), the Doppler temperature lower by 0.08
  to 0.20 K, the centre temperature lower by 0.3 to 0.7 K and the outlet temperature lower by
  0.015 to 0.04 K. Critical boron and rod worth: no difference, as on r = 2.
- **Cost.** The run starts when the last runs of TP6 have ended and has the processor to itself:
  expected 15 to 20 s per pass of the neutronics, 2.4 to 3.2 h in all.

If the forecast holds, the choice of the density moves the maximum of B1 by 1 % and its state
at 5 s by 0.25 % of the power and 0.14 K of the Doppler temperature.

**Note of 2027-01-01, after the run.** TP7-1, TP7-2 and TP7-3 are met, and every size of TP7-4
lies inside its forecast range. With 10282 kg/m³ the maximum is 316.04 % against 319.23 %
(1.00 % of its value lower) and comes 0.28 ms earlier. At 5 s the power is 0.26 % of its value
lower, the Doppler temperature 0.13 K, the centre temperature 0.51 K and the outlet temperature
0.03 K lower. Critical boron and rod worth agree in every digit. The forecast of the cost was
missed: a pass of the neutronics cost 10.2 s and the run took 1.58 h. Record:
`vv/verification/th-coupling/neacrp-fuel-density.md`.

Results are recorded in `vv/verification/th-coupling/`.
