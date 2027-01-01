# Thermal-hydraulic coupling (experimental)

`garnet.th` couples GARNET's neutronics with a thermal-hydraulic (TH) solver of a
water-cooled core through one interface. Four solvers sit behind it as adapters:
`internal` (GARNET's own rod-and-channel solver), `rattle` (an external engine
written in the language Rattle), `moose_thm` (MOOSE's thermal-hydraulics module)
and `genfoam` (GeN-Foam). The [specification](../th_coupling.md) fixes the
contract, the units and the test problems; the
[methodology chapter](../methodology/th-coupling.md) explains the iterations and
the internal solver's equations; the
[testing chapter](../testing/th-coupling.md) lists the checks.

The interface is experimental. In this revision that means:

- No existing GARNET module calls it, and it changes none of them. The
  methodology manual's capability table lists it as experimental.
- It has run on the CPU with NumPy only. The array module `xp` of the internal
  solver has not been run with CuPy, and the participants have not been run
  behind `PreciceAdapter` or `MooseExternalApp`, although they are `Steppable`.
- Its evidence is the set of records in `vv/verification/th-coupling/`. On the
  NEACRP benchmark three criteria failed and stay recorded as failed (see
  [Limits](#limits)). Agreement with a benchmark is verification of the coupled
  model, not validation of a reactor.

## Units, meshes and array orientation

The thermal side is described by a `ThermalProblem` in SI units: lengths in m,
mass flow in kg/s, temperatures in K, pressure in Pa. Closed parallel channels
carry single-phase water upward, one representative rod for each channel.
Arrays over the TH mesh have shape `(n_channels, n_cells)`; arrays over channels
have length `n_channels`; `z_faces` has `n_cells + 1` ascending entries with the
inlet at `z_faces[0]`.

The neutronics side keeps GARNET's units: lengths in cm and power density in
W/cm³ on the grid's cells. A `ChannelMap` relates the two meshes by overlap
volumes. `ChannelMap.from_grid(grid, channel, z_faces, z_offset=...)` takes a
channel number for each radial cell (shape `(nx, ny)`, -1 for no channel), the
thermal faces in m and the height in cm at which the thermal mesh starts. The
axial meshes need not match. The host hands the participant the power of each
TH cell in W and hands the neutronics three fields on its cells:
`fuel_temperature` (K, the Doppler temperature
$T_{\rm doppler}=(1-a)T_{\rm centre}+aT_{\rm surface}$), `coolant_temperature`
(K, at the cell's mean enthalpy) and `coolant_density` (kg/m³). Cells without a
channel receive the caller's `fill` value; the NEACRP model accepts `nan` there
and uses the nearest cell of the column that has a value. How cross sections
depend on the three fields belongs to the neutronics problem, not to the
coupling.

The full list of inputs and outputs, with shapes and units, is in sections 2 and
3 of the [specification](../th_coupling.md).

## Run a coupled steady state

The example below is the one-assembly problem TP1 of the specification: one
unrodded assembly of the NEACRP benchmark (case A2) with its axial reflectors,
reflective on its four sides, at the rated power of one assembly, coupled with
the `internal` adapter and with the boron adjusted to criticality in every
iteration. The data are the public benchmark data shipped with the package.

```python
import numpy as np
from garnet.benchmarks.neacrp import build_neacrp_assembly
from garnet.benchmarks.th_four_solvers import transient_stepper
from garnet.th import ChannelMap, apply_feedback, coupled_steady, coupled_transient
from garnet.th.adapters import make

model = build_neacrp_assembly("A2", position=(0, 1), refine=1, nz=57)
problem = model.thermal_problem()          # SI units: m, kg/s, K, Pa
thermal = make("internal", problem)
cmap = ChannelMap.from_grid(model.grid, model.channel, problem.z_faces,
                            z_offset=model.heated_bottom)   # cm on the neutronics side
fill = {name: np.nan for name in ("fuel_temperature", "coolant_temperature",
                                  "coolant_density")}
boron = model.critical_boron_stepper()
steady = coupled_steady(boron, thermal, cmap, fill=fill, max_iterations=50,
                        monitor=lambda n, t: {"boron": n.boron})
print(steady)
print(steady.history[-1].monitor["boron"], thermal.balance())
```

It prints

```text
CoupledSteadyResult(k_eff = 1.000000, fuel up to 945.2 K, converged in 15 coupling iterations, 0.74 s)
446.3638109570534 0.0
```

The critical boron, 446.3638 ppm after 15 iterations, is the value recorded for
the run `internal` in `vv/verification/th-coupling/four-solvers.md`. The result
is one evaluated state: `steady.fields` are the TH fields the neutronics was
solved with, and `k_eff`, `flux`, `power_density` and `power` belong to exactly
those fields; `steady.response` is the thermal solver's answer to that power,
within the tolerances of `steady.fields` when `steady.converged` is true. A run
that does not converge in `max_iterations` is returned with
`converged = False`; nothing is raised. A failed thermal solve raises
`ThermalSolveError` and is not caught.

The `monitor(neutronics, thermal)` function returns scalars that are stored in
the history of every iteration. Under a boron search `k` is 1 by construction;
the boron is the result, and only the monitor carries it.

## Run a coupled transient

A transient starts from the steady state in three steps, in this order: hand the
steady TH fields to the transient neutronics stepper (`apply_feedback`),
initialise that stepper, and switch the participant to transient mode with the
neutronics start time. Continuing the example, with the boron changed by
-22.81 ppm at t = 0 (about +0.25 dollar with the thermal fields frozen, as sized
for TP1):

```python
stepper = transient_stepper(model, boron_step=-22.81)
apply_feedback(stepper, steady.response, cmap, fill)
stepper.initialize(0.05)
p0 = cmap.mapped_power(stepper.power_density())       # W at t = 0
thermal.start_transient(time=0.0)
run = coupled_transient(stepper, thermal, cmap, fill=fill, window=0.05, t_end=0.5,
                        scheme="implicit")
print(run)
print(run.times, run.total_power / p0, run.iterations)
```

It prints

```text
CoupledTransientResult(implicit, 10 windows to t = 0.5 s, power 2.206e+07 .. 2.352e+07 W, fuel up to 960.2 K, 0.73 s)
[0.05 0.1  0.15 0.2  0.25 0.3  0.35 0.4  0.45 0.5 ] [1.30353525 1.33082856 1.31689492 1.30610677 1.29659448 1.28681275
 1.27687328 1.26704277 1.2574937  1.24833355] [3 3 3 3 3 3 3 3 3 3]
```

Each implicit window took 3 passes. Times in the result are on the neutronics
clock. `run.windows` holds one `CoupledWindow` for each window, with its passes,
its convergence flag, the power at its end, the power the thermal step received,
the peak fuel temperature, the residual and the participant's energy balance.
If a solver raises inside a window, both solvers are put back to the start of
that window and the exception is raised again.

`transient_stepper` comes from `garnet.benchmarks.th_four_solvers`: it is the
NEACRP transient stepper with the boron changed at t = 0. For the rod ejection
use `model.transient_stepper()` of the core model, as
`garnet.benchmarks.neacrp_coupled.rod_ejection` does.

The script `examples/th_coupled_assembly.py` runs both steps and prints the
recorded values beside its own (`python examples/th_coupled_assembly.py
[t_end_in_s]`). On one thread it printed a wall time of 1.5 s for the default
0.5 s of transient (2.6 s for the whole process) and 3.7 s for 2 s, and
reproduced the critical boron, the iteration count, the Doppler and outlet
temperatures and the four recorded powers of the run `internal` to the digits
recorded.

## Choose an adapter

`garnet.th.adapters.make(name, problem, **options)` builds a participant;
`NAMES` is `("internal", "rattle", "moose_thm", "genfoam")`. An adapter's module
is imported only when it is asked for, and an adapter looks for its solver when
a participant is built. The call is the same for every adapter except that the
two file-based ones need `runner` and `work_dir`.

- `internal` runs in process with NumPy and needs nothing else. Options:
  `omega` (0.5), `omega_t` (1.0), `block_cells` (32768).
- `rattle` runs in process through the engine's own Python layer. It needs the
  engine's `kernel` folder, given as `kernel=` or in the environment variable
  `RATTLE_TH_KERNEL`, and the `iapws` package for the engine's water tables.
  Options: `engine` (`"app"`, the compiled executable, the default; `"python"`,
  the reference), `max_step` (None), and the table sizes `water_points` (1025),
  `reynolds_points` (4096) and `solid_points` (1025), each 2 to 4096.
- `moose_thm` writes input files and starts one MOOSE process per channel and
  call through a runner. It needs `runner` and `work_dir`, and a worker where
  `moose-opt` is installed. Options: `axial_refinement` (4), `max_time_step`
  (None), `channels_per_run` (1), `parallel` (8), `timeout` (900 s).
- `genfoam` writes input files and starts one GeN-Foam process per call through
  a runner. It needs `runner`, `work_dir`, and `solid_reference_temperature`
  when the problem's solid laws depend on temperature. Options: `coolant`
  (`"mean"` or `"cell"`), `max_time_step` (0.01 s), `axial_refinement` (1),
  `timeout` (600 s).

Every participant states its departures from the thermal problem in
`limitations`, the relative steady energy balance it guarantees in
`balance_tolerance`, and the values the conformance tests may ask of it in
`conformance`. Read them before comparing adapters:

```python
from garnet.benchmarks.neacrp import build_neacrp_assembly
from garnet.th.adapters import NAMES, make

problem = build_neacrp_assembly("A2", position=(0, 1), refine=1).thermal_problem()
print(NAMES)
participant = make("internal", problem)
print(participant.balance_tolerance, participant.deterministic)
for line in participant.limitations:
    print("-", line)
```

```text
('internal', 'rattle', 'moose_thm', 'genfoam')
1e-12 True
- single-phase liquid only: a coolant enthalpy that reaches saturation (617.94 K) at a cell face stops the solve with ThermalSolveError
- a cladding surface above the saturation temperature keeps the single-phase Dittus-Boelter film (no subcooled boiling); such cells are counted in diagnostics
- transients: implicit Euler with the coefficients of the old state, first order in the time step, and with the coolant's storage upwind, first order in the cell height
- the mass flow of a channel is the same at every height also during a transient (the coolant's expansion is not followed), as the thermal problem states it
- fuel_temperature_average is a trapezoidal rule in r^2 over the 11 radial nodes: exact for a parabolic profile, second order otherwise
```

The declared limits that matter most when results are compared:

- `internal`: the `water` conformance rows are stated only for the default
  `omega = 0.5`; with another weight the coolant outputs are taken at that
  fraction of the cell's enthalpy rise and the adapter says so.
- `rattle`: water, Reynolds factor and solid laws are piecewise-linear tables;
  `fuel_temperature_average` is the engine's nodal sum, below the true average by
  `1 / (2 n^2)` of (average - surface) for `n` fuel rings. Without the engine
  folder `make("rattle", ...)` raises `RattleUnavailable`.
- `moose_thm`: compressible one-dimensional flow, so the mass flow varies along a
  channel during a transient; the coolant is computed on 4 elements a cell and
  power added in a cell changes the coolant below it by 1.5e-5 K on the reference
  problem (`vv/verification/th-coupling/moose-thm.md`, section 2).
- `genfoam`: constant solid properties only, each law replaced by its value at
  `solid_reference_temperature`; the rod exchanges heat with the water leaving
  its cell. The default `coolant="mean"` rebuilds the coolant output to the
  contract's definition (temperature at the cell's mean enthalpy);
  `coolant="cell"` reports GeN-Foam's own cell values. The two are different
  quantities: 10.3 ppm in the critical boron of one assembly on the
  benchmark's thermal mesh (specification, section 1;
  `vv/verification/th-coupling/four-solvers.md`).
  The option `effective_cladding` (on by default) compensates wrong cladding
  node areas in `nuclearFuelPin` of the version the adapter was tested with (tag
  `GeN-Foam-final`, commit 652b3da), so the adapter is for that version or one
  with the same lines of `nuclearFuelPin`. Do not use it with a version that has
  the corrected cladding areas (foamForNuclear, branch `develop`) until it has
  an option for one: there the compensation would raise the cladding's heat
  capacity by the ratio of the two area sums
  (`vv/verification/th-coupling/genfoam.md`, note of 2026-12-28 at the end of
  section 2).

The specification's section 1 compares the four adapters side by side: their
models, stated tolerances, the cost of one call and their differences from the
internal solver on TP1 and on NEACRP case A2. On case A2 GeN-Foam with constant
solid properties stays 5 ppm and 8 K (Doppler temperature) from the others and
gives a highest fuel centre temperature 226 K lower. The record attributes this
to the constant solid properties, a limit the adapter declares; that is a
reading of the cause, and the share of each effect was not measured
(`vv/verification/th-coupling/neacrp-coupled.md`, section 7).

### External solvers, runners and containers

An adapter of an external solver writes input files into a case folder, asks a
runner to run a command there and reads the result files. `LocalRunner` starts
the command as a subprocess, optionally behind a prefix (for example an MPI
launcher or a container's exec command). `SpoolRunner` writes a job file into a
spool folder and waits for a worker loop, `tools/th_spool_worker.sh`, that runs
where the solver is installed, typically inside the solver's container:

```sh
tools/th_spool_worker.sh <spool-folder> [<file to source first>]
```

The case folder must be visible under the same path to GARNET and to the worker.
One worker serves one spool folder and runs one job at a time, oldest first; it
renews `worker.alive` every 2 s and stops when a file named `stop` appears. A
queued job waits while the worker is alive or busy; `run()` raises `RunnerError`
if no worker was alive for `start_timeout` (60 s) in a row or the job was
queued longer than `queue_timeout` (3600 s), and the adapter turns that into
`ThermalSolveError`, which changes nothing. Each call of a file-based adapter
starts the solver anew, which dominates its cost (for MOOSE 1.3 s of a 1.6 s
one-channel time step is the start of the process; specification, section 6).

The state of a file-based participant is a folder of restart files that is never
changed once written; `save_state`, `restore_state` and the byte round trip work
as for the in-process adapters.

The MOOSE and GeN-Foam commands in this chapter were not run for this manual;
those solvers were not available when it was written. The commands used for the
records are in `vv/verification/th-coupling/moose-thm.md`, `genfoam.md` and
`neacrp-coupled.md`, section 1.

## Options that matter

- `tolerances` (both hosts; default 0.01 K for the fuel temperature, 0.001 K
  for the coolant temperature, 0.01 kg/m³ for the density): the absolute limit
  of `max abs(G(x) - x)` for each field. Keep them above what the two solvers
  resolve with their own stopping tests.
- `relaxation` (both hosts; 1.0): `omega` of the constant relaxation
  `omega G(x) + (1 - omega) x`, or the mixing factor of the Anderson step.
- `anderson_depth` (both hosts; 0): a value above 1 switches to Anderson
  acceleration over that many iterates.
- `max_iterations` (`coupled_steady` 50, `coupled_transient` 30): iterations of
  the steady state; passes over an implicit window. A window that does not
  converge is accepted and recorded with `converged = False`.
- `scheme` (`coupled_transient`; `"implicit"`): `"explicit"` makes one pass, and
  the feedback lags by one window (first order in the window width);
  `"implicit"` repeats the window with both solvers rolled back until the TH
  fields at its end stop changing.
- `power` (`coupled_transient`; `"end"`): the power the thermal step receives,
  the mapped power at the window end, or with `"mean"` the mean of start and
  end.
- `window` with `n_windows` or `t_end` (`coupled_transient`): the window width
  in s and either the number of windows or the end time, a whole number of
  windows from the present time.
- `neutronics_max_step`, `thermal_max_step` (`coupled_transient`; None): equal
  sub-steps of each solver inside a window, inputs held.
- `monitor`, `on_window` (hosts; None): scalars stored with each iteration or
  window, and a call for progress lines. Neither changes a result.
- `th_split` (`build_neacrp(..., th_split=s)`, `--th-split`; 1): s x s thermal
  channels per assembly; the cross sections stay one per (assembly, axial
  cell), from the fields averaged over the assembly.

`th_split` is an option of the NEACRP model only and is off by default. With
2 x 2 channels per assembly on r = 4 the highest fuel centre temperature at 5 s
was 1682.4 °C for A2 and 1572.2 °C for B2, against 1665.2 °C and 1560.3 °C with
one channel per assembly; every other TP3 quantity moved by less than 0.4 K or
0.01 % of rated power (specification, section 8, note of 2026-12-25 18:52).

## The NEACRP benchmark command line

`python -m garnet.benchmarks.neacrp_coupled` runs the six NEACRP cases (A1, A2,
B1, B2, C1, C2) with any adapter and evaluates the criteria TP2 and TP3 of the
specification from the JSON records it writes. A coarse mesh runs in seconds:

```sh
python -m garnet.benchmarks.neacrp_coupled steady A2 --adapter internal \
    --refine 1 --nz 14 --quiet --out results/steady_A2_r1_internal.json
```

```text
steady: boron 1230.4321 ppm, converged True, 15 iterations, 40 eigen solves, 0.11 s per solve, TH 1.74 ms
written results/steady_A2_r1_internal.json
```

```sh
python -m garnet.benchmarks.neacrp_coupled transient A2 --refine 1 --nz 14 \
    --t-end 0.2 --quiet --out results/tr_A2_r1_implicit_internal.json
python -m garnet.benchmarks.neacrp_coupled report results
```

The times in these lines depend on the load of the machine. The transient
command repeats the steady state and then ejects the rod; with
`--quiet` it prints one summary line (maximum power and its time; power, Doppler,
centre and outlet temperatures at the end; windows and passes). `report FOLDER`
prints the criteria table, the comparison of other adapters with the internal
one, and the mesh dependence of the steady state; `--costs` adds the costs. The
table of the criteria TP4 (the runs on r = 8) comes last.
Criteria without their runs say `not run`. The criteria are written for the
benchmark meshes: on `--refine 1 --nz 14` the report marks TP2-5 failed because
3.69e-4 of the power falls outside the thermal mesh, where 1e-4 is allowed.

Options of `steady` and `transient`, with their defaults:

- `case`: `A1`, `A2`, `B1`, `B2` (quarter core), `C1`, `C2` (half core).
- `--adapter` (`internal`): an adapter name.
- `--adapter-option KEY=VALUE`: repeatable; the value is read as JSON if it
  parses, or the item is a JSON object. `runner=spool:FOLDER` and
  `runner=local:COMMAND` make a runner; a spool whose heartbeat is missing or
  older than 10 s is refused at once.
- `--refine` (4), `--nz` (57): radial cells per 10.803 cm and axial cells over
  427.3 cm.
- `--relaxation` (1.0), `--anderson` (0), `--max-iterations` (40): host options
  of the steady state.
- `--th-split` (1): thermal channels per assembly side.
- `--out` (required): the JSON record. `--quiet`: only the summary lines.

`transient` adds `--scheme` (`implicit`), `--window` (KOMODO's widths: full power
10 ms to 1 s, then 100 ms; zero power 5 ms to 1 s, then 50 ms), `--t-end` (5 s),
`--power-rule` (`mean`; see below), `--time-scheme` (`bdf2`), `--step` (largest
neutronics step inside a window; default the window), `--window-iterations` (30),
`--null` (hold the rod) and `--no-rod-worth`.

`--power-rule` sets the power that the thermal step of a window receives: `mean`,
the mean of the powers at the window's start and end, or `end`, the power at its
end. The default of this command and of `rod_ejection` is `mean`. The general
driver `coupled_transient` keeps its own default, `end`. Note of 2026-12-31:
`end` was the default here until this date. The recorded runs of TP3 and TP4 were
made with `end`; add `--power-rule end` to repeat them. `report` takes the
transients of the TP3 and TP4 rows only from records made with `end`, so a
transient made with the default shows there as `not run`. Its comparison of
other adapters pairs records of the same power rule.

Use nz = 57: the planes at 30 and 397.3 cm then lie 0.014 cm from a cell face.
`--refine 4` is the affordable mesh and `--refine 8` the one for results that
depend on the margin to prompt criticality (module docstring of
`garnet/benchmarks/neacrp.py`). The commands of the recorded runs on r = 2, 4
and 8, including the options of the MOOSE and GeN-Foam jobs, are in section 1 of
`vv/verification/th-coupling/neacrp-coupled.md`; they were not rerun for this
manual. The steady state on r = 1 above took 4 s on one thread; the recorded
rod ejection of case A2 with the internal adapter took 5407 s of wall time on
r = 4 and 34378 s on r = 8 (`neacrp-coupled.md`, sections 7 and 5).

Benchmark edits: power is the fission power over the model's share of the rated
2775 MW; the Doppler temperature of a cell is `0.3 T_centre + 0.7 T_surface` and
its core average is weighted with the fuel volume; the outlet temperature is that
of the mixed outlet flow; the centre temperature is that of the average rod of
an assembly layer. The benchmark report itself was not at hand, so these
definitions are the specification's own choices (section 8).

## Limits

- Single-phase liquid water in closed channels: no boiling, no mixing between
  channels, axial conduction neglected. A state outside a solver's model is a
  `ThermalSolveError`, not a clamped result.
- One representative rod for each channel. On the NEACRP core a channel is one
  assembly by default, so the highest centre temperature is that of the average
  rod of an assembly layer.
- The NEACRP benchmark (`vv/verification/th-coupling/neacrp-coupled.md`): of the
  rows of TP2 and TP3, 40 are met, 3 are not met and 3 are reported without a
  criterion. Not met: TP3-8 (highest fuel centre temperature at 5 s) for A2
  (26.6 K low) and for B2 (27.8 K low) on r = 4, with 25 K allowed, and TP2-3 for
  B2 (mesh ratio 1.9998 where 2 was required). The criterion TP3-8b, added after
  TP3-8 failed, is met on r = 8; it does not replace TP3-8. Which rod the
  reference reports was not determined.
- The rod worth of the zero-power cases on GARNET's uniform finite-volume mesh is
  off by -3.1 %, +0.8 % and +1.0 % (A1, B1, C1) at r = 4, nz = 57
  (`vv/verification/th-coupling/neacrp-neutronics.md`); their power peaks test
  the neutronics mesh more than the coupling and carry no criterion.
- The published reference values were taken second-hand: the benchmark's
  documents were not opened (`neacrp-coupled.md`, section 10).
- The criteria TP4 (cases B2, A1, B1, C1 on r = 8) were written on 2026-12-28
  before their runs. The `report` command prints their rows in a table of their
  own, "not run" until the records of those runs are in the folder. Case B2 has
  run and meets its six rows, and cases A1, B1 and C1 their four rows with an
  allowed value each. The power peaks carry no criterion; on r = 8 they are
  9.4 % below (A1), 6.3 % above (B1) and 10.2 % below (C1) the published ones
  (`vv/verification/th-coupling/neacrp-fine-mesh.md`).
- The time step acts on the power peak of a zero-power case. In case C1 on
  r = 4 the default windows with `--power-rule end` give a maximum about 14 %
  below the limit of a vanishing window, and `--power-rule mean` one 2.5 to
  2.7 % below it, in no more passes (criteria TP5, six runs that ended on
  2026-12-31; `vv/verification/th-coupling/neacrp-time-step.md`). The other
  cases and the mesh r = 8 were not run with smaller windows. Note of
  2026-12-31: the default is now `mean`. It was `end` until this date, and the
  recorded runs of TP3 and TP4 were made with `end`.
- With `mean` the six cases were run on r = 4 with the internal solver and
  with the Rattle adapter (criteria TP6, twelve runs that ended on
  2026-12-31). The two adapters agree in the power at every window end within
  4.2e-5. The power peaks are 75.95, 319.23 and 537.32 % (A1, B1, C1): 35.6 %
  below, 30.8 % above and 12.6 % above the published ones, where the static
  rod worth of the mesh is 3.1 % below, 0.8 % above and 1.0 % above
  (`vv/verification/th-coupling/neacrp-mean-power.md`).
- The fuel density of the data file is the specification's value without the
  pellet dishing, 10412 kg/m³. With the dishing of 1.248 % taken off
  (10282 kg/m³) the power peak of B1 on r = 4 is 1.00 % of its value lower
  and the power at 5 s 0.26 % of its value lower (criteria TP7, one run that
  ended on 2027-01-01; `vv/verification/th-coupling/neacrp-fuel-density.md`).
  Which value the published solution used is not known; the data file is
  unchanged.
