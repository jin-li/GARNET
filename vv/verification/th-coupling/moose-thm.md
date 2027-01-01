# TH coupling: MOOSE's thermal-hydraulics module (adapter `moose_thm`)

Record of what was run on 2026-12-25 for `garnet/th/adapters/moose_thm.py` (design:
`docs/th_coupling.md`, sections 2, 3, 6 and 7). Experimental feature. MOOSE snapshot
`167ee97da2` (`moose-opt`, combined modules, Open MPI 5.0.10) in the MOOSE container
(8 cores), driven through `garnet.th.runner.SpoolRunner` and `tools/th_spool_worker.sh`;
Python 3.12 in the Python container. CPU only, one thread a process. In the commands,
`<workspace>` is the workspace folder as the Python container sees it and `<spool>` the folder
of the solver workers' spool queues in it.

```bash
# in the Python container, workspace at <workspace>, the MOOSE worker alive on <spool>/moose
python -m pytest -q -rP tests/benchmarks/test_th_moose_thm.py
# without a solver (the solver tests are skipped with their reason)
GARNET_THM_SPOOL=/nonexistent python -m pytest -q tests/benchmarks/test_th_moose_thm.py
```

| Run | Result |
|---|---|
| the file, worker alive | 31 passed in 461 s (machine shared, load average about 15) |
| the file, no worker | 16 passed, 15 skipped in 5 s |

Numbers marked (script) were measured with scripts of the scratch folder
`work/moose/w/` of the workspace (not tracked): `conf.py` (the suite), `c2c.py`
(code to code), `cost.py` (costs), `film.py`, `cool.py`, `zp.py` (causes). All others are
printed or asserted by the tests.

## 1. What the adapter does

The thermal problem becomes THM input files (decks), one for each channel by default
(`channels_per_run=1`). One rod stands for the channel (flow area, mass flow and power
divided by `n_rods`). Coolant: `FlowChannel1Phase` behind a one-element unheated inlet
channel and a junction; inlet `InletMassFlowRateTemperature1Phase`, outlet `Outlet1Phase` at
the problem's pressure; no friction, no gravity. Film: Dittus-Boelter as a parsed material
from THM's element properties with the channel's input mass flux. Water:
`TabulatedBicubicFluidProperties` on (p, T) and (v, e) tables written from `garnet.th.water`.
Rod: two `HeatStructureCylindrical` (pellet, cladding; linear finite elements, the problem's
rings) and a `HeatStructure2DCoupler` with the gap conductance. Each cell is a plateau of
`axial_refinement` (default 4) elements and a plug of 1e-3 of a cell at each face in which
conductivities, heat capacities, gap conductance, film and power are zero; in the plateau
they are scaled by cell height over plateau length.

One `advance()` is one job of the runner: a shell script that starts one `moose-opt` per
channel, at most `parallel` (8) at once, from `work_dir/jit` (where MOOSE keeps its compiled
expressions). Steady: a pseudo-transient of implicit Euler steps from 0.1 s to 1e7 s, from the
last state when there is one; accepted when heat to the coolant and outlet mass flow balance
within 1e-8. Transient: one run per step, restarted from the state's checkpoint files. The
state is a folder of checkpoints that nothing writes again; `state_to_bytes` packs them.

Coolant outputs are IF97 (`garnet.th.water`) at the problem's pressure and the enthalpy
`h(p, T_in) + (cell mean of THM's total enthalpy) - (that of the inlet element)`;
`outlet_enthalpy_rise` is the total-enthalpy rise from the boundary fluxes.

### Changes made to the interrupted worker's adapter on 2026-12-25

The adapter found on disk ran (steady 5.3 s, a step 1.5 s, reference problem) and failed four
rows of the suite (zero power 3.4e-7 K, causality 1.2e-4 K, independence 2.5e-11 K, film
9.8e-5). Changed, each measured:

| Change | Why, measured |
|---|---|
| One process per channel, all in one job (`channels_per_run`, `parallel`) | In one process the channels share Newton's stopping test: 2.5e-11 K of cross-talk; now 0 (bit-equal). 50 channels in one process took 197 s for a steady state (earlier worker's note) |
| Coolant at the problem's pressure from the total enthalpy, counted from the inlet element | balance 1.34e-5 (the kinetic energy missing from a static enthalpy) became 7.7e-11; zero power 1.15e-5 K (the inlet boundary's flux carried an offset of 0.06 J/kg from the (p, T) table) became 1.7e-8 K |
| Reynolds number from the input mass flux, not the element's `rho u` | the element mass flux differs from the channel's by up to 5.5e-4 (first element) and 9e-5 (plateaus); the film coefficient differed from Dittus-Boelter at THM's own element state by 4.4e-4, now 1.0e-7 |
| `axial_refinement` default 4 (was 1) | coolant against IF97 at the cell's mean enthalpy 1.2e-2 K -> 3.5e-3 K; causality 1.2e-4 -> 1.5e-5 K |
| All processes start in one folder (`jit`) | MOOSE compiled the parsed materials anew in every fresh run folder: a transient step 3.9 s -> 1.5 s (one channel) |
| `OMPI_MCA_btl=self` for one-process runs | Open MPI otherwise maps a 16 MB segment in `/dev/shm` for each process (64 MB in the container; it held 672 segments, 48 MB, left by runs before 13:49). Results bit-equal with and without |
| One scaling of the flow variables for all channels of a deck | 50 channels in one deck failed: "The variable 'rhoA' has already been added with a different scaling factor" (a last-bit difference of the half assembly's flow per rod) |
| The module docstring | described a power ramp between cells that the code does not have |

## 2. Limitations (the adapter's `limitations`, with their sizes)

| Departure from the thermal problem | Size on the reference problem |
|---|---|
| Coolant: compressible 1-D flow (mass, momentum, total energy; HLLC, slope reconstruction); outputs at the problem's pressure from the total enthalpy | THM's own static temperature differs by the kinetic energy (u^2/2 rises 2.8 J/kg: 0.6 mK) and the pressure (2 kPa: 0.3 mK) |
| Coolant axially: cell value = mean of THM's element values, second order in the element length | 3.5e-3 K against IF97 at the cell's mean enthalpy (4 elements a cell); 1.2e-2 K with 1 |
| Coolant upstream: the finite-volume solution is not upwind only | power added in a cell changes the coolant below it by 1.5e-5 K (1.2e-4 K with 1 element a cell) |
| Film: Dittus-Boelter element by element at THM's fluid state; the problem's at the cell's mean enthalpy | the mean of the elements' fluid temperatures is below T(mean h) by the curvature of T(h): 1.7 to 3.1 mK of a 17 K film, 2.0e-4 relative (film.py) |
| Water tables (bicubic) for THM's own state | THM's temperature within 5e-6 K of IF97 at its (v, e) |
| Rod: r-z finite elements; axial conduction inside a cell, cut between cells by the plugs | rod row 2.2e-10; conductivity-integral balances with the problem's laws 7.1e-7 (10 rings) |
| Power, conductances and capacities of a cell in its plateau, scaled | totals kept per cell (data-file test, 1e-13) |
| `fuel_temperature_average`: ring means with the conductivity integral as weight | exact for constant conductivity (2.0e-10); see section 4 for the internal solver's |
| Transient: THM's implicit Euler, full Newton; the coolant's expansion is followed | first order in time; mass flow varies along a channel during a transient |
| Inlet: weak condition on an unheated one-element channel | mass flow into the heated channel within 1e-12 |
| Steady state: pseudo-transient, accepted at 1e-8 | heat imbalance 6.8e-11, mass 8.5e-13 |
| Single-phase liquid only | refused with `ThermalSolveError` (tests) |
| One process per channel | bit-independent; with several channels a run, 2.5e-11 K of cross-talk (`independence` then stated as 1e-10) |

## 3. Conformance (`garnet.th.conformance.run_all`, final suite of 2026-12-25 14:16)

Reference problem (2 channels, 12 cells), defaults; 19 participants, 157 s (script `conf.py`);
the same values, to the digits printed, from the eleven `test_conformance` tests of the test file.

| Row | Measured | Allowed (stated) | Base class | Why the stated value |
|---|---|---|---|---|
| shapes | 0 | 0 | 0 | |
| zero power | 1.75e-8 K | 3e-8 K | 1e-9 | Newton's tolerance (fuel centre); coolant 5e-9 K |
| balance | 7.7e-11 | 2.0e-8 | 1e-8 | twice the steady acceptance (heat and mass flow) |
| causality | 1.52e-5 K | 2e-5 K | 1e-9 | compressible finite volumes (limitations) |
| independence | 0 | 0 | 0 | one process a channel |
| rod: pellet, gap, cladding | 2.2e-10 | 1e-9 | 1e-6 | ring factors exact; Newton |
| rod: film | 2.01e-4 | 2.5e-4 | (rod) | film evaluated element by element (limitations) |
| rod: average | 2.0e-10 | 1e-9 | | |
| rod: conductivity integral | 7.1e-7 | 1e-6 | | linear elements, k varying in a ring |
| fixed point | 0 | 1e-9 K | 1e-9 | Newton starts converged |
| fixed point: independence | 0 | 0 | 0 | |
| relaxation: inertia | 3.5e-3 | 0.5 | 0.5 | |
| relaxation (40 steps of 5 s) | 1.5e-6 K | 3e-6 K | 1e-3 | slowest mode's tail, Newton |
| rollback | 0 | 0 | 0 | checkpoint files never changed |
| bytes | 0 | 0 | 0 | |
| water: coolant temperature | 3.52e-3 K | 4e-3 K | | FV enthalpy profile (limitations) |
| water: coolant density | 3.52e-3 K | 4e-3 K | | 7.4e-3 kg/m^3 |
| water: outlet enthalpy rise | 7e-14 K | 4e-3 K | | |

Looser than the base class, each explained in `limitations`: zero power, causality, film
(the base class has none; its `rod` value 1e-6 would apply). Not met for a reason of
principle at the base class's values: causality and film. Before the changes of section 1 (same
suite): zero power 3.4e-7 K, causality 1.2e-4 K, independence 2.5e-11 K, film 9.8e-5, balance
1.3e-5, water 1.2e-2 K.

## 4. Code to code: against `InternalParticipant`

Reference problem, the same object for both. Steady state; then a step of the power to 1.2
times and 20 implicit Euler steps of 0.1 s (2 s). Largest |MOOSE - internal| (script `c2c.py`):

| Output | Steady | At 2 s |
|---|---|---|
| coolant_temperature | 3.5e-3 K | 1.5e-2 K |
| coolant_density | 7.4e-3 kg/m^3 | 3.6e-2 kg/m^3 |
| fuel_temperature (Doppler) | 2.3e-3 K | 3.6e-2 K |
| fuel_temperature_centre | 3.1e-3 K | **0.25 K** |
| fuel_temperature_surface | 2.0e-3 K | 5.6e-2 K |
| fuel_temperature_average | **0.44 K** | **0.41 K** |
| clad_temperature_inner / outer | 2.0e-3 / 2.0e-3 K | 1.6e-2 / 5.7e-3 K |
| heat_transfer_coefficient | 1.4 W/(m^2 K) (4e-5) | 3.0 W/(m^2 K) |
| outlet_enthalpy_rise | 1.6e-5 J/kg | 67 J/kg (0.012 K) |
| outlet_temperature | 2.5e-9 K | 1.0e-2 K |

Causes of the three differences above 0.1 K, measured by changing one thing at a time:

| Difference | Run | Result | Cause |
|---|---|---|---|
| fuel_temperature_average, steady 0.44 K | 20 and 40 fuel rings (both solvers) | 0.112 K, 0.030 K: falls 4x per halving | radial mesh: the internal solver's trapezoidal rule in r^2 over the nodes is second order in the ring width with a varying conductivity (its docstring: 0.6 K too high at 10 rings); the adapter's ring means use the conductivity integral |
| fuel_temperature_average at 2 s, 0.41 K | the same | 0.117 K, 0.043 K | the same |
| fuel_temperature_centre at 2 s, 0.25 K | time step 0.05 s and 0.025 s (both) | 0.28 K, 0.30 K: not the time integration | |
| | 20 and 40 fuel rings | 0.024 K, 0.036 K | radial mesh in a transient: the heat capacity of 10 rings is distributed differently (finite elements with consistent capacity in THM, nodal volumes in the internal solver); converged at 20 rings within the other differences |
| (below 0.1 K) coolant and outlet at 2 s | internal `omega_t = 0.5` | outlet rise 180 J/kg, coolant 2.6e-2 K | the internal solver's upwind coolant storage (first order in the cell height) is part of the 67 J/kg |
| (below 0.1 K) steady coolant 3.5e-3 K | `axial_refinement` 1, 8 | 1.2e-2 K, 9.9e-4 K | THM's finite-volume profile (section 2) |

Property tables and where the film is evaluated contribute at most 3e-3 K to any steady
difference (sections 2 and 3).

## 5. Costs

16 cells a channel (79 elements), 8 processes at once, one job a call (script `cost.py`). A
"process" is one `moose-opt`; its wall time is split into MOOSE's initial setup (mostly
reading the water tables, and the restart files), its time steps and output, and the rest
(program start 0.73 s, measured with `moose-opt --version`, input parsing, mesh, exit).

| Channels | Steady, cold | Steady, from the last state | Transient step | Processes a call |
|---|---|---|---|---|
| 1 | 5.5 s | 1.9 s | 1.6 s | 1 |
| 4 | 4.5 s | 1.9 s | 1.6 s | 4 |
| 50 | 33 s | 13.6 s | 11.4 to 12.2 s | 50 |
| 4, one process (`channels_per_run=None`) | 14.0 s | 4.2 s | 3.0 s | 1 |
| 50, 7 channels a process (`channels_per_run=7`) | 47 s | 12.5 s | 6.5 to 9.9 s | 8 |
| 47, one process (the adapter as found; earlier worker's `dev/t47_serial.txt`) | 197 s | 71 s | 57 to 60 s | 1 |

The machine was shared with other workers (load average up to 15); the same 1-channel step
took 1.6 s at 14:50 and 2.5 s at 15:00. The raw logs of these runs were deleted by mistake
with their run folders; the numbers above are transcribed in `work/moose/w/costs_transcribed.txt`.
The 50-channel run in one process was stopped after 7 minutes of its first steady solve.

Per process of a transient step: 1.6 s = 0.83 s start, parsing, mesh and exit + 0.49 s
initial setup + 0.29 s time step and output; of a cold steady state: 4.3 s = 0.74 + 0.47 +
3.1 (14 pseudo-time steps, 27 Newton iterations). The first run in a new `work_dir` adds
2.5 s for the compilation of the parsed materials. Writing the inputs and reading the results
take 1 ms to 0.1 s; the state of 50 channels is 16 MB, packed or unpacked in 0.014 s.

What dominates a transient step is starting a process (1.3 s of 1.6 s), not the solve. What
would remove it: a MOOSE process that stays alive between calls and receives its inputs
(MOOSE as the master application with GARNET as a `MooseExternalApp`, or a preCICE
coupling), which keeps the mesh, the tables and the compiled materials in memory; or fewer
processes, several channels a run (`channels_per_run`), which gives up the bit-equal
independence of the channels (2.5e-11 K). The first is not small and was not built.

## 6. Tests in `tests/benchmarks/test_th_moose_thm.py`

Without a solver (16): water tables against IF97 node by node and the bicubic stencil of every
liquid state near the pressure made of IF97 nodes (11.3 % of the (v, e) nodes are); the axial
mesh and its maps; the decks of each grouping; the data files keep each cell's power (1e-13);
a stand-in for MOOSE (`FakeMoose`, a runner that executes the job script and writes the
result files of a known state) for outputs (coolant to 1e-9 K, balance 1e-13), restart from
the right checkpoint, rollback, bytes into a new participant, the life of state folders, a
failed run that changes nothing, the retry of only the groups that are not steady, refused
inputs and boiling, the limitations, and that the module imports with NumPy and SciPy only.
With MOOSE (4 + 11): the steady state's diagnostics; one process for all channels against
one for each (2.0e-12 K, in the film coefficient; asserted below 1e-6 K); four runs of one step against one run of four steps (bit-equal with steps of 2^-4 s; with steps of 0.05 s 1.7e-13 K, because inside one run MOOSE's steps are differences of its times);
a solve that would boil is refused and changes nothing; the eleven conformance tests.
