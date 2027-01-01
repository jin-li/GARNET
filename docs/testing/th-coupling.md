# Thermal-hydraulic coupling checks (experimental interface)

The checks of `garnet.th` (the experimental thermal-hydraulic coupling of the
[specification](../th_coupling.md)) and of the NEACRP benchmark modules
`garnet/benchmarks/neacrp.py`, `neacrp_coupled.py` and `th_four_solvers.py`.
Every adapter passes the same conformance suite; each check that needs an
external solver is skipped, with its reason, when that solver is not available.
The measured values behind the tolerances are in the records of
`vv/verification/th-coupling/`.

## Coverage

Counts are the tests collected at this revision by the default selection (slow
cases excluded; the slow cases are counted separately).

In `tests/verification/`:

- `test_th_water.py` (66): liquid-water properties against the check values of the IAPWS releases as typed into the test, thermodynamic identities, and the `iapws` package where installed.
- `test_th_channel.py` (39, and 1 slow): the internal rod-and-channel solver: energy balance, closed forms of film, cladding, gap and pellet, conductivity integral, order in the cell height, saturation refused, implicit Euler step against its linear equations, exponential and Bessel-mode references, energy accounting, front speed; code to code with the Rattle engine's Python reference; timings printed, not asserted (the 50 000-channel timing is `slow`).
- `test_th_conformance_internal.py` (41): the conformance suite on the `internal` adapter on five meshes, and adapters with a small defect built in that must fail the row concerned.
- `test_th_conformance_rattle.py` (34): the conformance suite on the `rattle` adapter with both engines (same output bytes), eighteen planted defects each caught by the row named with it, the adapter's table numerics.
- `test_th_mapping.py` (18): `ChannelMap`: power conservation against brute-force overlap sums on random non-matching meshes, matching meshes bit for bit, fill values, refused inputs.
- `test_th_driver.py` (34): the host: mock solvers with a closed-form coupled problem (contraction rates, fixed point, Anderson, explicit and implicit windows against written recursions, negative controls of the rollback), and GARNET's diffusion eigenvalue and transient solvers with the `internal` and `rattle` participants.
- `test_th_driver_hooks.py` (7): `apply_feedback` and `monitor`.
- `test_th_adapters.py` (3): the registry `garnet.th.adapters.make`: names, lazy import, unknown names refused.
- `test_th_runner.py` (7): `SpoolRunner` with its worker loop `tools/th_spool_worker.sh`, and `LocalRunner`.

In `tests/benchmarks/`:

- `test_neacrp.py` (26, and 5 slow): NEACRP data against itself and published statements, the cross-section formula, symmetries, power normalization, coupling hooks; the comparisons with published results on fine meshes are `slow`.
- `test_neacrp_coupled.py` (46, and 1 slow): the coupled benchmark driver on r = 1, nz = 14: TP2-1, TP2-2 and TP2-5 for internal against Rattle, a null transient, the edits on states where they follow by hand, the criteria on planted values, records written and read back, the runner's default power rule `mean` and the power rule that `report` compares; a short ejection is `slow`.
- `test_neacrp_th_split.py` (14): `th_split`: the default leaves everything as it was; sub-channels of a uniformly powered assembly give the fields of the one channel.
- `test_th_four_solvers.py` (22, and 1 slow): TP1: internal and Rattle on the real problem (TP1-3, TP1-7), the sizing of the boron step, the matched internal solver, criteria on planted values; GeN-Foam through its spool; MOOSE (`slow`).
- `test_th_moose_thm.py` (32): the MOOSE adapter: water tables, axial mesh, decks, a stand-in for MOOSE (`FakeMoose`) without a solver; restart, grouping, a refused solve and the conformance suite with MOOSE.
- `test_th_genfoam.py` (77): the GeN-Foam adapter: OpenFOAM list readers and writers, mesh, dictionaries, state handles without a solver; with GeN-Foam the conformance suite, failed runs, code to code with the internal solver and the Rattle engine, cost.
- `test_th_environment_only.py` (3): the solver tests find their folders through environment variables only and skip without them.

The conformance suite (`garnet.th.conformance`, specification section 7) can be
run on any participant factory; it returns its rows without raising:

```python
from garnet.th import conformance as cf
from garnet.th.adapters import make

rows = cf.run_all(lambda problem: make("internal", problem))
print(cf.format_table(rows))
print("failed rows:", len(cf.failed(rows)))
```

```text
test                              measured     allowed  unit       result
----------------------------------------------------------------------------
shapes                           0.000e+00   0.000e+00  violations pass
zero power                       2.274e-13   1.000e-10  K          pass
balance                          1.169e-16   1.000e-12  relative   pass
causality                        0.000e+00   0.000e+00  K          pass
independence                     0.000e+00   0.000e+00  K          pass
rod: pellet, gap, cladding       3.775e-15   1.000e-12  relative   pass
rod: film                        3.331e-15   1.000e-12  relative   pass
rod: average                     4.441e-16   1.000e-12  relative   pass
rod: conductivity integral       6.106e-15   1.000e-11  relative   pass
fixed point                      4.547e-13   1.000e-10  K          pass
fixed point: independence        0.000e+00   0.000e+00  K          pass
relaxation: inertia              3.594e-03   5.000e-01  fraction   pass
relaxation                       4.948e-12   1.000e-09  K          pass
rollback                         0.000e+00   0.000e+00  K          pass
bytes                            0.000e+00   0.000e+00  K          pass
water: coolant temperature       1.137e-13   1.000e-10  K          pass
water: coolant density           2.387e-13   1.000e-10  K          pass
water: outlet enthalpy rise      3.201e-14   1.000e-10  K          pass
failed rows: 0
```

The allowed values are the adapter's own (`balance_tolerance` and its
`conformance` dictionary). An adapter that needs a looser value states it and
says why in `limitations`; do not loosen a value to make a new adapter pass.

## Selection commands

From the repository root, with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1`:

Everything that needs no external solver:

```sh
python -m pytest -q -ra tests/verification/test_th_*.py \
    tests/benchmarks/test_th_*.py tests/benchmarks/test_neacrp*.py
```

At this revision, on one thread on a loaded machine: 350 passed, 119 skipped,
8 deselected in 92 s. With `RATTLE_TH_KERNEL=<kernel folder>` set before the same
command: 397 passed, 72 skipped, 8 deselected in 135 s.

The slow cases:

```sh
python -m pytest -q -ra -m slow tests/benchmarks/test_neacrp_coupled.py
python -m pytest -q -ra -m "slow or not slow" -k timing \
    tests/verification/test_th_channel.py
python -m pytest -q -ra -m slow tests/benchmarks/test_neacrp.py
```

The first (a 0.3 s rod ejection on the coarse mesh) passed in 10 s, the second
(the internal solver's two timing tests, printed and not asserted) in 17 s, the
third (the NEACRP neutronics against published results, 5 tests) in 255 s. The
tests with MOOSE and GeN-Foam were not run for this manual.

The 72 skips that remain with the Rattle engine are the tests that need MOOSE
(15 in `test_th_moose_thm.py`), GeN-Foam (55 in `test_th_genfoam.py`) or the
GeN-Foam spool of TP1 (2 in `test_th_four_solvers.py`). The MOOSE test of TP1
(`test_moose_against_internal_tp1_4_tp1_8`) is `slow`; the record gives 397 s
for it.

The commands the records were made with, including those through the solvers'
spools, head each record (`core.md`, `internal.md`, `moose-thm.md`, `genfoam.md`,
`four-solvers.md`). Their test counts are those of their dates; files have grown
since, so compare counts with a fresh collection
(`python -m pytest --collect-only -q <files>`), not with the records.

## Optional skips and their settings

- `RATTLE_TH_KERNEL`, the Rattle engine's `kernel` folder (with `rth/`, `twin/`
  and `bin/thermal-app`). Needed by `test_th_conformance_rattle.py`, the Rattle
  half of `test_th_driver.py`, `test_th_adapters.py`, the Rattle test of
  `test_neacrp_coupled.py` and the fast TP1 tests of `test_th_four_solvers.py`;
  without it 30, 5, 1, 1 and 7 tests skip with "the Rattle engine is not
  available".
- `GARNET_TH_TWIN`, the folder of the engine's Python front end (`frontend.py`);
  default `RATTLE_TH_KERNEL/twin`. Needed by the three code-to-code tests of
  `test_th_channel.py`, which otherwise skip with "the independent engine is not
  located".
- The `iapws` package. The engine's front end builds its water tables with it,
  and `test_th_water.py` compares with it; those tests skip without it. The
  internal solver does not need it.
- `GARNET_THM_SPOOL` (the spool folder of a live MOOSE worker) and
  `GARNET_THM_WORK` (a folder the worker sees under the same path). Needed by the
  tests with MOOSE in `test_th_moose_thm.py`: without them 15 tests skip and the
  17 without a solver run.
- `GARNET_GENFOAM_SPOOL` (the spool folder of a live worker) or
  `GARNET_GENFOAM_CMD` (a local command prefix), with the optional
  `GARNET_GENFOAM_WORK`, `GARNET_GENFOAM_KEEP=1` and `GARNET_GENFOAM_EARLIER`.
  Needed by `test_th_genfoam.py`: without them 55 tests skip and the 22 without a
  solver run.
- `GARNET_THM_SPOOL`, `GARNET_GENFOAM_SPOOL` and `GARNET_TP1_WORK`. Needed by the
  file-based tests of `test_th_four_solvers.py`, which skip with the missing
  variable named.

None of these variables has a default folder, and `test_th_environment_only.py`
checks that no solver test looks anywhere else. A spool counts as live when its
`worker.alive` file is younger than 10 s. A worker runs where the solver is
installed, usually in the solver's container:
`tools/th_spool_worker.sh <spool-folder> [<file to source first>]`.

## Fixture provenance

- **NEACRP data.** `garnet/benchmarks/data/neacrp_pwr.json` is written by
  `tools/neacrp_from_komodo.py` from the sample inputs of the nodal code KOMODO
  (MIT licence, tree `dec8c463e0c3c337db796e9569b044416868d083`); the licence
  notice is `garnet/benchmarks/data/neacrp_pwr.LICENSE.txt`. The file records the
  SHA-256 of the input files it was made from, and regenerating it gives the
  identical file (`neacrp-neutronics.md`, section 1.1). The benchmark
  specification itself was not available; KOMODO's inputs are its author's
  transcription of it.
- **Published reference values.** `REFERENCES` in `garnet/benchmarks/neacrp.py`
  were taken second-hand: the benchmark's reference solution as tabulated in a
  2022 response to an NRC request for additional information (Table A-1), and
  the peaking factors from a 2015 paper that cites the results report. One value
  is marked UNCONFIRMED and no test uses it. The benchmark documents
  (NEACRP-L-335 and NEA/NSC/DOC(93)25) were not opened first-hand
  (`neacrp-coupled.md`, section 10). Note of 2026-12-31: both have since been
  read on scans. The results report prints every value of `REFERENCES` except
  the unconfirmed one with the same digits, and the source strings now name it
  (`neacrp-neutronics.md`, the note below the table of published values).
- **Conformance reference problem.** Two channels (the second half an assembly)
  of 12 cells with PWR assembly data. Its solid laws, densities and geometry were
  written from memory of the NEACRP benchmark and equal those of the KOMODO data
  by reading; no test depends on their being the benchmark's (`core.md`,
  section 6).
- **Water check values.** The IAPWS coefficients and the 44 check values were
  typed from memory of the releases; they have not been compared with the
  documents. What speaks for them is listed in `internal.md`, section 1.
- **Other fixtures** are synthetic: the pin cell of `test_th_channel.py`, the
  mock solvers of `test_th_driver.py` and `test_th_driver_hooks.py`, and the
  stand-in `FakeMoose`.

## Verification records and raw results

The records are Markdown files in `vv/verification/th-coupling/`:

| Record | Subject |
| --- | --- |
| `core.md` | Mesh map, host, conformance suite, Rattle adapter |
| `internal.md` | Water properties, the internal solver, its adapter |
| `moose-thm.md` | The MOOSE adapter |
| `genfoam.md` | The GeN-Foam adapter |
| `four-solvers.md` | TP1: one NEACRP assembly with the four adapters |
| `neacrp-neutronics.md` | The NEACRP model without feedback, data provenance, coupling hooks |
| `neacrp-coupled.md` | TP2 and TP3: the NEACRP cases with feedback |
| `neacrp-fine-mesh.md` | TP4: the NEACRP cases on the mesh r = 8 |
| `neacrp-time-step.md` | TP5: the time step of NEACRP case C1 |
| `neacrp-mean-power.md` | TP6: the six NEACRP cases with the mean power, internal and Rattle adapters |
| `neacrp-fuel-density.md` | TP7: the fuel density of NEACRP case B1 |

The specification fixed the criteria TP1 to TP3 before the runs they judge; a
criterion that failed stays failed. The NEACRP record counts 40 rows met, 3 not
met (TP3-8 for A2 and B2, TP2-3 for B2) and 3 reported without a criterion. In
TP1 every other criterion with an allowed value passes; TP1-5 and TP1-9 did not
name the GeN-Foam output to compare, and are met with `coolant="cell"` and not
met with the adapter's default output, which reports a different quantity; the
criteria TP1-5b and TP1-9b, added after the first runs, pass (`four-solvers.md`).
The criteria TP4 were written on 2026-12-28 before their runs. Case B2 meets
its six rows; the range expected for its centre temperature was missed by
0.05 K. Cases A1, B1 and C1 meet their four rows with an allowed value each;
B1's maximum came 0.015 s before the earliest time forecast
(`neacrp-fine-mesh.md`).
The criteria TP5 were written on 2026-12-30 before their six runs of case C1
on r = 4 with smaller windows and with the mean power. Its six rows with an
allowed value are met. With KOMODO's windows and the power at the window's
end, the maximum of C1 lies about 14 % below the limit of a vanishing window;
with the mean power, 2.5 to 2.7 % (`neacrp-time-step.md`).
The criteria TP6 were written on 2026-12-31 before their twelve runs: the six
cases on r = 4 with the mean power, each with the internal solver and with the
Rattle adapter. Seven of its eight rows with an allowed value are met; TP6-6
is not met through the centre temperature of A2 and B2, as TP3-8. The two
adapters agree in the power at every window end within 4.2e-5
(`neacrp-mean-power.md`).
The criteria TP7 were written on 2026-12-31 before their run: case B1 on
r = 4 with a fuel density of 10282 kg/m³ (the pellet dishing taken off) in
place of the 10412 kg/m³ of the data file. Its three rows with an allowed
value are met. The maximum is 1.00 % of its value lower and the power at 5 s
0.26 % (`neacrp-fuel-density.md`).

Raw results (JSON records of every run, logs, diagnosis files) are not in the
repository. `vv/verification/th-coupling/result-records.sha256` holds the SHA-256
of the 103 result files the records rest on, with paths relative to the work
folder of the runs; `sha256sum -c result-records.sha256` run in that folder
verifies them (all 103 matched when the record was written, on 2026-12-26, and
again on 2026-12-28). `result-records-tp4.sha256`, `result-records-tp5.sha256`,
`result-records-tp6.sha256` and `result-records-tp7.sha256` do the same for
the result files of TP4, TP5, TP6 and TP7. Each JSON record also carries a
SHA-256 of the source files it ran from; `neacrp-coupled.md`, section 9 explains
what that checksum covers and its one known flaw.

## Failure triage

1. **Skips first.** Read the `-ra` summary. A skip names the missing variable, a
   spool without a live worker, or a missing package; a skipped test is no
   evidence for its path.
2. **A conformance row fails.** The row names the property (`balance`,
   `causality`, `rollback`, ...). The planted-defect tables in `core.md`,
   sections 0 and 3, and `internal.md`, section 5, show which defect makes which
   row fail. Bit-equality rows (`causality`, `independence`, `rollback`, `bytes`)
   usually mean a state changed in place or values crossing between channels.
3. **`ThermalSolveError`.** The solver refused a state: a coolant at saturation, a
   value outside an engine's tables, or a failed external run (a runner writes
   the command's output to a log in the case folder; the GeN-Foam adapter keeps
   the case of a failed run). The participant is unchanged, so the host can
   retry or stop.
4. **`RuntimeError` from `ChannelMap.to_channels`.** The mapped power does not
   add up. Check units (cm on the neutronics side, m in the thermal problem),
   `z_offset` and the channel layout.
5. **A coupled steady state that does not converge.** Read `history` (residual
   of each field, $k$, balance, the monitor's boron). Below some level the
   residual falls only at the rate of the neutronics solver's own iteration
   (about 5e-7 K in the fuel on the four-assembly problem of `core.md`, section
   5); tolerances must stay above it. Oscillation calls for `relaxation` below 1
   or `anderson_depth`.
6. **An implicit window with `converged = False`.** It was accepted after
   `max_iterations` passes; inspect its residual and the passes of the windows
   before it. Do not raise the limit without checking that the same tolerance is
   then met.
7. **A benchmark criterion changes.** `report` evaluates the JSON records in the
   folder given; `not run` means a record is missing. Compare the records'
   `versions.sources` checksums before attributing a change to the code.
