# NEACRP rod ejection with thermal-hydraulic feedback (TP2, TP3)

Record written 2026-12-25 at about 19:05 and updated at about 19:20 (records of B2 on r = 8 and
of A1), 20:00 (corrections after an independent check), 00:10 on 2026-12-26 (C2 on r = 8, C2's
transient, the comparison of the repeat runs) and 05:05 (C1's transient, A2's transient on
r = 8). Every run has ended. The report of section 3 counts 40 criteria rows met and 3 failed,
with 3 rows reported without criterion and none left to run. Of the criteria of `docs/th_coupling.md`, section 8, fixed at
14:28 on 2026-12-25 before the runs, these are met:
the two coupled solvers agree (internal against Rattle: TP2-1, TP2-2 for A2, B2, C2; TP3-1,
TP3-2 for A2), the energy balance holds (TP2-5, all three cases), the explicit-implicit gap
halves with the window (TP3-3, ratios 2.011 and 2.003), the critical boron of A2 shrinks its
change by 2.023 from mesh to mesh (TP2-3) and lands 5.04 ppm from the published 1160.6 ppm on
r = 8 (TP2-4), B2's lands 3.65 ppm from the published 1189.4 ppm (TP2-4), C2's series is A2's
(TP2-3 and TP2-4 met with the same numbers), the power and temperature edits of A2 and B2 are
within their allowances (TP3-4 to TP3-7, TP3-9; for example maximum power 107.8 % against
108.0 %, Doppler temperature at 5 s 553.3 °C against 554.6 °C), all six full-power criteria of
C2 are met (TP3-4 to TP3-9; highest centre temperature at 5 s 1713.3 °C against 1733.5 °C, 20.2 K
low, 25 K allowed; see section 5 for what that pass does not show), as
are the power and Doppler temperature at 5 s of B1 (TP3-10: 33.67 % against 32.0 %; TP3-11:
354.2 °C against 349.9 °C), of A1 (19.75 % against 19.6 %; 324.0 °C against 324.3 °C) and of
C1 (15.37 % against 14.6 %; 317.6 °C against 315.9 °C). The criterion TP3-8b, added after TP3-8
had failed, is met: A2 on r = 8 reaches 1678.35 °C at 5 s, 13.45 K below 1691.8 °C, inside the
range written with the criterion before its run.

Two criteria are not met, and both stay failed:

- **TP3-8:** the highest fuel centre temperature at 5 s is 1665.2 °C for A2 (26.6 K below the
  published 1691.8 °C) and 1560.3 °C for B2 (27.8 K below 1588.1 °C), with 25 K allowed, on the
  mesh r = 4 it was written for (section 5). The r = 8 result of TP3-8b does not change this.
- **TP2-3 for B2:** the change of the critical boron from r = 4 to r = 8 (8.4961 ppm) is
  smaller than the change from r = 2 to r = 4 (16.9901 ppm) by a factor of 1.9998, where 2 or
  more was required. It misses by 0.01 % of the ratio. What it shows is that on these meshes the
  error still falls with the mesh width and not yet with its square; the threshold of 2 had no
  margin for that (section 4).

Nothing is open: every run of this record has ended and every criterion has a result.

Times are local times of the work log (the dated log of the runs, kept with the raw results
outside the repository; note of 2026-12-28). The `finished` field of the records is in UTC, one
hour behind them.

Placeholders in this record: `<workspace>` is the workspace folder as the Python container sees
it; `<results>` is `<workspace>/work/tp/results`; `<spool>` is `<workspace>/work/spool`, the
folder of the solver workers' spool queues; `<cases>` is `<workspace>/work/tp/cases`;
`<rattle-kernel>` is the Rattle engine's folder as mounted in the Python container. Raw
results, logs and diagnosis scripts are not tracked in the repository; the paths under
`<workspace>/work/` say where they were when this record was written. The file
`result-records.sha256` beside this record holds the SHA-256 of 103 result files (the 31
evaluated records, the 20 repeats, the 29 files of the one-assembly problem of
`four-solvers.md`, 23 diagnosis files), with paths relative to `<workspace>/work/`; it verifies
with `sha256sum -c result-records.sha256` run in that folder (checked at 05:00 on 2026-12-26:
all 103 match).

## 1. What was run

Model and driver: `garnet/benchmarks/neacrp.py` (the NEACRP PWR rod-ejection benchmark, data from
the sample inputs of the MIT-licensed code KOMODO) and `garnet/benchmarks/neacrp_coupled.py`, on
the host `garnet/th/driver.py`.

| Case | Power | Geometry | Thermal channels | Time window |
|---|---|---|---|---|
| A1, A2 | zero (1e-4 % of rated), full | quarter core | 47 | 5 s |
| B1, B2 | zero, full | quarter core | 47 | 5 s |
| C1, C2 | zero, full | half core (one peripheral rod is ejected) | 86 | 5 s |

Meshes. `refine` r is the number of neutronics cells per 10.803 cm (half an assembly pitch of
21.606 cm) in each radial direction: grids of 34 x 34, 68 x 68 and 136 x 136 cells for the
quarter core on r = 2, 4, 8 (68 x 34 and 136 x 68 for the half core on r = 2, 4). Axially nz = 57
cells. The thermal mesh has 16 layers over the heated height of 3.673 m; one thermal channel
stands for one fuel assembly (assemblies cut by a symmetry line are a half or a quarter
channel). The mapping is `ChannelMap.from_grid` with the fuel starting 30 cm above the bottom of
the model.

Steady state: critical boron search (`model.critical_boron_stepper()`), `coupled_steady` with
constant relaxation 1, at most 40 iterations, stopped when `max |G(x) - x|` is below 0.01 K
(fuel temperature), 0.001 K (coolant temperature) and 0.01 kg/m³ (coolant density).

Transient: the participant is put back to its steady state, the transient stepper (BDF2,
monolithic step solver, `tol_step = 1e-8`) receives the steady fields before it is initialised;
implicit windows of KOMODO's widths (full power: 10 ms to 1 s, then 100 ms, 140 windows; zero
power: 5 ms to 1 s, then 50 ms, 280 windows), one neutronics step and one thermal step per
pass, each window repeated until the same tolerances are met, at most 30 passes. The thermal
step receives the mapped power at the window end. TP3-3 uses constant windows of 20, 10 and
5 ms, explicit and implicit, on r = 2 to 0.5 s. With every transient the static worth of the
ejected rod is reported: two eigenvalue solves at the steady fields and boron, rod in and rod
out (tolerances 1e-10 and 1e-8).

Adapters: `internal` and `rattle` for every criterion; `moose_thm` and `genfoam` for case A2
only, compared without a criterion (section 7). One thread per job, several jobs side by side.

Edits. Power: fission power over the model's share of the rated 2775 MW (693.75 MW for a quarter
core, 1387.5 MW for a half core). Doppler temperature: `0.3 T_centre + 0.7 T_surface` averaged
over the thermal cells with weight rods times cell height. Highest centre temperature: the
largest `fuel_temperature_centre`, the average rod of an assembly layer. Outlet temperature: of
the mixed flow, `T(sum w (h(T_in) + dh) / sum w)` at 15.5 MPa. Peaking: `model.peaking(q)`; the
"nodal" value is the largest (assembly, axial layer) power density over the core mean. TP2-5:
`|sum(w dh) - mapped power| / mapped power`, and unmapped power over fission power.

To reproduce a job, from `<workspace>/garnet` in the Python container with `PYTHONPATH=.`,
`RATTLE_TH_KERNEL=<rattle-kernel>`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`:

    python -m garnet.benchmarks.neacrp_coupled steady A2 --adapter internal --refine 4 --nz 57 \
        --out <results>/steady_A2_r4_internal.json
    python -m garnet.benchmarks.neacrp_coupled transient A2 --adapter internal --refine 4 --nz 57 \
        --scheme implicit --out <results>/tr_A2_r4_implicit_internal.json
    python -m garnet.benchmarks.neacrp_coupled transient A2 --adapter internal --refine 2 --nz 57 \
        --scheme explicit --window 0.02 --t-end 0.5 --out <results>/tp33_A2_r2_explicit_20ms.json
    python -m garnet.benchmarks.neacrp_coupled report <results>

Note of 2026-12-31: since the commit of 2026-12-31 the default of `--power-rule` is `mean`. The
`transient` commands above, and the jobs built from them, were run with `end`, the default then;
add `--power-rule end` to repeat them.

MOOSE jobs add `--adapter-option runner=spool:<spool>/moose2 --adapter-option work_dir=<cases>`;
GeN-Foam jobs add `--adapter-option runner=spool:<spool>/genfoam --adapter-option
work_dir=<cases> --adapter-option 'solid_reference_temperature={"fuel":900.0,"clad":600.0}'`
(its pin model takes constant solid properties; 900 K and 600 K are the values of its own
tests). A spool runner is refused at once if the worker's heartbeat file is missing or older
than 10 s. The jobs are listed in `<workspace>/work/tp/jobs.txt` (27 jobs) and
`<workspace>/work/tp/jobs_extra.txt` (3 jobs: the GeN-Foam transient again after a runner fault,
and the two MOOSE jobs); `<workspace>/work/tp/run_jobs.sh [N [LIST]]` runs a list N at a time and
skips a job whose record exists. Each record (`<results>/<name>.json`) holds the fields, the
histories, the edits, the mesh, the adapter and its options, the costs and the versions,
including a SHA-256 of the source files (see section 9). Tests of the driver:
`tests/benchmarks/test_neacrp_coupled.py` and `tests/verification/test_th_driver_hooks.py`.

## 2. Steady states

From the records in `<results>` (internal adapter unless named; Doppler, centre and outlet in °C).

| Case, mesh, adapter | Critical boron (ppm) | Iterations | Doppler | Centre max | Outlet | Peaking nodal / assembly |
|---|---|---|---|---|---|---|
| A2, r = 2 | 1191.2015 | 14 | 544.382 | 1618.888 | 324.111 | 2.16187 / 1.1569 |
| A2, r = 4 | 1174.0977 | 14 | 544.647 | 1645.205 | 324.111 | 2.19308 / 1.1779 |
| A2, r = 4, Rattle | 1174.0974 | 14 | 544.647 | 1645.204 | 324.111 | 2.19308 / 1.1779 |
| A2, r = 4, MOOSE | 1174.0833 | 14 | 544.645 | 1645.167 | 324.111 | 2.19304 / 1.1779 |
| A2, r = 2, GeN-Foam | 1196.1887 | 11 | 536.800 | 1402.981 | 324.111 | 2.19813 / 1.1576 |
| A2, r = 4, GeN-Foam | 1179.3434 | 11 | 536.781 | 1418.998 | 324.111 | 2.22974 / 1.1792 |
| A2, r = 8 | 1165.6430 | 14 | 544.801 | 1657.714 | 324.111 | 2.20784 / 1.1895 |
| B2, r = 2 | 1218.5363 | 15 | 542.035 | 1524.424 | 324.111 | 2.04946 / 1.1460 |
| B2, r = 4 | 1201.5462 | 15 | 542.272 | 1548.161 | 324.111 | 2.07833 / 1.1593 |
| B2, r = 4, Rattle | 1201.5459 | 15 | 542.272 | 1548.161 | 324.111 | 2.07833 / 1.1593 |
| B2, r = 8 | 1193.0502 | 15 | 542.419 | 1559.723 | 324.111 | 2.09233 / 1.1670 |
| C2, r = 2 | 1191.2015 | 14 | 544.382 | 1618.888 | 324.111 | 2.16187 / 1.1569 |
| C2, r = 4 | 1174.0977 | 14 | 544.647 | 1645.205 | 324.111 | 2.19308 / 1.1779 |
| C2, r = 4, Rattle | 1174.0974 | 14 | 544.647 | 1645.204 | 324.111 | 2.19308 / 1.1779 |
| C2, r = 8 | 1165.6430 | 14 | 544.801 | 1657.714 | 324.111 | 2.20784 / 1.1895 |

Every steady run converged. Published critical boron: 1160.6 (A2, C2), 1189.4 ppm (B2).

## 3. Criteria

<!-- BEGIN criteria table: output of `neacrp_coupled report`, 2026-12-26 05:00; replace as one block -->

Printed at 05:00 on 2026-12-26 by the report command run from the worktree, which carries the final sources since 02:19 (package checksum `55785d029ef60bb9`), on `<workspace>/work/final/results_all/`: copies of the 30 records of `<results>` and of the r = 8 transient of A2, 31 records. 40 rows met, 3 failed, 3 reported without criterion, none left to run.

| Id | Subject | Measured | Allowed | Result |
|---|---|---|---|---|
| TP2-1 | A2, r=4, nz=57 | 0.0003 ppm | 0.05 ppm | pass |
| TP2-2 | A2, r=4, nz=57 | Tf 0.000608 K, Tc 4.66e-05 K, rho 0.000272 kg/m^3 | 0.05 K, 0.05 kg/m^3 | pass |
| TP2-1 | B2, r=4, nz=57 | 0.0003 ppm | 0.05 ppm | pass |
| TP2-2 | B2, r=4, nz=57 | Tf 0.000645 K, Tc 4.87e-05 K, rho 0.000272 kg/m^3 | 0.05 K, 0.05 kg/m^3 | pass |
| TP2-1 | C2, r=4, nz=57 | 0.0003 ppm | 0.05 ppm | pass |
| TP2-2 | C2, r=4, nz=57 | Tf 0.000608 K, Tc 4.66e-05 K, rho 0.000272 kg/m^3 | 0.05 K, 0.05 kg/m^3 | pass |
| TP2-3 | A2 | r2 1191.20, r4 1174.10, r8 1165.64 ppm; |d24| / |d48| = 17.1037 / 8.4548 = 2.0230 | ratio >= 2 | pass |
| TP2-4 | A2 | 1165.64 ppm (+5.04) | 10 ppm (ref 1160.6) | pass |
| TP2-3 | B2 | r2 1218.54, r4 1201.55, r8 1193.05 ppm; |d24| / |d48| = 16.9901 / 8.4961 = 1.9998 | ratio >= 2 | fail |
| TP2-4 | B2 | 1193.05 ppm (+3.65) | 10 ppm (ref 1189.4) | pass |
| TP2-3 | C2 | r2 1191.20, r4 1174.10, r8 1165.64 ppm; |d24| / |d48| = 17.1037 / 8.4548 = 2.0230 | ratio >= 2 | pass |
| TP2-4 | C2 | 1165.64 ppm (+5.04) | 10 ppm (ref 1160.6) | pass |
| TP2-5 | A2, worst of 4 runs | 3.44e-16; 1.47e-05 | 1e-10; 1e-4 | pass |
| TP2-5 | B2, worst of 4 runs | 3.44e-16; 1.29e-05 | 1e-10; 1e-4 | pass |
| TP2-5 | C2, worst of 4 runs | 1.72e-16; 1.47e-05 | 1e-10; 1e-4 | pass |
| TP3-1 | A2, internal vs rattle | 1.76e-07 | 1e-4 relative | pass |
| TP3-2 | A2, internal vs rattle, 5 s | Tf 0.000838 K, Tc 5.32e-05 K, rho 0.000301 kg/m^3 | 0.05 K, 0.05 kg/m^3 | pass |
| TP3-3 | A2, r=2, P(0.5 s), explicit - implicit | gaps 20 ms 0.06692 %, 10 ms 0.03327 %, 5 ms 0.01661 %; ratios 2.011, 2.003 | ratios in [1.6, 2.4] | pass |
| TP3-4 | A2, maximum power | 107.8 (-0.2) | 1 % of rated (ref 108.0 %) | pass |
| TP3-4 | B2, maximum power | 106.6 (+0.286) | 1 % of rated (ref 106.3 %) | pass |
| TP3-4 | C2, maximum power | 107.6 (+0.519) | 1 % of rated (ref 107.1 %) | pass |
| TP3-5 | A2, time of max | 0.09 (-0.01) | 0.03 s (ref 0.1) | pass |
| TP3-5 | B2, time of max | 0.1 (-0.02) | 0.03 s (ref 0.12) | pass |
| TP3-5 | C2, time of max | 0.1 (+0) | 0.03 s (ref 0.1) | pass |
| TP3-6 | A2, power at 5 s | 103.5 (+0.0466) | 0.5 % of rated (ref 103.5 %) | pass |
| TP3-6 | B2, power at 5 s | 104.1 (+0.294) | 0.5 % of rated (ref 103.8 %) | pass |
| TP3-6 | C2, power at 5 s | 103.3 (+0.298) | 0.5 % of rated (ref 103.0 %) | pass |
| TP3-7 | A2, Doppler at 5 s | 553.3 (-1.31) | 5 K (ref 554.6) | pass |
| TP3-7 | B2, Doppler at 5 s | 551.1 (-0.916) | 5 K (ref 552.0) | pass |
| TP3-7 | C2, Doppler at 5 s | 552.7 (-0.818) | 5 K (ref 553.5) | pass |
| TP3-8 | A2, max centre at 5 s | 1665 (-26.6) | 25 K (ref 1691.8) | fail |
| TP3-8 | B2, max centre at 5 s | 1560 (-27.8) | 25 K (ref 1588.1) | fail |
| TP3-8 | C2, max centre at 5 s | 1713 (-20.2) | 25 K (ref 1733.5) | pass |
| TP3-8b | A2, r=8, max centre at 5 s | 1678 (-13.4) | 25 K (ref 1691.8) | pass |
| TP3-9 | A2, outlet at 5 s | 325.2 (+0.595) | 1 K (ref 324.6) | pass |
| TP3-9 | B2, outlet at 5 s | 325.3 (+0.612) | 1 K (ref 324.7) | pass |
| TP3-9 | C2, outlet at 5 s | 325.1 (+0.628) | 1 K (ref 324.5) | pass |
| TP3-10 | A1, power at 5 s | 19.75 (+0.147) | 2 % of rated (ref 19.6 %) | pass |
| TP3-10 | B1, power at 5 s | 33.67 (+1.67) | 2 % of rated (ref 32.0 %) | pass |
| TP3-10 | C1, power at 5 s | 15.37 (+0.771) | 2 % of rated (ref 14.6 %) | pass |
| TP3-11 | A1, Doppler at 5 s | 324 (-0.289) | 10 K (ref 324.3) | pass |
| TP3-11 | B1, Doppler at 5 s | 354.2 (+4.26) | 10 K (ref 349.9) | pass |
| TP3-11 | C1, Doppler at 5 s | 317.6 (+1.75) | 10 K (ref 315.9) | pass |
| TP3-12 | A1, maximum power | 73.64 % at 0.685 s, worth 796.5 pcm (1.0480 $) | no criterion (117.9 % at 0.56 s, worth 822.0 pcm) | reported |
| TP3-12 | B1, maximum power | 302 % at 0.465 s, worth 837.3 pcm (1.1017 $) | no criterion (244.1 % at 0.52 s, worth 831.0 pcm) | reported |
| TP3-12 | C1, maximum power | 474.6 % at 0.245 s, worth 967.4 pcm (1.2728 $) | no criterion (477.3 % at 0.27 s, worth 958.0 pcm) | reported |

Note of 2027-01-01: since this date `REFERENCES` holds the report's digits (Table 3.1 rod worth,
Table 3.2 time of the maximum). The table above was written with the rounded values; no verdict
changes. `report` now prints worth 821.8 pcm for A1, 0.517 s for B1 and 0.268 s for C1 in the
three TP3-12 rows.

Other adapters against internal (no criterion):

| Run | Adapter | Mesh | Critical boron (ppm), difference | Doppler (C), difference | Power history: largest relative difference; max power difference (% of rated); final Doppler difference (K) |
|---|---|---|---|---|---|
| A2 steady | genfoam | r=2, nz=57 | 1196.1887, +4.9872 | 536.80, -7.58 | - |
| A2 steady | genfoam | r=4, nz=57 | 1179.3434, +5.2456 | 536.78, -7.87 | - |
| A2 steady | moose_thm | r=4, nz=57 | 1174.0833, -0.0144 | 544.65, -0.00 | - |
| A2 transient (implicit, KOMODO windows, to 5 s) | genfoam | r=4, nz=57 | 1179.3434, +5.2456 | 536.78, -7.87 | 3.85e-03 over 140 windows; -0.368; -8.81 |
| A2 transient (implicit, KOMODO windows, to 5 s) | moose_thm | r=4, nz=57 | 1174.0833, -0.0144 | 544.65, -0.00 | 3.30e-04 over 140 windows; +0.008; +0.00 |

Mesh dependence of the steady state (internal adapter, no criterion):

| Case | Mesh | Critical boron (ppm) | Doppler (C) | Highest centre (C) | Hottest cell / core mean |
|---|---|---|---|---|---|
| A2 | r=2 | 1191.2015 | 544.382 | 1618.888 | 2.16187 |
| A2 | r=4 | 1174.0977 | 544.647 | 1645.205 | 2.19308 |
| A2 | r=8 | 1165.6430 | 544.801 | 1657.714 | 2.20784 |
| A2 | r=2, 4, 8: the band the series ends in | ratio 2.0230; continued at the observed ratio: 1157.3780; continued at ratio 4: 1162.8247 | ratio 1.7329; continued at the observed ratio: 545.010; continued at ratio 4: 544.852 | ratio 2.1039; continued at the observed ratio: 1669.045; continued at ratio 4: 1661.883 | ratio 2.1141; continued at the observed ratio: 2.22109; continued at ratio 4: 2.21276 |
| B2 | r=2 | 1218.5363 | 542.035 | 1524.424 | 2.04946 |
| B2 | r=4 | 1201.5462 | 542.272 | 1548.161 | 2.07833 |
| B2 | r=8 | 1193.0502 | 542.419 | 1559.723 | 2.09233 |
| B2 | r=2, 4, 8: the band the series ends in | ratio 1.9998; continued at the observed ratio: 1184.5520; continued at ratio 4: 1190.2181 | ratio 1.6121; continued at the observed ratio: 542.658; continued at ratio 4: 542.468 | ratio 2.0531; continued at the observed ratio: 1570.702; continued at ratio 4: 1563.577 | ratio 2.0634; continued at the observed ratio: 2.10549; continued at ratio 4: 2.09699 |
| C2 | r=2 | 1191.2015 | 544.382 | 1618.888 | 2.16187 |
| C2 | r=4 | 1174.0977 | 544.647 | 1645.205 | 2.19308 |
| C2 | r=8 | 1165.6430 | 544.801 | 1657.714 | 2.20784 |
| C2 | r=2, 4, 8: the band the series ends in | ratio 2.0230; continued at the observed ratio: 1157.3780; continued at ratio 4: 1162.8247 | ratio 1.7329; continued at the observed ratio: 545.010; continued at ratio 4: 544.852 | ratio 2.1039; continued at the observed ratio: 1669.045; continued at ratio 4: 1661.883 | ratio 2.1141; continued at the observed ratio: 2.22109; continued at ratio 4: 2.21276 |

<!-- END criteria table -->

Every window of every transient converged (0 unconverged windows in all 14 transient records).
Full-power transients at r = 4 took 293 to 320 passes for 140 windows (C2 320); B1 and A1 580
passes each for 280 windows.

## 4. Mesh dependence of the steady state

Cases A2 and B2, internal adapter, r = 2, 4, 8, nz = 57, from `steady_A2_r{2,4,8}_internal.json`
and `steady_B2_r{2,4,8}_internal.json`. "Ratio" is the change from r = 2 to 4 over the change
from r = 4 to 8. The limit of the refinement is given as a band: one end continues the series
geometrically at the observed ratio q (last value plus `d2 / (q - 1)`), the other at ratio 4,
the ratio of a second-order error (last value plus `d2 / 3`). Changes, ratios and band ends were
computed here from the unrounded values of the records (double precision) and then rounded for
the table; they agree with the mesh table of the report in section 3.

| Case, quantity | r = 2 | r = 4 | r = 8 | Changes | Ratio | Band of the limit | Published |
|---|---|---|---|---|---|---|---|
| A2, critical boron (ppm) | 1191.2015 | 1174.0977 | 1165.6430 | -17.1037, -8.4548 | 2.0230 | 1157.38 to 1162.82 | 1160.6 |
| A2, highest centre temperature (°C) | 1618.888 | 1645.205 | 1657.714 | +26.317, +12.509 | 2.1039 | 1661.88 to 1669.04 | (none for the steady state) |
| A2, hottest cell's power over the core mean | 2.16187 | 2.19308 | 2.20784 | +0.03120, +0.01476 | 2.1141 | 2.2128 to 2.2211 | 2.221 (see section 5) |
| A2, Doppler temperature (°C) | 544.382 | 544.647 | 544.801 | +0.26562, +0.15328 | 1.7329 | 544.85 to 545.01 | |
| B2, critical boron (ppm) | 1218.5363 | 1201.5462 | 1193.0502 | -16.9901, -8.4961 | 1.9998 | 1184.55 to 1190.22 | 1189.4 |
| B2, highest centre temperature (°C) | 1524.424 | 1548.161 | 1559.723 | +23.737, +11.562 | 2.0531 | 1563.58 to 1570.70 | (none for the steady state) |
| B2, hottest cell's power over the core mean | 2.04946 | 2.07833 | 2.09233 | +0.02887, +0.01399 | 2.0634 | 2.0970 to 2.1055 | |
| B2, Doppler temperature (°C) | 542.035 | 542.272 | 542.419 | +0.23665, +0.14679 | 1.6121 | 542.47 to 542.66 | |

The change roughly halves each time the mesh width is halved: on r = 2, 4, 8 the error still
falls with the mesh width, not yet with its square. A band is needed because the observed ratio
need not stay where it is: in the uncoupled model (`neacrp-neutronics.md`, section 3.3) the
ratio of successive changes of k rose toward 4 on finer meshes (2.84 and 3.24 for A1 up to
r = 16), while the nodal peaking of A1 kept ratios near 2.1 to 2.3 up to r = 16; that record
gives its limits as bands between the observed order and order 2, and this one does the same.
C2's series is A2's: its records on r = 2, 4, 8 are A2's steady state on the half core and
agree with A2's to rounding (on r = 8: boron 1.6e-10 ppm, Doppler 1e-10 K, centre 1.9e-8 K,
hottest-cell factor 2.3e-11), so TP2-3 for C2 is met with A2's ratio 2.0230 and TP2-4 with
+5.04 ppm. Both published critical boron values of A2 and B2 lie inside the bands (A2 near the middle, B2 near the
upper end). The forecast of A2 on r = 8 made before its run, 1169.8 ppm, assumed that the error
falls with the square of the width and was wrong by 4.2 ppm.

TP2-3 (the change must shrink by 2 or more) is met for A2 with 2.023 and not met for B2 with
1.9998. The threshold was badly chosen by the author of the criteria: ratios of 2.08 and 2.20 on
the same meshes (B1 and C1, uncoupled) were already on record when it was written, so a
threshold of 2 had no margin against an error that is still of first order. The two numbers
together show the same thing, a first-order error on these meshes; they do not show a defect.
B2's failure stays recorded as such (`docs/th_coupling.md`, section 8, note of 19:12).

## 5. The failed criterion TP3-8

TP3-8 (highest fuel centre temperature at 5 s, mesh r = 4, 25 K allowed) is not met: A2
1665.229 °C against 1691.8 °C (26.6 K low), B2 1560.275 °C against 1588.1 °C (27.8 K low). It
stays recorded as failed. The diagnosis below was made afterwards (records in
`<workspace>/work/diag-centre/`, its notes in `STATUS.md` there, and the mesh series of
section 4).

### Measured

- The shortfall is in the steady state before the ejection: 1645.205 °C (A2) and 1548.161 °C
  (B2). The rise to 5 s is 20.0 K and 12.1 K.
- No cause was found in this model's rod solution. What was checked: the steady centre
  temperature does not depend on the number of radial rings (10, 20 and 40 agree to 1e-12 K),
  and the material laws equal KOMODO's within 6e-6 relative. What is not known: the reference
  code's rod model and its gap convention. KOMODO's convention alone (gap conductance on the
  cladding's inner radius) moves the value by -4.4 K for A2 and -4.2 K for B2, away from the
  reference; a different convention in the reference code could move it either way.
- It follows the neutronics mesh (section 4): steady centre maximum on r = 2, 4, 8 1618.888,
  1645.205, 1657.714 °C (A2) and 1524.424, 1548.161, 1559.723 °C (B2); the hottest cell's power
  over the core mean 2.16187, 2.19308, 2.20784 (A2) and 2.04946, 2.07833, 2.09233 (B2).
- Sensitivity of the hottest cell, from the rod analysis of the diagnosis: +18.3 K of centre
  temperature per 1 % of its power (A2), +16.9 K (B2). The hottest cell of A2 is a half
  assembly on the symmetry row, layer 123.7 to 153.7 cm, 39.22 kW/m. Within the hottest
  assembly layer on r = 4 the hottest quarter carries 1.0088 times the layer's mean power (A2),
  1.0068 (B2).
- With 2 x 2 thermal channels per assembly on r = 4 (option `th_split` of the model, in a copy of
  the sources under `<workspace>/work/diag-centre/tree`; 157 channels; records
  `<workspace>/work/diag-centre/tr_A2_r4_implicit_internal_split2.json` and
  `tr_B2_r4_implicit_internal_split2.json`; 0 unconverged windows):

  | | A2, one channel | A2, 2 x 2 | B2, one channel | B2, 2 x 2 |
  |---|---|---|---|---|
  | Steady centre max (°C) | 1645.205 | 1661.594 | 1548.161 | 1560.060 |
  | Centre max at 5 s (°C) | 1665.229 (-26.6 K) | 1682.437 (-9.4 K) | 1560.275 (-27.8 K) | 1572.193 (-15.9 K) |
  | Maximum power (%) | 107.800 | 107.805 | 106.586 | 106.580 |
  | Power at 5 s (%) | 103.547 | 103.547 | 104.094 | 104.089 |
  | Doppler at 5 s (°C) | 553.291 | 553.669 | 551.084 | 551.447 |
  | Outlet at 5 s (°C) | 325.195 | 325.195 | 325.312 | 325.310 |
  | Critical boron (ppm) | 1174.098 | 1173.935 | 1201.546 | 1201.382 |

  Every other TP3 quantity moves by less than 0.4 K or 0.01 % of rated power. With 2 x 2
  channels TP3-8 would be met on r = 4; this is a different model from the one the criterion
  was written for, and it does not change TP3-8's result.
- Rise of the centre temperature from the steady state to 0.5 s: +4.26 K on r = 2
  (`tp33_A2_r2_implicit_10ms`) against +4.58 K on r = 4 (`tr_A2_r4_implicit_internal`). Rise to
  5 s: A2 +18.74 K on r = 2 (`<workspace>/work/diag-worth/out/A2_tr_r2.json`) and +20.02 K on
  r = 4; B2 +12.13 K and +12.11 K. The rise depends little on the mesh.

### From the literature at hand

- NODAL3 paper (T. M. Sembiring, S. Pinem, P. H. Liem, J. Tek. Reaktor. Nukl. 17(3), 2015,
  pages 141-148; text in `<workspace>/work/diag-centre/tridam_clean.txt`), Table 2, read for
  this record: for case C2 the reference "power peaking factor" is 2.221 and NODAL3 gives 2.237
  (+0.72 %) with 2 x 2 x 1 nodes per assembly and layer. The same table gives the reference
  critical boron of C2 as 1160.60 ppm, which is A2's; C2 starts from A2's steady state. The
  paper names PANTHER as the code of the reference solution. Its table also gives NODAL3's
  maximum centre temperature of C2 at 5 s, 1755.64 °C against the reference 1733.50 °C
  (+22.1 K), with a maximum power 7 % higher than the reference.
- An INEL RELAP5/NESTLE report on this benchmark, as cited in the diagnosis notes (`STATUS.md`)
  and not re-read for this record: its steady maximum fuel temperatures and their percentage
  differences imply reference steady centre temperatures near 1672 °C (A2) and 1577 °C (B2);
  by the same notes it uses four nodes per assembly and one thermal pipe per assembly.

### Inferred

How the numbers below were computed: the bands of section 4; the shortfall of the hottest
cell's power on r = 4 against its band, times the sensitivity of 18.3 K (A2) or 16.9 K (B2) per
1 %; for the value at 5 s, the steady band plus a rise to 5 s whose low end is the r = 4 rise and
whose high end is the r = 2 and r = 4 rises continued at ratio 2 (A2: 20.02 to 21.31 K; B2: the
two rises differ by 0.013 K, so 12.11 K); for the 2 x 2 layout, the 5 s gain it shows on r = 4
(+17.21 K for A2, +11.92 K for B2) added on top.

| | A2 | B2 |
|---|---|---|
| Hottest cell's power on r = 4 below its band | 0.90 to 1.28 % | 0.90 to 1.31 % |
| That, in centre temperature | 16.4 to 23.4 K (centre band: 16.7 to 23.8 K) of the 26.6 K | 15.2 to 22.1 K (centre band: 15.4 to 22.5 K) of the 27.8 K |
| One channel per assembly at the mesh limit, at 5 s | 1681.9 to 1690.4 °C: 1.4 to 9.9 K below 1691.8 °C | 1575.7 to 1582.8 °C: 5.3 to 12.4 K below 1588.1 °C |
| 2 x 2 channels at the mesh limit, at 5 s | 1699.1 to 1707.6 °C: 7.3 to 15.8 K above | 1587.6 to 1594.7 °C: 0.5 K below to 6.6 K above |

- The radial mesh error of the hot assembly's power on r = 4 is the larger part of the
  shortfall in both cases. At the mesh limit, both readings (rod of an assembly, rod of a
  quarter assembly) fall inside the 25 K allowance for A2 and for B2.
- The steady band of A2 (1661.9 to 1669.0 °C) lies 3 to 10 K below the reference steady value
  of about 1672 °C, and B2's (1563.6 to 1570.7 °C) 6 to 13 K below about 1577 °C; both
  reference values are second-hand (implied by the RELAP5/NESTLE figures as given in the
  diagnosis notes) and were not re-read.
- Peaking of A2: the published 2.221 lies at the upper end of the band of the assembly reading
  (2.2128 to 2.2211) and 0.5 to 0.9 % below the band of the quarter-assembly reading (the
  assembly band times 1.0088: 2.2322 to 2.2406). For B2 the only figure at hand is the value of
  about 2.109 implied by the RELAP5/NESTLE notes (second-hand): it lies 0.17 % above the assembly
  band (2.0970 to 2.1055) and 0.11 % below the quarter-assembly band (times 1.0068: 2.1112 to
  2.1198), so B2 does not separate the two readings.
- Which rod the reference solution reports, the assembly's or a quarter assembly's, was not
  determined: no document at hand gives the reference code's mesh.

### Case C2: TP3-8 met, and what that does not show

Measured (`tr_C2_r4_implicit_internal`, r = 4, half core, 86 channels; 140 windows, 320 passes,
no unconverged window; 25110 s, 161 s a window, 70.4 s a neutronics pass):

| Quantity | C2 | Published | Difference | Allowed |
|---|---|---|---|---|
| Maximum power (TP3-4) | 107.619 % | 107.1 % | +0.519 % | 1 % |
| Time of the maximum (TP3-5) | 0.100 s | 0.10 s | 0.00 s | 0.03 s |
| Power at 5 s (TP3-6) | 103.298 % | 103.0 % | +0.298 % | 0.5 % |
| Doppler at 5 s (TP3-7) | 552.682 °C | 553.5 °C | -0.818 K | 5 K |
| Highest centre at 5 s (TP3-8) | 1713.261 °C | 1733.5 °C | -20.2 K | 25 K |
| Outlet at 5 s (TP3-9) | 325.128 °C | 324.5 °C | +0.628 K | 1 K |

All six are met. Time course of the highest centre temperature, from the steady 1645.205 °C:

| t (s) | 0.1 | 0.5 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| Rise, C2 (K) | +2.06 | +11.71 | +22.48 | +40.49 | +53.56 | +62.34 | +68.06 |

It was still rising at 5 s (5.7 K in the last second). A2 for comparison: +8.49 K at 1 s,
+20.02 K at 5 s. The rise at 5 s over the rise at 1 s is 2.36 (A2), 2.43 (B2) and 3.03 (C2).
The hottest-cell factor (`peaking_nodal` in the history) goes from 2.19312 at 0 s to 2.26707 at
0.1 s and 2.22327 at 5 s in C2; in A2 it falls from 2.19312 to 2.14114. The ejected rod of C2 is
off centre.

Inferred:

- C2 starts from A2's steady state, which on r = 4 is 12.5 K below the r = 8 value and about
  27 K below the about 1672 °C that the literature implies (second-hand, not re-read).
- C2 stays inside the allowance because its rise, 68.06 K, is 6.6 K more than the rise that the
  second-hand value implies for the reference (1733.5 - 1672 = 61.5 K).
- The pass is therefore no evidence against the mesh error described above. Whether the larger
  rise is itself a mesh effect is not known: A2's rise grew from 18.74 K on r = 2 to 20.02 K on
  r = 4 and to 20.64 K on r = 8, and no C2 transient on another mesh exists. On r = 4, C2's
  transient took 4.6 times the wall time of A2's (25110 s against 5407 s); A2's own transient on
  r = 8 took 34378 s.

A forecast that was wrong. At 21:09 on 2026-12-25, from the window lines printed up to 1.0 s
and before the result existed, the work log recorded that TP3-8 for C2 would fail by 34 to
35 K (1698.2 to 1699.9 °C). It scaled C2's rise at 1 s (22.49 K) by the ratios of the rises at
5 s and 1 s seen in A2 and B2 (2.36 and 2.43). C2's ratio is 3.03, and the result is 1713.26 °C,
met with 4.8 K to spare.

### Criterion added after the failure: TP3-8b

Written into `docs/th_coupling.md`, section 8, at 18:52 on 2026-12-25, after TP3-8's failure
was known and before its run; it does not replace TP3-8:

| Id | Statement | Allowed |
|---|---|---|
| TP3-8b | Case A2 on r = 8 (nz = 57, one channel per assembly, the same windows): highest fuel centre temperature at 5 s against 1691.8 °C. Expected from the steady state on r = 8 and the rise on r = 4: 1677.7 to 1678.5 °C | 25 K |

The criterion stays as written there. Remark on its expected range, computed for this record
from `steady_A2_r8_internal`, `tr_A2_r4_implicit_internal` and
`<workspace>/work/diag-worth/out/A2_tr_r2.json`: the lower end is the r = 8 steady value plus the
r = 4 rise, 1657.714 + 20.024 = 1677.74 °C; the upper end, 1678.5 °C, was the author's estimate
when the criterion was written. From the rises on r = 2 and r = 4 (18.735 and 20.024 K, change
1.289 K), the value expected on r = 8 is 1678.38 °C if the rise grows one more step at ratio 2,
and 1678.06 °C at ratio 4; the limit of the rise series gives 1679.03 °C at ratio 2 and
1678.17 °C at ratio 4. If the result falls outside 1677.7 to 1678.5 °C, that will be reported as
such; the judgement of TP3-8b is the 25 K against 1691.8 °C.

**Result: TP3-8b is met.** Measured (`<workspace>/work/final/results_r8/tr_A2_r8_implicit_internal.json`,
run from the final copy of the sources, 19:25 on 2026-12-25 to 04:58:39 on 2026-12-26):

- Highest centre temperature at 5 s 1678.350 °C, 13.45 K below 1691.8 °C (25 K allowed), inside
  the range written with the criterion before the run (1677.7 to 1678.5 °C).
- Steady state of the run: centre 1657.714 °C and critical boron 1165.6430 ppm, as in the
  stand-alone steady run on r = 8. Rise during the 5 s: 20.637 K (r = 4: 20.024 K; r = 2:
  18.735 K). Against r = 4 at 5 s: +13.12 K, of which 12.51 K in the steady state and 0.61 K in
  the rise.
- Other quantities:

  | Quantity | r = 8 | r = 4 | Published |
  |---|---|---|---|
  | Maximum power | 108.034 % | 107.800 % | 108.0 % |
  | Time of the maximum | 0.09 s | 0.09 s | 0.10 s |
  | Power at 5 s | 103.610 % | 103.547 % | 103.5 % |
  | Doppler at 5 s | 553.627 °C | 553.291 °C | 554.6 °C |
  | Outlet at 5 s | 325.217 °C | 325.195 °C | 324.6 °C |
  | Frozen-field rod worth | 52.88 pcm | 51.30 pcm | 90 pcm |
  | Hottest-cell factor at 0 s / 5 s | 2.20786 / 2.15463 | 2.19312 / 2.14114 | |

  Largest relative difference of the power between the two meshes over the 140 windows:
  2.2e-3.
- 34378 s; 140 windows, 307 passes, none unconverged; 177.6 s a window on average, 80.9 s a
  neutronics pass (the machine was shared with other jobs until 02:17).

A forecast that held. At 02:22 on 2026-12-26, before the result, the work log recorded
1678.4 °C, from the ratio of the rises on r = 8 and r = 4 up to 0.7 s (1.034 to 1.039; at 5 s it
is 1.031). The measured value is 0.05 K from it, and 0.03 K from the one-step estimate at ratio 2
of the remark above (1678.38 °C).

Inferred. The rises on r = 2, 4, 8 (18.735, 20.024, 20.637 K; changes 1.289 and 0.613 K, ratio
2.103) end in a band of 20.84 to 21.19 K (continued at ratio 4 and at the observed ratio).
Added to the steady band of section 4 (1661.88 to 1669.04 °C, same pairing of ends), the value
at 5 s in the limit of the mesh lies between 1682.7 and 1690.2 °C, 1.6 to 9.1 K below
1691.8 °C. This replaces the estimate of the "Inferred" table above for A2 with one channel
(1681.9 to 1690.4 °C), which had only two rises. It is the reading in which the reference
reports the average rod of an assembly; the quarter-assembly reading of the 2 x 2 table stays
as it is, measured on r = 4 only.

What the result shows: the shortfall on r = 4 follows the radial mesh as predicted, to within
0.1 K of the prediction. What it does not show: it does not turn TP3-8 into a pass (A2 and B2 on
r = 4 stay failed; B2 was not run on r = 8), and it does not settle which rod the reference
reports.

## 6. Worth of the ejected rod at full power

The static worth reported with the transients, taken with the thermal fields frozen at the
steady state, is about half the published worth: A2 48.13 pcm on r = 2 and 51.30 pcm on r = 4,
B2 37.48 pcm on r = 2 and 36.85 pcm on r = 4, against the published 90 and 99 pcm. Taken with
the thermal feedback relaxed at constant power (rod out, fields re-converged at 100 % power at
the same boron), the worth is 82.26 pcm (A2, r = 2), 86.22 pcm (A2, r = 4) and 100.55 pcm (B2,
r = 2), close to the published values. C2 shows the same kind of gap: its frozen-field worth on
r = 4 is 52.59 pcm (k 1.000000100 rod in, 1.000526303 rod out, delayed fraction 760 pcm)
against the published 78 pcm; it was not diagnosed further. From `<workspace>/work/diag-worth/` (`STATUS.md`, records
in `out/`):

- No defect was found in the model, the map, the orientation, the feedback or the coupling:
  coolant temperature rises with the axial index, the rodded cells are at the outlet end, a
  deeper rod lowers k (10 steps deeper: -11.6 pcm), rod positions as in the KOMODO input text.
- What shrinks the frozen worth is the coolant-density profile of the coupled state: in the
  uniform state at the same boron the frozen worth is 74.3 pcm (A2, r = 2), with only the fuel
  temperature field 109.8 pcm, with only the coolant fields 34.1 pcm.
- 58 % of the A2 worth (62 % of B2's) needs the flux shape to change (first-order perturbation
  20.18 pcm against 48.13 pcm, with an adjoint of the diagnosis's own; GARNET's adjoint solve
  stopped after one outer iteration on A2 and B2, a separate finding not touched here; note of
  2026-12-28: the stop comes from a check of this fork's solver, see `neacrp-neutronics.md`,
  section 6).
- Point kinetics, a reactivity ramp over 0.1 s without feedback: 90 pcm would give a peak of
  113.2 %; the published 108.0 % at 0.1 s needs 57.2 pcm. For B2, 99 pcm would give 115.5 %;
  the published 106.3 % at 0.12 s needs 43.8 pcm. The frozen-field worth of this model is
  consistent with the published power peak, and the run's peaks agree with the published ones
  (TP3-4).

Not determined: the benchmark's own definition of the rod worth. The benchmark report was not
at hand. The published values are consistent with a worth taken with the feedback relaxed at
constant power, not with frozen fields; that is a reading, not a confirmation. No criterion is
set on the full-power worth.

## 7. Other adapters on case A2

MOOSE (`moose_thm`) agrees with the internal solver to 0.0144 ppm in the critical boron, 0.00 K
in the Doppler temperature, 3.30e-4 relative in the power of every one of the 140 windows and
+0.008 % of rated power in the maximum (r = 4; report's second table). Its centre maximum at
5 s is 1665.218 °C against 1665.229 °C. GeN-Foam (`genfoam`) is 5.25 ppm higher in the critical
boron and 7.87 K lower in the Doppler temperature at the steady state (r = 4; 4.99 ppm and 7.58 K
on r = 2), within 3.85e-3 relative in the power of every window, -0.368 % of rated power in the
maximum, and 8.81 K lower in the Doppler temperature at 5 s. Its highest centre temperature is
1419.0 °C at the steady state and 1433.2 °C at 5 s, about 226 K and 232 K below the internal
solver's.

The reason for GeN-Foam's offset is its declared limitation: its pin model takes constant solid
properties, here the laws evaluated at 900 K (fuel) and 600 K (cladding)
(`genfoam.md` in this folder). The fuel conductivity at 900 K is higher than at the hot centre,
so the centre and the Doppler temperature come out low and the Doppler feedback weaker, which
raises the critical boron (a reading of the cause; the share of each effect was not measured
here). Its upwind coolant adds up to half a cell's rise to the rod
temperatures (genfoam.md). No criterion is put on GeN-Foam's benchmark results.

Cost per thermal call, 47 channels of 16 cells, from `steady.costs.thermal_seconds_per_solve`
and `transient.costs.thermal_seconds_per_pass` of the four `tr_A2_r4_implicit_*.json`:

| Adapter | Steady solve | Time step (one pass) | Neutronics per pass | Wall time of the job |
|---|---|---|---|---|
| internal | 1.3 ms | 2.8 ms | 15.53 s | 5407 s |
| Rattle | 7.0 ms | 13.6 ms | 16.01 s | 5532 s |
| MOOSE | 22.2 s | 13.8 s | 15.73 s | 10159 s |
| GeN-Foam | 1.12 s | 0.45 s | 15.95 s | 5717 s |

The jobs ran side by side under load, so these are not timings of an idle machine. The
stand-alone steady records of the same adapters give other per-solve times (GeN-Foam 6.35 s in
`steady_A2_r4_genfoam`, MOOSE 23.0 s, Rattle 5.6 ms): the cost of an external solver depends on
the load of the machine. One neutronics pass costs 15.5 to 16.0 s in all four: the thermal side
is negligible for internal, Rattle and GeN-Foam, and nearly doubles the time of a pass for
MOOSE. Threads do not help the neutronics: one cold eigenvalue solve of A2 on r = 4 took 16.5 and
18.5 s with one thread and 18.1 and 19.3 s with four (measured earlier for this record,
`<workspace>/work/tp/thread_timing.py`).

## 8. Zero-power cases

B1 (r = 4, internal, `tr_B1_r4_implicit_internal`): critical boron 1263.88 ppm (published
1254.6). TP3-10 is met: power at 5 s 33.67 % against 32.0 % (+1.67 % of rated, 2 % allowed).
TP3-11 is met: Doppler temperature at 5 s 354.2 °C against 349.9 °C (+4.26 K, 10 K allowed).
Reported without criterion (TP3-12): maximum power 302.0 % at 0.465 s with a static rod worth of
837.3 pcm (1.1017 $), against the published 244.1 % at 0.52 s and 831 pcm. Also without
criterion: highest centre temperature at 5 s 575.0 °C (published 559.8 °C), outlet 298.5 °C
(297.6 °C).

A remark on the peak, not a claim of agreement: the worth here is 6.3 pcm above the published
one, and the model's delayed fraction is 760 pcm. The excess over prompt critical is then
77.3 pcm against 71.0 pcm if the published worth is taken on the same delayed fraction (not
checked), 9 % more. Near prompt critical the peak grows about with the square of that excess
(section 8 of the specification), which makes about 19 % in the peak; the computed peak is
24 % above the published one. A worth difference of this size can account for a peak
difference of this size; that is why no criterion is put on the peak.

A1 (r = 4, internal, `tr_A1_r4_implicit_internal`; 280 windows, 580 passes, 0 unconverged):
critical boron 572.2415 ppm (published 567.7). TP3-10 is met: power at 5 s 19.75 % against
19.6 % (+0.15 % of rated, 2 % allowed). TP3-11 is met: Doppler temperature at 5 s 324.0 °C
against 324.3 °C (-0.29 K, 10 K allowed). Reported without criterion (TP3-12): maximum power
73.64 % at 0.685 s with a static rod worth of 796.46 pcm (1.0480 $), against the published
117.9 % at 0.56 s and 822 pcm. Also without criterion: highest centre temperature at 5 s
665.35 °C (published 673.3 °C), outlet 293.125 °C (293.1 °C).

A remark on the peak, not a claim of agreement: by the mesh study of the uncoupled model
(`neacrp-neutronics.md`, section 3.3; A1 at a fixed boron of 560.53 ppm and nz = 28, so not the
same state as this run) the worth is 797.28 pcm on r = 4 and 819.02 pcm on r = 16, with a band
of the limit of 820.9 to 821.9 pcm. On r = 4 the worth is therefore about 25 pcm short, and the
excursion is only just above prompt critical: 1.048 $ here against 1.08 $ if the published
822 pcm is taken on the model's 760 pcm (not checked). The excess over prompt critical is 36.5 pcm
here against 62 pcm. The peak of this case on this mesh is not a test of the coupling, which is
why TP3-12 carries no criterion.

C1 (r = 4, internal, half core, `tr_C1_r4_implicit_internal`; 280 windows, 582 passes, 0
unconverged; 30716 s, 108 s a window): critical boron 1145.1202 ppm (published 1135.3). TP3-10
is met: power at 5 s 15.37 % against 14.6 % (+0.77 % of rated, 2 % allowed). TP3-11 is met:
Doppler temperature at 5 s 317.65 °C against 315.9 °C (+1.75 K, 10 K allowed). Reported without
criterion (TP3-12): maximum power 474.6 % at 0.245 s with a static rod worth of 967.4 pcm
(1.2728 $), against the published 477.3 % at 0.27 s and 958 pcm. Also without criterion: highest
centre temperature at 5 s 706.74 °C (published 676.1 °C), outlet 291.91 °C (291.5 °C).

The three zero-power cases side by side (r = 4; the published worth is taken on the model's
delayed fraction of 760 pcm, which was not checked):

| Case | Worth (pcm) | Excess over prompt critical (pcm) | Maximum power | Published |
|---|---|---|---|---|
| A1 | 796.46 (1.048 $) | 36.5 (published 62) | 73.64 % at 0.685 s | 117.9 % at 0.56 s, 822 pcm |
| B1 | 837.33 (1.102 $) | 77.3 (published 71.0) | 302.0 % at 0.465 s | 244.1 % at 0.52 s, 831 pcm |
| C1 | 967.36 (1.273 $) | 207.4 (published 198) | 474.6 % at 0.245 s | 477.3 % at 0.27 s, 958 pcm |

Inferred: C1's peak lies close to the reference and A1's does not because C1 is much further
above prompt critical (1.27 $ against 1.05 $). The further above prompt critical, the smaller
the share of the excess that a few pcm of worth error make, and the less the peak depends on
them. This is a reading, not a claim of agreement.

Note of 2026-12-30, after C1 on r = 8: this reading is not enough. On r = 8 the excess of C1 is
194.7 pcm, nearer to the published 198 pcm, and still the maximum is 428.6 %, 10.2 % below the
published one. The closeness on r = 4 was in part a coincidence: an excess 9 pcm too large,
together with a pulse that is lower than the reference's at equal excess (`neacrp-fine-mesh.md`,
section 5.3).

Note of 2026-12-31, after the time-step runs of C1 on r = 4 (TP5): the maximum of 474.6 % has
an error of the time scheme in it. With smaller windows it rises; the limit of a vanishing
window is 551 to 552 % at 0.253 s, 15.5 to 15.7 % above the published maximum
(`neacrp-time-step.md`). The "pulse that is lower than the reference's at equal excess" of the
note above may therefore be, in part or in whole, the work of the time scheme. This is an
inference: no comparison at equal excess was computed, and on r = 8 the time step was not
varied. The time error of A1 and B1 was not measured.

## 9. Provenance, and its one known flaw

Each record holds a SHA-256 of the source files (`versions.sources`). It was taken when the run
ended, not when it started. Three files changed while runs were going:
`garnet/th/adapters/moose_thm.py` at 15:15 and `garnet/th/participant.py` and
`garnet/th/runner.py` at 15:25 on 2026-12-25. Six records therefore name sources they did not
load, because they started before 15:15 and ended after 15:25: `tr_A2_r4_implicit_internal`,
`tr_A2_r4_implicit_rattle`, `steady_C2_r4_internal`, `steady_C2_r4_rattle`,
`tr_B2_r4_implicit_internal`, `tr_B1_r4_implicit_internal`. All six carry the checksum
`0924e2b44a023d93`, the same as the records of jobs that started after 15:25. Start times
follow from `finished` minus `wall_seconds` and agree with the log headers.

That none of the three files takes part in the numbers of an internal or Rattle run rests on
reading the changes, not on a measurement: the runner and the MOOSE adapter are not used by
those runs, and the change in `participant.py` added the backend's name to a checkpoint
fingerprint. `participant.py` holds the base class of both participants, so it is loaded by
every run. The measurement is the repetition from the final sources (below).

The old checksum covers only the 17 files it lists: `garnet/th/` (the coupling layer, 14
files), `garnet/benchmarks/neacrp.py`, `garnet/benchmarks/neacrp_coupled.py` and the data file
`garnet/benchmarks/data/neacrp_pwr.json`. Whether a record names sources it did not load can be
decided only for these files. The records written from the final sources also carry a checksum
over all 172 Python files of the package (`package`) and the start time (`started`).

Distinct checksums in `<results>` (30 records):

| Checksum | Records |
|---|---|
| `aa86598cdcf825bd` | `steady_A2_r2_internal`, `steady_A2_r4_internal`, `steady_A2_r4_rattle`, `tp33_A2_r2_implicit_20ms` |
| `6ea811644ac0e4c1` | `steady_A2_r2_genfoam` |
| `a77bec19c5bffdba` | `tp33_A2_r2_explicit_20ms`, `tp33_A2_r2_explicit_10ms` |
| `530b187ff211f601` | `steady_A2_r4_genfoam`, `steady_B2_r2_internal`, `steady_B2_r4_internal`, `steady_B2_r4_rattle`, `steady_C2_r2_internal`, `tp33_A2_r2_explicit_5ms`, `tp33_A2_r2_implicit_10ms`, `tp33_A2_r2_implicit_5ms` |
| `0924e2b44a023d93` | `steady_A2_r4_moose`, `steady_A2_r8_internal`, `steady_B2_r8_internal`, `steady_C2_r8_internal`, `tr_C2_r4_implicit_internal`, `tr_C1_r4_implicit_internal`, `steady_C2_r4_internal`, `steady_C2_r4_rattle`, `tr_A1_r4_implicit_internal`, `tr_A2_r4_implicit_genfoam`, `tr_A2_r4_implicit_internal`, `tr_A2_r4_implicit_moose`, `tr_A2_r4_implicit_rattle`, `tr_B1_r4_implicit_internal`, `tr_B2_r4_implicit_internal` |

The differences between the older checksums come from edits made between the jobs. With the
internal adapter, the A2 steady state on r = 2 and on r = 4 is the same to the digits shown in
every record that contains it, whichever checksum the record carries.

Repetition from the final sources (the copy `<workspace>/work/final/tree`, whose records carry
the package checksum `55785d029ef60bb9`; their checksum over the 17 listed files is
`13b0b78c784cefaa`), into `<workspace>/work/final/results2/`. From
`<workspace>/work/final/run_jobs.log`: 2 jobs from 19:15 to 19:22 (the A2 steady states on
r = 2 and r = 4; a first run of the same two at 19:01 wrote into another folder), 15 jobs from
19:25 to 23:42 on 2026-12-25, and 3 C2 steady states from 23:42 to 00:05 on 2026-12-26 (list
`<workspace>/work/final/jobs_c2.txt`); 0 failed.

Measured, with `python3 -I <workspace>/work/final/compare_records.py
<workspace>/work/final/results2 <workspace>/work/tp/results` at 00:05 on 2026-12-26: 20 records
bit-identical, 0 different, 163762 numbers compared, exit code 0. The only key that differs is
the new `started`. All six records whose checksum names sources they did not load are among the
20 (`tr_A2_r4_implicit_internal`, `tr_A2_r4_implicit_rattle`, `tr_B2_r4_implicit_internal`,
`tr_B1_r4_implicit_internal`, `steady_C2_r4_internal`, `steady_C2_r4_rattle`). For them, the
statement that the three files changed during the runs moved no number is now measured, no
longer read off the changes.

Not repeated: the three steady states on r = 8, C2's and C1's transients, and the five runs
with GeN-Foam or MOOSE. None of them is among the six. C1's and C2's transients ran from the
worktree before the final patch was applied to it (02:19 on 2026-12-26); they carry the older
checksum `0924e2b44a023d93`. A2's transient on r = 8 and the repeats ran from the final copy
(`13b0b78c784cefaa` over the 17 files, package `55785d029ef60bb9`); the worktree carries the
same package checksum since the patch.

What the comparison proves: the final sources reproduce the saved numbers bit for bit. What it
does not prove: it does not re-derive any saved number independently of the code; an error in
the code common to both runs would be in both.

Note of 2026-12-28: before the branch was first published, wording in comments and docstrings
that pointed to the place where the Rattle engine was developed was replaced, in
`garnet/th/channel.py`, `garnet/th/adapters/rattle.py`, `garnet/th/adapters/genfoam.py`,
`tests/verification/test_th_channel.py` and `tests/benchmarks/test_th_genfoam.py`; the first
three are among the 17 files. The replacement changes no line of code. The checksums in the
records are those of the files as they were when the runs were made, so the published sources do
not reproduce them. Computed with `_sources_digest` of `garnet/benchmarks/neacrp_coupled.py`,
the published sources give over the 17 files `c9289a71d60474e9` at the first commit of the
branch (package `c486c8d34a7935c0`, 172 files) and `aae5e5a421a13782` at its tip (package
`7a993b95f2ba2d37`, 172 files; the tip also holds the later changes listed in
`neacrp-fine-mesh.md`, section 1), against the recorded `13b0b78c784cefaa` (package
`55785d029ef60bb9`). The licence notice of the data file,
`garnet/benchmarks/data/neacrp_pwr.LICENSE.txt`, was extended at the same time; it is in neither
checksum.

## 10. Not done, not determined

- The reference documents of the benchmark (the specification NEACRP-L-335 and the results
  report NEA/NSC/DOC(93)25) were not opened first-hand. The reference values in `REFERENCES` of
  `garnet/benchmarks/neacrp.py` come second-hand: the reference solution as tabulated in a 2022
  response to an NRC request for additional information (Table A-1), and the peaking factors
  from the NODAL3 paper above; see the comments there. Note of 2026-12-31: the specification
  has since been read and compared with the data file (`neacrp-neutronics.md`, section 1.5);
  the results report has not. One open point for the thermal side is recorded there: the
  specification gives the fuel density without dishing and a dishing of 1.248 %, and the data
  file uses the density without dishing. Second note of 2026-12-31: the results report has
  now been read too, on a scan and by two readers independently (Tables 3.1 and 3.2 and the
  reference rows of Tables 5.1 to 5.11). It prints every value of `REFERENCES` with the same
  digits, and the source strings there now name it. Two rows are the report's own rounding
  (its Tables 5.4 and 5.5): Table 3.1 gives the rod worth as 821.8, 89.5, 831.0, 99.1, 958.0
  and 78.1 pcm for A1, A2, B1, B2, C1 and C2, and Table 3.2 gives the time of the maximum as
  0.517 s for B1 and 0.268 s for C1. The stored values, and with them every difference quoted
  in this record, are unchanged. The report says of its reference that no spatially and
  temporally converged solution was attempted, and its Tables 4.1 to 4.3 show how far its
  maxima move with mesh and time step (`neacrp-time-step.md`, section 6;
  `neacrp-neutronics.md`, the note below the table of published values).
  Note of 2027-01-01: since this date `REFERENCES` holds the report's digits of Table 3.1 for the
  rod worth (821.8, 89.5, 831.0, 99.1, 958.0, 78.1 pcm) and of Table 3.2 for the time of the
  maximum of B1 and C1 (0.517 and 0.268 s). The differences quoted in this record were written
  with the rounded values; no verdict changes.
  Second note of 2027-01-01: what the choice of the fuel density changes was measured for case
  B1 on r = 4 with the mean power (criteria TP7, `neacrp-fuel-density.md`): with the dishing
  taken off, the maximum is 1.00 % of its value lower. The runs of this record use the density
  without dishing.
- The reference code's mesh (and so which rod its centre temperature is of) was not determined.
  Note of 2026-12-31: the results report gives the mesh of the reference solution: PANTHER
  with 4 radial nodes per assembly and 16 axial layers (Tables 3.1 and 3.2). Of the centre
  temperature its tables say no more than "maximum fuel centerline temperature".
- The benchmark's definition of the rod worth was not determined (section 6).
- Never run: B2 transient on r = 8; the zero-power cases on r = 8; C1 and C2 transients on any
  mesh other than r = 4; the r = 2 transients of A2 and B2 to 5 s exist only as diagnosis runs
  (`<workspace>/work/diag-worth/out/`), not as benchmark jobs. Note of 2026-12-28: the B2
  transient and the zero-power cases on r = 8 were started on that day for the criteria TP4;
  all four have ended (the last, C1, on 2026-12-30), and `neacrp-fine-mesh.md` is their record.
- C2's steady state is physically A2's, computed on the half core (86 channels against 47). The
  two records agree: on r = 4 the critical boron differs by 6e-9 ppm, the Doppler temperature by
  2e-9 K, the highest centre temperature by 4e-8 K, the nodal peaking by 5e-11, k by 3e-14; the
  outlet temperature agrees to 2e-13 K, and the energy balance is at rounding level in both
  (-3.4e-16 and 0); on r = 2 all edits agree to the digits of section 2. Both took 14
  iterations. On r = 8 the two records agree to the same rounding level (section 4). The C2
  transient (section 5) is the only run in which the half core ejects a rod that breaks the
  quarter symmetry.
- The Rattle adapter was run on A2 (steady and transient) and on the steady states of B2 and C2
  on r = 4, not on the zero-power cases or on the B2 and C2 transients. The MOOSE and GeN-Foam
  adapters were run on case A2 only, and only on r = 4 (GeN-Foam also on r = 2 for the steady
  state).
- No criterion is set on the full-power rod worth or on the zero-power power peaks.
