# NEACRP rod ejection on the mesh r = 8 (TP4)

Record begun 2026-12-28 at about 18:45, when the first of the four runs had ended. The criteria
TP4 are in `docs/th_coupling.md`, section 8; they and a forecast were written there on
2026-12-28 before the runs started. Case B2 has run: its six rows are met, and the range that
was expected for its centre temperature was missed by 0.05 K (section 3). Case B1 has run: its
four rows with an allowed value are met, and its maximum came 0.015 s before the earliest time
of the forecast (sections 4.1 and 5.1). Case A1 has run: its four rows with an allowed value are
met, and its maximum and the time of it lie inside the forecast (sections 4.2 and 5.2). Case C1
has run: its four rows with an allowed value are met, and its maximum and the time of it lie
inside the forecast; but the maximum is now 10.2 % below the published one, where it had been
0.6 % below on r = 4 (sections 4.3 and 5.3).

All four runs have ended.

Times are local times of the work log (the dated log of the runs, kept with the raw results
outside the repository). The `started` and `finished` fields of the records are in UTC, one hour
behind them. `<workspace>` is the workspace folder as the Python container sees it. Raw results
and logs are not tracked in the repository. The file `result-records-tp4.sha256` beside this
record holds the SHA-256 of the result files of the runs of TP4, with paths relative to
`<workspace>/work/`; the records on r = 4 and the steady states that this record compares with
are in `result-records.sha256`.

## 1. What was run

Four transients on the mesh r = 8, nz = 57, with one thermal channel per assembly, the internal
thermal solver and the implicit scheme, in the windows of their runs on r = 4:
`tr_B2_r8_implicit_internal`, `tr_A1_r8_implicit_internal`, `tr_B1_r8_implicit_internal` and
`tr_C1_r8_implicit_internal`. The command of the first:

```
python -m garnet.benchmarks.neacrp_coupled transient B2 --adapter internal --refine 8 --nz 57 --scheme implicit
```

Note of 2026-12-31: since the commit of 2026-12-31 the default of `--power-rule` is `mean`. The
four runs used `end`, the default then; add `--power-rule end` to repeat them.

They were started together at 01:03 on 2026-12-28, side by side, one thread each, from the
final copy of the sources of `neacrp-coupled.md`, section 9, which also ran A2 on r = 8. The
record of B2 carries that copy's checksums (13b0b78c784cefaa over the 17 files, package
55785d029ef60bb9, 172 files). Of the 17 files, four differ between that copy and this
branch: `garnet/benchmarks/neacrp_coupled.py` (the table of TP4 in the `report` command, for
which the tuples of the TP3 rows moved to module level, and a paragraph of the module docstring
on that command), and the module docstrings of `garnet/th/channel.py` (how it names the engine's
specification), `garnet/th/adapters/rattle.py` (how it names the engine's specification and
folder, and the spacing of the cladding nodes, now stated as equal in radius) and
`garnet/th/adapters/genfoam.py` (how it names the earlier GeN-Foam case). None of the
differences is in code that computes a run (read from the `diff` of the two trees on
2026-12-28).

## 2. Criteria

Printed by `python -m garnet.benchmarks.neacrp_coupled report` of this branch on the folder of
the 35 records (the 31 of `neacrp-coupled.md` and the four of this record) at about 12:02 on 2026-12-30.
The rows of TP2 and TP3 are unchanged: 40 met, 3 not met, 3 without criterion.

| Id | Subject | Measured | Allowed | Result |
|---|---|---|---|---|
| TP4-1 | B2, r=8, maximum power | 106.5 (+0.225) | 1 % of rated (ref 106.3 %) | pass |
| TP4-1 | B2, r=8, time of max | 0.1 (-0.02) | 0.03 s (ref 0.12) | pass |
| TP4-1 | B2, r=8, power at 5 s | 104.1 (+0.259) | 0.5 % of rated (ref 103.8 %) | pass |
| TP4-1 | B2, r=8, Doppler at 5 s | 551.2 (-0.847) | 5 K (ref 552.0) | pass |
| TP4-1 | B2, r=8, outlet at 5 s | 325.3 (+0.602) | 1 K (ref 324.7) | pass |
| TP4-2 | B2, r=8, max centre at 5 s | 1571.78 (-16.32); outside the expectation | 25 K (ref 1588.1); expected 1571.8 to 1572.2 C before the run | pass |
| TP4-3 | A1, r=8, power at 5 s | 20.11 (+0.513) | 2 % of rated (ref 19.6 %) | pass |
| TP4-3 | A1, r=8, Doppler at 5 s | 325.4 (+1.11) | 10 K (ref 324.3) | pass |
| TP4-3 | B1, r=8, power at 5 s | 33.35 (+1.35) | 2 % of rated (ref 32.0 %) | pass |
| TP4-3 | B1, r=8, Doppler at 5 s | 353.1 (+3.17) | 10 K (ref 349.9) | pass |
| TP4-3 | C1, r=8, power at 5 s | 15.29 (+0.688) | 2 % of rated (ref 14.6 %) | pass |
| TP4-3 | C1, r=8, Doppler at 5 s | 317.3 (+1.43) | 10 K (ref 315.9) | pass |
| TP4-4 | A1, r=8, rod worth | 813.39 pcm (-0.18) | 1 pcm (uncoupled 813.57 pcm) | pass |
| TP4-4 | B1, r=8, rod worth | 829.33 pcm (+0.06) | 1 pcm (uncoupled 829.27 pcm) | pass |
| TP4-4 | C1, r=8, rod worth | 954.67 pcm (+0.17) | 1 pcm (uncoupled 954.5 pcm) | pass |
| TP4-5 | A1, r=8, maximum power against r=4 | 106.8 % (+33.2) | above 73.64 % (r=4) | pass |
| TP4-5 | B1, r=8, maximum power against r=4 | 259.6 % (-42.4) | below 301.97 % (r=4) | pass |
| TP4-5 | C1, r=8, maximum power against r=4 | 428.6 % (-45.9) | below 474.56 % (r=4) | pass |
| TP4-6 | A1, r=8, maximum power and its time | 106.8 % at 0.575 s; power inside the forecast, time inside the forecast | no criterion (published 117.9 % at 0.56 s; forecast 104 to 121 % at 0.5 to 0.59 s) | reported |
| TP4-6 | B1, r=8, maximum power and its time | 259.6 % at 0.495 s; power inside the forecast, time outside the forecast | no criterion (published 244.1 % at 0.52 s; forecast 242 to 271 % at 0.51 to 0.54 s) | reported |
| TP4-6 | C1, r=8, maximum power and its time | 428.6 % at 0.255 s; power inside the forecast, time inside the forecast | no criterion (published 477.3 % at 0.27 s; forecast 417 to 445 % at 0.255 to 0.28 s) | reported |

Note of 2027-01-01: since this date `REFERENCES` holds the report's digits of Table 3.1 (rod worth)
and Table 3.2 (time of the maximum: 0.517 s for B1, 0.268 s for C1). This record was written
with the rounded values; no verdict changes. `report` now prints 0.517 and 0.268 s as the
published times in the TP4-6 rows of B1 and C1.

## 3. Case B2

Measured (`<workspace>/work/final/results_r8/tr_B2_r8_implicit_internal.json`, 01:02:58 to
18:36:31 on 2026-12-28):

- **TP4-1 is met** in its five rows: see the table of section 2 and the one below.
- **TP4-2 is met.** Highest centre temperature at 5 s 1571.784 °C, 16.32 K below 1588.1 °C
  (25 K allowed).
- **The range expected for it was missed.** The range written before the run was 1571.8 to
  1572.2 °C. Its lower end is the steady value on r = 8 plus the rise on r = 4,
  1559.723 + 12.114 = 1571.837 °C; the result lies 0.053 K below it, and the report
  marks the row "outside the expectation". The range took the rise to be that of r = 4 or up to
  3 % larger, as in A2, where it grew with the mesh (20.024 K on r = 4, 20.637 K on r = 8,
  +3.1 %). In B2 it shrank: 12.060 K on r = 8 against 12.114 K on r = 4 (-0.44 %).
- Steady state of the run: centre 1559.723 °C and critical boron 1193.0502 ppm, bit for bit
  those of the stand-alone steady run on r = 8 (`steady_B2_r8_internal`).
- Against r = 4 at 5 s: +11.509 K, of which +11.562 K in the steady state and -0.053 K in
  the rise.
- Other quantities:

  | Quantity | r = 8 | r = 4 | Published |
  |---|---|---|---|
  | Maximum power | 106.525 % | 106.586 % | 106.3 % |
  | Time of the maximum | 0.10 s | 0.10 s | 0.12 s |
  | Power at 5 s | 104.059 % | 104.094 % | 103.8 % |
  | Doppler at 5 s | 551.153 °C | 551.084 °C | 552.0 °C |
  | Outlet at 5 s | 325.302 °C | 325.312 °C | 324.7 °C |
  | Highest centre at 5 s | 1571.784 °C | 1560.275 °C | 1588.1 °C |
  | Frozen-field rod worth | 36.44 pcm | 36.85 pcm | 99 pcm |
  | Hottest-cell factor at 0 s / 5 s | 2.09231 / 2.02548 | 2.07834 / 2.01145 | |

  Largest relative difference of the power between the two meshes over the 140 windows:
  5.7e-04. For the rod worth and its published value see `neacrp-coupled.md`, section 6: the
  frozen-field worth is not the quantity that the benchmark tabulates.
- 63213 s; 140 windows, 293 passes (2 or 3 a window), none unconverged; 383.5 s a window
  on average, 183.2 s a neutronics pass, 744 s for the steady state and 1686 s for the rod
  worth. The machine was shared with the three other runs and with other work, so these times
  say little about the cost of the mesh: A2 on r = 8 took 34378 s.

What the run shows about TP3-8. `neacrp-coupled.md`, section 5, puts the larger part of the
shortfall of TP3-8 on r = 4 down to the radial mesh of the neutronics in the steady state. B2 is
the second test of that, after A2 (TP3-8b). The centre temperature at 5 s moves from 27.8 K
below the published value on r = 4 to 16.3 K below on r = 8, and the move is in the steady
state: the rise changes by -0.05 K. TP3-8 stays failed on the mesh it was written for.

Inferred, not measured:

- The rise goes with the frozen-field worth of the ejected rod, which grows with the mesh in
  A2 (51.30 pcm on r = 4, 52.88 pcm on r = 8, +3.1 %) and shrinks in B2 (36.85 and 36.44 pcm,
  -1.1 %; the power at 5 s rises by 4.059 % of rated on r = 8 and by 4.094 % on r = 4). B2's
  worths on r = 2 and r = 4 (37.48 and 36.85 pcm) were in `neacrp-coupled.md`, section 6, when
  the range was written: the direction could have been read there. Two cases do not establish
  the relation.
- The value at the mesh limit. With the rise continued from its change between r = 4 and r = 8
  at ratio 2 or 4 (12.007 or 12.043 K) and the steady band of `neacrp-coupled.md`, section 5
  (1563.6 to 1570.7 °C), one channel per assembly gives 1575.6 to 1582.7 °C at 5 s,
  5.4 to 12.5 K below 1588.1 °C. The band of that section (1575.7 to 1582.8 °C) moves down
  by 0.1 K.

## 4. Cases A1, B1 and C1

Last change: 2026-12-30 at about 12:04. The criteria and the forecast were written before the runs
(`docs/th_coupling.md`, section 8).

### 4.1 Case B1

Measured (`<workspace>/work/final/results_r8/tr_B1_r8_implicit_internal.json`, finished 07:46:18
on 2026-12-29): its four rows with an allowed value are met.

| Quantity | r = 8 | r = 4 | Published | Row |
|---|---|---|---|---|
| Maximum power | 259.578 % | 301.968 % | 244.1 % | TP4-5, TP4-6 |
| Time of the maximum | 0.495 s | 0.465 s | 0.52 s | TP4-6 |
| Power at 5 s | 33.352 % | 33.675 % | 32.0 % | TP4-3 |
| Doppler at 5 s | 353.072 °C | 354.155 °C | 349.9 °C | TP4-3 |
| Outlet at 5 s | 298.308 °C | 298.491 °C | | |
| Highest centre at 5 s | 573.174 °C | 574.981 °C | | |
| Rod worth, computed in the run | 829.33 pcm | 837.33 pcm | | TP4-4 |
| Rod worth less the delayed fraction | 69.33 pcm | 77.33 pcm | | |
| Critical boron, steady state | 1253.5005 ppm | 1263.8773 ppm | | |
| Hottest-cell factor at 0 s / 5 s | 1.92740 / 2.13415 | 1.91866 / 2.11363 | | |

- **Forecast of TP4-6** (written before the run: 242 to 271 % at 0.51 to 0.54 s): the maximum is
  inside the forecast, its time is 0.015 s below the forecast. No criterion.
- Against the published values: maximum +15.5 % of rated (+6.3 % of the published
  maximum; r = 4: +23.7 %), time -0.025 s, power at 5 s +1.35 % of rated,
  Doppler +3.17 K.
- Rod worth against the uncoupled model on the same mesh (829.27 pcm): +0.061 pcm.
- 110598 s; 280 windows, 579 passes (1 to 3 a window), none unconverged;
  389 s a window on average, on a machine shared with the other runs.

### 4.2 Case A1

Measured (`<workspace>/work/final/results_r8/tr_A1_r8_implicit_internal.json`, finished 11:11:50
on 2026-12-29): its four rows with an allowed value are met.

| Quantity | r = 8 | r = 4 | Published | Row |
|---|---|---|---|---|
| Maximum power | 106.799 % | 73.639 % | 117.9 % | TP4-5, TP4-6 |
| Time of the maximum | 0.575 s | 0.685 s | 0.56 s | TP4-6 |
| Power at 5 s | 20.113 % | 19.747 % | 19.6 % | TP4-3 |
| Doppler at 5 s | 325.414 °C | 324.011 °C | 324.3 °C | TP4-3 |
| Outlet at 5 s | 293.374 °C | 293.125 °C | | |
| Highest centre at 5 s | 684.663 °C | 665.348 °C | | |
| Rod worth, computed in the run | 813.39 pcm | 796.46 pcm | | TP4-4 |
| Rod worth less the delayed fraction | 53.39 pcm | 36.46 pcm | | |
| Critical boron, steady state | 563.9628 ppm | 572.2415 ppm | | |
| Hottest-cell factor at 0 s / 5 s | 2.87097 / 4.83186 | 2.84887 / 4.79497 | | |

- **Forecast of TP4-6** (written before the run: 104 to 121 % at 0.5 to 0.59 s): the maximum is
  inside the forecast, its time is inside the forecast. No criterion.
- Against the published values: maximum -11.1 % of rated (-9.4 % of the published
  maximum; r = 4: -37.5 %), time +0.015 s, power at 5 s +0.51 % of rated,
  Doppler +1.11 K.
- Rod worth against the uncoupled model on the same mesh (813.57 pcm): -0.185 pcm.
- 122930 s; 280 windows, 604 passes (1 to 3 a window), none unconverged;
  432 s a window on average, on a machine shared with the other runs.

### 4.3 Case C1

Measured (`<workspace>/work/final/results_r8/tr_C1_r8_implicit_internal.json`, finished 12:00:20
on 2026-12-30): its four rows with an allowed value are met.

| Quantity | r = 8 | r = 4 | Published | Row |
|---|---|---|---|---|
| Maximum power | 428.616 % | 474.560 % | 477.3 % | TP4-5, TP4-6 |
| Time of the maximum | 0.255 s | 0.245 s | 0.27 s | TP4-6 |
| Power at 5 s | 15.288 % | 15.371 % | 14.6 % | TP4-3 |
| Doppler at 5 s | 317.330 °C | 317.649 °C | 315.9 °C | TP4-3 |
| Outlet at 5 s | 291.857 °C | 291.911 °C | | |
| Highest centre at 5 s | 696.976 °C | 706.744 °C | | |
| Rod worth, computed in the run | 954.67 pcm | 967.36 pcm | | TP4-4 |
| Rod worth less the delayed fraction | 194.67 pcm | 207.36 pcm | | |
| Critical boron, steady state | 1133.9019 ppm | 1145.1202 ppm | | |
| Hottest-cell factor at 0 s / 5 s | 2.18416 / 6.04312 | 2.18043 / 6.10209 | | |

- **Forecast of TP4-6** (written before the run: 417 to 445 % at 0.255 to 0.28 s): the maximum is
  inside the forecast, its time is inside the forecast. No criterion.
- Against the published values: maximum -48.7 % of rated (-10.2 % of the published
  maximum; r = 4: -0.6 %), time -0.015 s, power at 5 s +0.69 % of rated,
  Doppler +1.43 K.
- Rod worth against the uncoupled model on the same mesh (954.5 pcm): +0.173 pcm.
- 212239 s; 280 windows, 573 passes (1 to 4 a window), none unconverged;
  745 s a window on average, on a machine shared with the other runs.

## 5. What the zero-power cases show

### 5.1 Case B1

- **The maximum follows the margin in the expected direction (TP4-5).** The margin, the rod worth
  less the delayed fraction, falls by 10.3 % from r = 4 to r = 8, and the maximum by 14.0 %: it goes
  with the power 1.39 of the margin, where the forecast had taken 1 to 2.
- **Why the time of the maximum was missed.** The early end of the forecast (0.51 s) scaled the
  time after the ejection with the inverse of the margin, which gives 0.507 s; the result is
  0.495 s. Between 0.20 and 0.30 s, before the feedback, the power grows at 35.94 per second on
  r = 4 and at 32.97 on r = 8: 8.3 % less, not 10.3 %. The delayed neutrons make the difference.
  In the inhour equation with the six groups of the benchmark they add 10.0 pcm (r = 4) and 10.8
  pcm (r = 8) to the margin; with the prompt generation time fitted on r = 4 (2.43e-5 s) the
  equation gives 32.99 per second on r = 8. Scaled with this growth rate the time is 0.498 s,
  within one window (0.005 s) of the result. This was worked out after the run: it explains the
  miss and does not repair the forecast. The forecasts of A1 and C1 were made in the same way
  and stay as they were written.
- **What the mesh does not explain.** On r = 8 the margin (69.33 pcm) is a little smaller than the
  published one (71.0 pcm), and still the maximum is 15.5 % of rated higher and 0.025 s earlier
  than published. The rest of the difference from the published pulse is therefore not in the rod
  worth as this record measures it. Its cause was not determined.

### 5.2 Case A1

- **The maximum follows the margin (TP4-5).** From r = 4 to r = 8 the margin grows by 46.4 % and
  the maximum by 45.0 %: it goes with the power 0.98 of the margin (forecast: 0.9 to 1.3). The
  maximum was 37.5 % below the published one on r = 4 and is 9.4 % below on r = 8.
- **The time agrees with the reading of 5.1.** Between 0.20 and 0.30 s the power grows at 20.89
  per second on r = 4 and at 26.12 on r = 8: 25 % more where the margin is 46 % more. The
  delayed neutrons add 16.7 pcm (r = 4) and 13.5 pcm (r = 8) to it; the inhour equation, fitted
  on r = 4 as in 5.1, gives 26.28 per second on r = 8. Scaled with the growth rate the time of
  the maximum is 0.568 s; the result is 0.575 s.

### 5.3 Case C1

- **The maximum follows the margin (TP4-5).** From r = 4 to r = 8 the margin falls by 6.1 % and
  the maximum by 9.7 %: it goes with the power 1.61 of the margin (forecast: 1 to 2).
- **The maximum moves away from the published one.** On r = 4 it was 0.6 % below, on r = 8 it is
  10.2 % below, although the margin is now nearer to the published one (198 pcm): 207.4 pcm on
  r = 4, 194.7 pcm on r = 8. The close agreement on r = 4 was therefore in part a coincidence,
  as the specification had said before the run for the case that the forecast holds. In A1 and
  B1 the finer mesh brings the maximum nearer to the published one.
- **The time lies at the early end of the forecast.** Between 0.13 and 0.19 s the power grows at
  90.08 per second on r = 4 and at 84.41 on r = 8. The delayed neutrons add only 4.1 and 4.4 pcm
  to margins of this size, so the growth rate falls nearly as the margin does. The inhour
  equation, fitted on r = 4 as in 5.1, gives 84.78 per second on r = 8, and the time scaled with
  the growth rate is 0.255 s, which is the result.
- **The time step is not negligible in this case (calculated, not tested).** The power grows by
  a factor of 1.5 in one step of 5 ms. For growth at a constant rate, BDF2 with this step shows
  84.4 per second where the exact solution has 80.7: 4.6 % too fast (A1 0.5 %, B1 0.8 %). Scaled
  with the exact rate the maximum would come at about 0.262 s. What a smaller step does to its
  height was not tested; the time-step check in `neacrp-neutronics.md` was made for A1 with
  frozen feedback. Note of 2026-12-31: it has since been tested on r = 4 (TP5,
  `neacrp-time-step.md`). There the maximum with these windows lies about 14 % below the limit
  of a vanishing window, and it comes 7 ms early. The larger error is not that of the
  neutronics step but that of the thermal step, which receives the power at the window's end.
  On r = 8 the time step was not varied.

### 5.4 Inferred from the three cases, not measured

- On r = 8 all three margins are still smaller than the published ones: 53.39 against 62 pcm
  (A1), 69.33 against 71.0 pcm (B1), 194.67 against 198 pcm (C1). Carried on to the published
  margins with the powers above, the maxima would be 124 % (A1), 268 % (B1) and 441 % (C1),
  against 117.9, 244.1 and 477.3 % published: 5 % and 10 % higher in A1 and B1, 8 % lower in C1.
  The differences that remain have no common sign, so an error of the rod worth alone does not
  explain them. This is an extrapolation from two meshes; the time step was not varied, and how
  the reference defines its rod worth was not determined (`neacrp-coupled.md`, section 10).
- Note of 2026-12-31: the time step has since been varied for C1 on r = 4 (TP5,
  `neacrp-time-step.md`). The three maxima above hold the time error of their runs, which in C1
  on r = 4 lowers the maximum by about 14 %. An error of that size on r = 8 would turn C1's
  "8 % lower" into "higher", so the statement that the differences have no common sign does
  not stand as it was written. Whether they have a common sign is not determined: the time
  error on r = 8 and that of A1 and B1 were not measured.
- Note of 2026-12-31, after the runs of TP6: on r = 4 the end power lowers the maximum of A1 and
  B1 at these windows by 3.0 % and 5.3 % of the value with the mean power
  (`neacrp-mean-power.md`). The limits of a vanishing window of A1 and B1, and any run on r = 8
  with the mean power, are still missing.

## 6. Not done, not determined

- The points of `neacrp-coupled.md`, section 10, hold here as well: the published values are
  second-hand, and which rod the reference's centre temperature belongs to was not determined.
- The runs on r = 8 were made with the internal solver only; no other adapter was run on this
  mesh. Each case was run once to its end.
- C1 was started a second time, from the same copy of the sources, on another processor (Intel
  Core Ultra 7 265KF), as a cross-check. That run was stopped on 2026-12-30 at 0.885 s, after
  177 of 280 windows, because the run recorded here was complete, so there is no second result.
  In all 177 windows the power, the number of passes and the Doppler, centre and outlet
  temperatures agree with the run recorded here in every digit that the log prints (maximum
  428.616 % at 0.255 s in both).
- No run of a zero-power case with feedback was made with a smaller time step (section 5.3).
  Note of 2026-12-31: six such runs of C1 on r = 4 have since been made (`neacrp-time-step.md`);
  none on r = 8.
- No run with 2 x 2 thermal channels per assembly was made on r = 8.
