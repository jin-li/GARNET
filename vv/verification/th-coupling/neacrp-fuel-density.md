# NEACRP, the fuel density of case B1 (TP7)

Record begun 2027-01-01 at 01:18, when the run had ended. The criteria TP7 are in
`docs/th_coupling.md`, section 8; they and a forecast were written there on 2026-12-31 before
the run on r = 4 started. The three rows with an allowed value are met. Every size of TP7-4
lies inside the range forecast for it. The forecast of the cost was missed: the run took 1.58 h
where 2.4 to 3.2 h were expected.

The specification gives the UO2 density without dishing, 10412 kg/m³, and a pellet dishing of
1.248 %. The data file has 10412 kg/m³. With the dishing taken off the density is 10282 kg/m³,
1.25 % less (`neacrp-neutronics.md`, section 1.5). The density enters the model only through
the heat capacity of the fuel per volume. This record measures what the choice between the two
values changes in case B1. It does not decide which value is right, and the data file is
unchanged.

What the run shows:

- With 10282 kg/m³ the maximum of B1 on r = 4 is 316.04 % of rated power where the run with
  10412 kg/m³ has 319.23 %: 1.00 % of its value lower, and 0.28 ms earlier.
- At 5 s the power is 0.26 % of its value lower, the Doppler temperature 0.13 K, the highest
  fuel centre temperature 0.51 K and the outlet temperature 0.03 K lower.
- The steady state and the static rod worth are equal in every digit.
- The choice does not explain the distance from the published values. The maximum is 29.5 %
  above the published 244.1 % with 10282 kg/m³ and 30.8 % above it with 10412 kg/m³.
- A pair of runs on r = 2 gives the same relative changes (maximum 1.00 % lower).

Times are local times of the work log (the dated log of the runs, kept with the raw results
outside the repository). The `started` and `finished` fields of the records are in UTC, one hour
behind them. Raw results and logs are not tracked in the repository. The file
`result-records-tp7.sha256` beside this record holds the SHA-256 of the three result files of
this test and of their three provenance files, with paths relative to the work folder of the
runs; it verifies with `sha256sum -c result-records-tp7.sha256` run in that folder (checked at
01:17 on 2027-01-01: all 6 match). The run with 10412 kg/m³ on r = 4 is the TP6 run of B1 with
the internal solver; its checksum is in `result-records-tp6.sha256`.

## 1. What was run

Case B1 with the internal solver, nz = 57, one channel per assembly, implicit windows of
KOMODO's widths (5 ms up to 1 s and 50 ms after it), the mean power, from 0 to 5 s:

```bash
python -m garnet.benchmarks.neacrp_coupled transient B1 --adapter internal --refine 4 --nz 57 \
    --scheme implicit --power-rule mean --out ...
```

| Run | Mesh | Fuel density, kg/m³ | Start | End | Hours |
|---|---|---|---|---|---|
| TP6 run of B1 (`neacrp-mean-power.md`) | r = 4 | 10412 | 2026-12-31 10:22 | 16:26 | 6.06 |
| main run of this test | r = 4 | 10282 | 2026-12-31 23:39 | 2027-01-01 01:14 | 1.58 |
| forecast pair | r = 2 | 10412 | 2026-12-31 21:49 | 22:05 | 0.26 |
| forecast pair | r = 2 | 10282 | 2026-12-31 21:49 | 22:04 | 0.25 |

All four runs were made from the sources of commit a16b9fc, the commit of the TP6 runs. For the
runs with 10282 kg/m³ one number of one file was changed:
`thermal.komodo_source.constants.fuel_density.value` of `garnet/benchmarks/data/neacrp_pwr.json`
is 10282.0 instead of 10412.0. Each record lists a digest of 17 source files. Between the two
records of a pair, the digest of this data file differs and the other 16 are equal. The options
stored in the two records of a pair are equal, and so are the 280 window ends.

The processor is an Intel Core Ultra 7 265KF; each run had one thread on a core of its own. The
TP6 run shared the eight fast cores with seven other runs (runs of TP6 and, until 12:46, the
last runs of TP5; `neacrp-mean-power.md`, section 1). The main run was the only run on the
processor; scoring jobs and tests of this work ran on other cores during its first 23 minutes. The
two runs of the pair on r = 2 ran side by side while two runs of TP6 were on other cores.

## 2. Criteria

| Id | Statement | Measured | Allowed | Verdict |
|---|---|---|---|---|
| TP7-1 | Steady state against the TP6 run: critical boron; static rod worth computed in the run | 0 ppm; 0 pcm (no digit differs) | 0.001 ppm; 0.01 pcm | met |
| TP7-2 | Every window converges | 280 of 280 windows converged | all windows converged | met |
| TP7-3 | The maximum power lies below that of the TP6 run (319.23 %) | 316.04 % | the direction | met |
| TP7-4 | Maximum and its time, energy released by 5 s, power and temperatures at 5 s: the changes next to the forecast | section 4 | no criterion | reported |

## 3. Results

### 3.1 Steady state and rod worth

| Quantity | 10412 kg/m³ | 10282 kg/m³ |
|---|---|---|
| critical boron, ppm | 1263.877305 | 1263.877305 |
| k of the steady state | 1.000000003109 | 1.000000003109 |
| k with the rod in | 1.000000000791 | 1.000000000791 |
| k with the rod out | 1.008443982716 | 1.008443982716 |
| static rod worth, pcm | 837.327810 | 837.327810 |

A heat capacity does not enter a steady state, and the records agree in every digit printed
here.

### 3.2 The transient

The maximum is the vertex of a parabola through the logarithm of the power at the three window
ends around the highest one, as in the other records.

| Quantity | 10412 kg/m³ | 10282 kg/m³ | Change |
|---|---|---|---|
| maximum, % of rated power | 319.2288 | 316.0350 | -3.194, -1.0005 % of the value |
| time of the maximum, s | 0.46293 | 0.46265 | -0.28 ms |
| highest window end, % of rated power | 318.8776 | 315.5898 | -3.288, -1.031 % of the value |
| its time, s | 0.465 | 0.465 | none |
| energy released by 5 s, full-power seconds | 2.027665 | 2.014474 | -0.651 % of the value |
| power at 5 s, % of rated power | 33.6595 | 33.5726 | -0.0869, -0.258 % of the value |
| Doppler temperature at 5 s, °C | 354.2331 | 354.0981 | -0.135 K |
| highest fuel centre temperature at 5 s, °C | 575.4425 | 574.9324 | -0.510 K |
| outlet temperature at 5 s, °C | 298.5042 | 298.4778 | -0.026 K |
| windows; passes; unconverged windows | 280; 542; 0 | 280; 543; 0 | one pass more |

The one further pass is in the window that ends at 0.260 s, which took one pass with
10412 kg/m³ and two with 10282 kg/m³. The largest residuals left at a window end are 0.0098 K
in the fuel temperature (allowed 0.01 K), 1.9e-4 K in the coolant temperature (allowed 0.001 K)
and 3.8e-4 kg/m³ in the coolant density (allowed 0.01 kg/m³); with 10412 kg/m³ they are
0.0099 K, 2.0e-4 K and 3.9e-4 kg/m³.

### 3.3 The course of the difference

The power of the run with 10282 kg/m³, relative to that of the run with 10412 kg/m³ at the same
window end:

| Time, s | 0.2 | 0.3 | 0.4 | 0.45 | 0.5 | 0.6 | 0.8 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| difference, % of the value | -0.0001 | -0.012 | -0.23 | -0.81 | -1.35 | -1.07 | -0.96 | -0.90 | -0.65 | -0.47 | -0.26 |

The two runs differ by more than 1e-6 of the power from 0.195 s on, by more than 1e-4 from
0.295 s on and by more than 1e-3 from 0.375 s on. The difference is largest at 0.510 s, on the
falling side of the pulse: 203.03 % against 205.85 %, 1.37 % of the value. The power with
10282 kg/m³ is the lower one at every window end after the first, where the two stored values
are equal.

The temperatures with 10282 kg/m³ are the lower ones at 5 s. The largest differences at a window
end are 0.136 K in the Doppler temperature (at 4.65 s), 0.510 K in the highest centre
temperature (at 5 s) and 0.028 K in the outlet temperature (at 3.70 s). All three temperatures
are still rising at 5 s in both runs.

### 3.4 Against the published values

The published values are those of the results report of 1993 (NEA/NSC/DOC(93)25), as in
`REFERENCES` of `garnet/benchmarks/neacrp.py`.

| Quantity | Published | 10412 kg/m³ | 10282 kg/m³ | Part of the distance removed |
|---|---|---|---|---|
| maximum, % of rated power | 244.1 | 319.23 (+30.8 %) | 316.04 (+29.5 %) | 4.3 % |
| time of the maximum, s | 0.517 | 0.4629 (-54.1 ms) | 0.4626 (-54.4 ms) | none, 0.3 ms further away |
| power at 5 s, % of rated power | 32.0 | 33.660 (+1.660) | 33.573 (+1.573) | 5.2 % |
| Doppler temperature at 5 s, °C | 349.9 | 354.23 (+4.33 K) | 354.10 (+4.20 K) | 3.1 % |
| highest fuel centre temperature at 5 s, °C | 559.8 | 575.44 (+15.64 K) | 574.93 (+15.13 K) | 3.3 % |
| outlet temperature at 5 s, °C | 297.6 | 298.50 (+0.90 K) | 298.48 (+0.88 K) | 2.9 % |

With the lower density each value except the time of the maximum moves towards the published
one, by 3 to 5 % of its distance from it. The static rod worth of this mesh, 837.33 pcm against
the published 831.0 pcm, does not depend on the density.

### 3.5 The pair on r = 2

| Quantity | 10412 kg/m³ | 10282 kg/m³ | Change on r = 2 | Change on r = 4 |
|---|---|---|---|---|
| critical boron, ppm | 1285.491431 | 1285.491431 | none | none |
| static rod worth, pcm | 846.995873 | 846.995873 | none | none |
| maximum, % of rated power | 380.2488 | 376.4400 | -1.0017 % of the value | -1.0005 % |
| time of the maximum, s | 0.43106 | 0.43081 | -0.24 ms | -0.28 ms |
| energy released by 5 s, full-power seconds | 2.081033 | 2.067559 | -0.647 % of the value | -0.651 % |
| power at 5 s, % of rated power | 33.8972 | 33.8136 | -0.246 % of the value | -0.258 % |
| Doppler temperature at 5 s, °C | 355.2152 | 355.0771 | -0.138 K | -0.135 K |
| highest fuel centre temperature at 5 s, °C | 573.3513 | 572.8306 | -0.521 K | -0.510 K |
| outlet temperature at 5 s, °C | 298.6678 | 298.6411 | -0.027 K | -0.026 K |
| largest difference of the power | | | -1.40 % at 0.475 s | -1.37 % at 0.510 s |

Both runs on r = 2 have 280 windows and 543 passes, all converged. The maximum on r = 2 is 19 %
higher than on r = 4 and comes 32 ms earlier, and the changes with the density are the same
within 0.002 % of the maximum, 0.012 % of the power at 5 s and 0.011 K.

### 3.6 Cost

| Run | Hours | Seconds per pass of the neutronics | Seconds per thermal solve |
|---|---|---|---|
| r = 4, 10412 kg/m³ (TP6, eight runs side by side) | 6.06 | 39.4 | 0.0023 |
| r = 4, 10282 kg/m³ (the only run on the processor) | 1.58 | 10.2 | 0.0014 |
| r = 2, 10412 kg/m³ | 0.26 | | |
| r = 2, 10282 kg/m³ | 0.25 | | |

The main run spent 34 s on the steady state, 29 s on the start of the transient, 72 s on the
rod worth and 5545 s on the 280 windows. A pass of the neutronics cost 13.5 s in the first tenth of the windows, 8.2 to 9.3 s
in the fifth to seventh tenths (0.565 s to 0.98 s) and 9.0 s in the last tenth. The two costs
per pass of the table come from different loads of the processor and do not compare the two
densities.

## 4. Against the forecast

The forecast for r = 4 was written on 2026-12-31 after the pair on r = 2 and before the main run
(`docs/th_coupling.md`, section 8, TP7).

| Quantity | Forecast | Measured | |
|---|---|---|---|
| maximum, lower by | 1.0 % of its value, range 0.85 to 1.10 % | 1.0005 % | inside |
| maximum, % of rated power | 316.0, range 315.7 to 316.5 | 316.04 | inside |
| time of the maximum, earlier by | 0.1 to 0.5 ms | 0.28 ms | inside |
| energy released by 5 s, lower by | 0.5 to 0.8 % | 0.651 % | inside |
| power at 5 s, lower by | 0.15 to 0.35 % of its value | 0.258 % | inside |
| power at 5 s, lower by | 0.05 to 0.12 % of rated power | 0.087 % | inside |
| Doppler temperature at 5 s, lower by | 0.08 to 0.20 K | 0.135 K | inside |
| centre temperature at 5 s, lower by | 0.3 to 0.7 K | 0.510 K | inside |
| outlet temperature at 5 s, lower by | 0.015 to 0.04 K | 0.026 K | inside |
| critical boron and rod worth | no difference | no digit differs | as forecast |
| cost per pass of the neutronics | 15 to 20 s | 10.2 s | missed, lower |
| cost of the run | 2.4 to 3.2 h | 1.58 h | missed, lower |

The ranges written from theory before any run hold too: the maximum lower by 0.9 to 1.5 % (for a
prompt excursion the maximum is proportional to the heat capacity, which gives 1.25 %), its
time earlier by 0 to 2 ms, the power at 5 s lower by 0 to 1.25 % of its value, and the Doppler
temperature at 5 s within 0.3 K. The measured change of the maximum is 0.80 of the proportional
estimate.

The TP6 run of B1 had shared the processor with seven other runs (39.4 s per pass). What a
run gains with the processor to itself was estimated too low.

## 5. What follows

- **The choice between the two densities moves the maximum of B1 by 1.0 % of its value** and
  the state at 5 s by 0.26 % of the power, 0.13 K of the Doppler temperature and 0.51 K of the
  highest centre temperature.
- **It does not explain the distance from the published values.** It removes 3 to 5 % of the
  distance of the maximum and of the values at 5 s, and the time of the maximum moves 0.3 ms
  further from the published one.
- **The change does not depend on the mesh** between r = 2 and r = 4. A run on r = 2 took a
  sixth of the time of the main run, and the pair gives the same relative changes.
- **The other records keep their results.** All their runs use 10412 kg/m³, the value of the
  data file and of KOMODO's input.
- **Which density the reference solution used is not known**, and the data file stays at
  10412 kg/m³.

## 6. Not done, not determined

- Only case B1 was run with 10282 kg/m³. The other five cases were not; for A1 and C1 the
  proportional estimate is the same 1.25 %, and no run measures what part of it they show.
- Only the internal solver. No run with the Rattle adapter was made with 10282 kg/m³.
- Each run was made once.
- Why the maximum changes by 0.80 of the proportional estimate was not examined.
- Which density the results report of 1993 or the solution of 1997 used was not determined.
- The runner's `report` does not score records made with the mean power. The numbers of this
  record come from scripts kept with the raw results outside the repository, and the verdicts
  of section 2 were read from those numbers.
