# NEACRP, the six cases with the mean power and two adapters (TP6)

Record begun 2026-12-31 at 23:45, when the last of the twelve runs had ended. The criteria TP6
are in `docs/th_coupling.md`, section 8; they and a forecast were written there on 2026-12-31
before the runs started. Seven of the eight rows with an allowed value are met. TP6-6 is not
met: the highest fuel centre temperature of cases A2 and B2 at 5 s lies 26.55 and 27.81 K below
the published value where 25 K is allowed, with both adapters, as TP3-8 had recorded for the
runs with the end power. Four items of the forecast were missed; section 4 lists them.

What the runs show:

- The internal solver and the Rattle adapter give the same transient. The total power of the
  two runs of a case differs at no window end by more than 4.11e-5 of its value (case C1),
  and by less than 2e-7 in the three full-power cases.
- With the mean of the powers at the start and the end of a window given to the thermal step,
  the maxima of the zero-power cases on r = 4 are 75.95 % of rated power at 0.684 s (A1),
  319.23 % at 0.463 s (B1) and 537.32 % at 0.246 s (C1). They are 3.1 %, 5.6 % and 13.0 % above
  the maxima of the stored runs with the power at the window's end.
- Against the published maxima they are 35.6 % below (A1), 30.8 % above (B1) and 12.6 % above
  (C1). The static rod worth of this mesh is 3.1 % below, 0.8 % above and 1.0 % above the
  published one in the same cases.
- The full-power cases hardly change with the power rule: the maximum rises by at most 0.025 %
  of rated power and the temperatures at 5 s move by at most 0.12 K.

Times are local times of the work log (the dated log of the runs, kept with the raw results
outside the repository). The `started` and `finished` fields of the records are in UTC, one hour
behind them. `<workspace>` is the workspace folder as the Python container sees it. Raw results
and logs are not tracked in the repository. The file `result-records-tp6.sha256` beside this
record holds the SHA-256 of the twelve result files and of the twelve provenance files written
when each run started, with paths relative to `<workspace>/work/`; it verifies with
`sha256sum -c result-records-tp6.sha256` run in that folder (checked at 23:43 on 2026-12-31: all
24 match).

## 1. What was run

Each of the six cases on r = 4 with nz = 57, one channel per assembly, implicit windows of
KOMODO's widths (5 ms up to 1 s and 50 ms after it in the zero-power cases, 10 ms and 100 ms in
the full-power cases), from 0 to 5 s, once with the internal solver and once with the Rattle
adapter:

```bash
python -m garnet.benchmarks.neacrp_coupled transient CASE --adapter ADAPTER --refine 4 --nz 57 \
    --scheme implicit --power-rule mean --out ...
```

The sources are those of commit a16b9fc of this branch, the commit that added the criteria; all
twelve records name the same sources (`aae5e5a421a13782`), which are also those of the runs of
TP5. The six runs with the Rattle adapter used one fixed copy of the Rattle engine; the SHA-256
of its executable starts `2159b6b7f9da0f6d`, and the provenance file beside each result names
the engine's commit and the whole SHA-256. Each run had one thread on one of the eight fast
cores of an Intel Core Ultra 7 265KF. All runs started and ended on 2026-12-31.

| Case | Adapter | Record in `<workspace>/work/tp6/results/` | Core | Started | Ended | Hours |
|---|---|---|---|---|---|---|
| A1 | internal | `tr_A1_r4_mean_internal.json` | 1 | 08:30 | 15:29 | 6.99 |
| A1 | Rattle | `tr_A1_r4_mean_rattle.json` | 2 | 08:15 | 15:17 | 7.03 |
| A2 | internal | `tr_A2_r4_mean_internal.json` | 1 | 15:29 | 18:47 | 3.29 |
| A2 | Rattle | `tr_A2_r4_mean_rattle.json` | 2 | 15:17 | 18:34 | 3.29 |
| B1 | internal | `tr_B1_r4_mean_internal.json` | 3 | 10:22 | 16:26 | 6.06 |
| B1 | Rattle | `tr_B1_r4_mean_rattle.json` | 0 | 12:46 | 18:44 | 5.97 |
| B2 | internal | `tr_B2_r4_mean_internal.json` | 3 | 16:26 | 19:15 | 2.81 |
| B2 | Rattle | `tr_B2_r4_mean_rattle.json` | 0 | 18:44 | 20:26 | 1.70 |
| C1 | internal | `tr_C1_r4_mean_internal.json` | 4 | 08:02 | 23:39 | 15.61 |
| C1 | Rattle | `tr_C1_r4_mean_rattle.json` | 5 | 08:02 | 23:33 | 15.51 |
| C2 | internal | `tr_C2_r4_mean_internal.json` | 6 | 08:03 | 19:48 | 11.76 |
| C2 | Rattle | `tr_C2_r4_mean_rattle.json` | 7 | 08:03 | 19:52 | 11.83 |

Eight runs shared the eight cores from 08:03 to 18:34; until 12:46 some of them were the last
runs of TP5. After 18:34 the only run that started was the second one of B2 (18:44, on the
core its predecessor left): seven runs until 18:47, six until 19:15, five until 19:48, four
until 19:52, three until 20:26, and the C1 pair alone after that. Section 3.5 says what this
does to the costs.

"The maximum" of a zero-power case is the vertex of the parabola through the logarithm of the
power at the window end with the highest power and at its two neighbours, as in TP5; the highest
value at a window end is given beside it. In a full-power case the maximum is the highest value
at a window end. "The stored run" of a case is the run of TP3 on r = 4 with the internal solver
and the power at the window's end (`neacrp-coupled.md`).

## 2. Criteria

Scored on 2026-12-31 at 23:40 from the twelve records.

| Id | Statement | Measured | Allowed | Verdict |
|---|---|---|---|---|
| TP6-1 | Internal and Rattle: total power at every window end | largest relative difference 2.59e-5 (A1, at 0.615 s), 1.75e-7 (A2), 1.39e-5 (B1, at 0.480 s), 1.5e-7 (B2), 4.11e-5 (C1, at 0.270 s), 1.65e-7 (C2); every window end compared | 1e-4 relative | met |
| TP6-2 | Internal and Rattle at 5 s: each TH field | fuel temperature at most 0.0151 K (C1), coolant temperature 4.4e-4 K (C1), coolant density 9.0e-4 kg/m³ (C1); section 3.2 | 0.05 K, 0.05 kg/m³ | met |
| TP6-3 | C1, internal, against run T3 of TP5 up to 0.5 s | equal in every digit at the 100 window ends | 1e-4 relative | met |
| TP6-4 | Internal runs against the stored runs: critical boron; rod worth | boron within 1.6e-11 ppm in the six cases; rod worth within 1.5e-9 pcm in A1, B1, C1 | 0.001 ppm; 0.01 pcm | met |
| TP6-5 | Zero-power cases: the maximum lies above that of the stored run | 75.95 against 73.64 % (A1), 319.23 against 302.33 % (B1), 537.32 against 475.38 % (C1), with both adapters | the direction | met |
| TP6-6 | Full-power cases against the published reference, six quantities | 32 of 36 comparisons inside; the centre temperature of A2 (−26.55 K) and of B2 (−27.81 K) outside, with both adapters; section 3.3 | as TP3-4 to TP3-9 | **not met** |
| TP6-7 | Zero-power cases against the published reference at 5 s | power +0.13, +1.66, +0.77 % of rated; Doppler temperature −0.30, +4.33, +1.88 K (A1, B1, C1), with both adapters | 2 % of rated; 10 K | met |
| TP6-8 | Every window of the twelve runs converges | none unconverged in 2520 windows (5028 passes) | all | met |
| TP6-9 | Maxima beside forecast and reference; costs | sections 3 and 4 | none | reported |

## 3. Results

Powers in % of rated power, temperatures in °C. Where one value is given for a case, the two
adapters agree in the digits shown; where they do not, the internal solver's value is first.

### 3.1 The runs

| Case | Maximum | at | Highest window end | at | Power at 5 s | Doppler at 5 s | Highest centre at 5 s | Outlet at 5 s | Windows | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 75.95 | 0.6843 s | 75.95 | 0.685 s | 19.727 | 324.00 | 665.54 | 293.12 | 280 | 535 |
| A2 | 107.82 | 0.090 s | 107.82 | 0.090 s | 103.537 | 553.30 | 1665.25 | 325.20 | 140 | 293 |
| B1 | 319.23 | 0.4629 s | 318.88 | 0.465 s | 33.660 | 354.23 | 575.44 / 575.45 | 298.50 | 280 | 542 |
| B2 | 106.60 | 0.100 s | 106.60 | 0.100 s | 104.088 | 551.09 | 1560.29 | 325.31 | 140 | 282 |
| C1 | 537.32 | 0.2462 s | 536.29 | 0.245 s | 15.371 | 317.78 | 709.05 / 709.06 | 291.93 | 280 | 558 |
| C2 | 107.64 | 0.100 s | 107.64 | 0.100 s | 103.288 | 552.69 / 552.68 | 1713.38 | 325.13 | 140 | 304 |

The steady state and the static rod worth do not depend on the power rule, and the internal
runs repeat those of the stored runs (TP6-4):

| Case | Critical boron, internal | Critical boron, Rattle | Static rod worth | Published boron | Published rod worth |
|---|---|---|---|---|---|
| A1 | 572.2415 ppm | 572.2412 ppm | 796.46 pcm (1.048 $) | 567.7 ppm | 821.8 pcm |
| B1 | 1263.8773 ppm | 1263.8770 ppm | 837.33 pcm (1.102 $) | 1254.6 ppm | 831.0 pcm |
| C1 | 1145.1202 ppm | 1145.1199 ppm | 967.36 pcm (1.273 $) | 1135.3 ppm | 958.0 pcm |
| A2 | 1174.0977 ppm | 1174.0974 ppm | see below | 1160.6 ppm | 89.5 pcm |
| B2 | 1201.5462 ppm | 1201.5459 ppm | see below | 1189.4 ppm | 99.1 pcm |
| C2 | 1174.0977 ppm | 1174.0974 ppm | see below | 1160.6 ppm | 78.1 pcm |

The critical boron with the Rattle adapter is 2.8e-4 to 3.3e-4 ppm below that with the internal
solver in all six cases, and the static rod worth of the two differs by at most 1.7e-4 pcm
(A1). TP6 has no criterion for either; TP2-1 had found the same 3e-4 ppm in A2, B2 and C2
and allows 0.05 ppm. The worth that the runner computes in a full-power case
keeps the thermal fields of the steady state (51.30, 36.85 and 52.59 pcm for A2, B2 and C2) and
is not the published quantity; `neacrp-coupled.md` treats it. The published rod worths are
those of Table 3.1 of the results report.

### 3.2 The two adapters

| Case | Power, largest relative difference at a window end | at | Fuel temperature at 5 s | Coolant temperature at 5 s | Coolant density at 5 s |
|---|---|---|---|---|---|
| A1 | 2.59e-5 | 0.615 s | 0.00151 K | 8.6e-5 K | 2.7e-4 kg/m³ |
| A2 | 1.75e-7 | 0.470 s | 0.00200 K | 5.3e-5 K | 3.0e-4 kg/m³ |
| B1 | 1.39e-5 | 0.480 s | 0.00452 K | 1.6e-4 K | 4.8e-4 kg/m³ |
| B2 | 1.5e-7 | 0.530 s | 0.00137 K | 5.1e-5 K | 3.1e-4 kg/m³ |
| C1 | 4.11e-5 | 0.270 s | 0.0151 K | 4.4e-4 K | 9.0e-4 kg/m³ |
| C2 | 1.65e-7 | 1.200 s | 0.00214 K | 1.1e-4 K | 3.1e-4 kg/m³ |

The field columns are the largest difference in any cell. In B1 and C1 the largest difference
of the power falls just after the maximum (maxima at 0.463 and 0.246 s). In A1 it falls before
the maximum of 0.684 s: the difference is 2.3e-5 to 2.6e-5 from 0.5 to 0.615 s and 1.0e-6 at
0.70 s. In the full-power cases it is about two orders of magnitude smaller. The maxima of the
two adapters differ by 0.0006, 0.0040 and 0.0057 % of rated power (A1, B1, C1), and their times
agree within 0.004 ms.

### 3.3 Against the published values

The published values are those of the reference solution of the results report of 1993
(PANTHER with 4 radial nodes per assembly and 16 axial layers; `neacrp-neutronics.md` gives the
report and how it was read). The times of the maxima of B1 and C1 are the 0.517 and 0.268 s of
its Table 3.2. The differences are those of the internal runs.

Zero-power cases:

| Quantity | A1 | published | difference | B1 | published | difference | C1 | published | difference |
|---|---|---|---|---|---|---|---|---|---|
| Maximum power, % | 75.95 | 117.9 | −35.6 % | 319.23 | 244.1 | +30.8 % | 537.32 | 477.3 | +12.6 % |
| Its time, s | 0.684 | 0.56 | +0.124 | 0.463 | 0.517 | −0.054 | 0.246 | 0.268 | −0.022 |
| Power at 5 s, % | 19.73 | 19.6 | +0.13 | 33.66 | 32.0 | +1.66 | 15.37 | 14.6 | +0.77 |
| Doppler at 5 s, °C | 324.00 | 324.3 | −0.30 | 354.23 | 349.9 | +4.33 | 317.78 | 315.9 | +1.88 |
| Highest centre at 5 s, °C | 665.54 | 673.3 | −7.76 | 575.44 | 559.8 | +15.64 | 709.05 | 676.1 | +32.95 |
| Outlet at 5 s, °C | 293.12 | 293.1 | +0.02 | 298.50 | 297.6 | +0.90 | 291.93 | 291.5 | +0.43 |

TP6-7 judges the power and the Doppler temperature at 5 s; the other rows carry no criterion.

Full-power cases (TP6-6; allowed: maximum 1.0 % of rated, time 0.03 s, power at 5 s 0.5 % of
rated, Doppler 5 K, centre 25 K, outlet 1 K):

| Quantity | A2 | published | difference | B2 | published | difference | C2 | published | difference |
|---|---|---|---|---|---|---|---|---|---|
| Maximum power, % | 107.82 | 108.0 | −0.18 | 106.60 | 106.3 | +0.30 | 107.64 | 107.1 | +0.54 |
| Its time, s | 0.090 | 0.10 | −0.010 | 0.100 | 0.12 | −0.020 | 0.100 | 0.10 | 0.000 |
| Power at 5 s, % | 103.54 | 103.5 | +0.04 | 104.09 | 103.8 | +0.29 | 103.29 | 103.0 | +0.29 |
| Doppler at 5 s, °C | 553.30 | 554.6 | −1.30 | 551.09 | 552.0 | −0.91 | 552.69 | 553.5 | −0.81 |
| Highest centre at 5 s, °C | 1665.25 | 1691.8 | **−26.55** | 1560.29 | 1588.1 | **−27.81** | 1713.38 | 1733.5 | −20.12 |
| Outlet at 5 s, °C | 325.20 | 324.6 | +0.60 | 325.31 | 324.7 | +0.61 | 325.13 | 324.5 | +0.63 |

In this table every difference is the same with the Rattle adapter in the digits shown, apart
from the Doppler temperature of C2 (−0.82 K). C2 meets its six rows.

A refined reference solution of 1997 exists. It was not read. A paper on the code NODAL3
(S. Pinem, T. M. Sembiring and P. H. Liem, Science and Technology of Nuclear Installations,
vol. 2014, Article ID 845832, Table 2) prints a row "PANTHER (1997)" for cases A1, A2, B1 and
B2, and not for C1 and C2. These values are second-hand and could not be checked against their
origin: the same table's row for 1993 differs from the results report in two of 28 values (the
centre and the outlet temperature of B2), and the paper's list of references does not name the
solution of 1997. No criterion uses them. Beside the internal runs:

| Quantity | A1 | 1997, as quoted | A2 | 1997, as quoted | B1 | 1997, as quoted | B2 | 1997, as quoted |
|---|---|---|---|---|---|---|---|---|
| Critical boron, ppm | 572.24 | 561.2 | 1174.10 | 1156.6 | 1263.88 | 1248.0 | 1201.55 | 1183.8 |
| Maximum power, % | 75.95 | 127 | 107.82 | 108.3 | 319.23 | 232 | 106.60 | 106.4 |
| Its time, s | 0.684 | 0.538 | 0.090 | 0.095 | 0.463 | 0.523 | 0.100 | 0.100 |
| Power at 5 s, % | 19.73 | 19.7 | 103.54 | 103.6 | 33.66 | 32.0 | 104.09 | 103.9 |
| Doppler at 5 s, °C | 324.00 | 324.9 | 553.30 | 555.2 | 354.23 | 350.0 | 551.09 | 552.4 |
| Highest centre at 5 s, °C | 665.54 | 679.3 | 1665.25 | 1679.6 | 575.44 | 559.7 | 1560.29 | 1576.1 |
| Outlet at 5 s, °C | 293.12 | 293.2 | 325.20 | 324.9 | 298.50 | 297.7 | 325.31 | 324.8 |

Against these values the centre temperature of A2 and B2 would be 14.3 and 15.8 K low, and the
maxima of A1 and B1 would be 40.2 % below and 37.6 % above.

### 3.4 Against the stored runs with the end power

| Case | Maximum, mean power | Maximum, end power | Change | Power at 5 s | Doppler at 5 s | Highest centre at 5 s | Passes, mean | Passes, end |
|---|---|---|---|---|---|---|---|---|
| A1 | 75.95 % at 0.6843 s | 73.64 % at 0.6845 s | +3.1 % | −0.021 % | −0.006 K | +0.192 K | 535 | 580 |
| B1 | 319.23 % at 0.4629 s | 302.33 % at 0.4628 s | +5.6 % | −0.015 % | +0.078 K | +0.461 K | 542 | 580 |
| C1 | 537.32 % at 0.2462 s | 475.38 % at 0.2462 s | +13.0 % | −0.000 % | +0.133 K | +2.309 K | 558 | 582 |
| A2 | 107.824 % at 0.090 s | 107.800 % at 0.090 s | +0.024 % of rated | −0.010 % | +0.005 K | +0.022 K | 293 | 306 |
| B2 | 106.601 % at 0.100 s | 106.586 % at 0.100 s | +0.015 % of rated | −0.006 % | +0.003 K | +0.016 K | 282 | 293 |
| C2 | 107.644 % at 0.100 s | 107.619 % at 0.100 s | +0.025 % of rated | −0.010 % | +0.003 K | +0.117 K | 304 | 320 |

The changes at 5 s are those of the internal runs, the power in % of rated power. The outlet
temperature changes by less than 0.0005 K in the full-power cases and by −0.001, +0.013 and
+0.023 K in A1, B1 and C1. The mean power needs 3.8 to 7.8 % fewer passes than the end power.

### 3.5 Cost

| Case | Adapter | Hours | Neutronics, s per pass | Thermal solve, s per pass | Thermal solve, s in the run |
|---|---|---|---|---|---|
| A1 | internal | 6.99 | 45.9 | 0.0023 | 1.23 |
| A1 | Rattle | 7.03 | 46.2 | 0.0102 | 5.43 |
| A2 | internal | 3.29 | 34.8 | 0.0024 | 0.69 |
| A2 | Rattle | 3.29 | 34.6 | 0.0113 | 3.31 |
| B1 | internal | 6.06 | 39.4 | 0.0023 | 1.23 |
| B1 | Rattle | 5.97 | 38.8 | 0.0101 | 5.46 |
| B2 | internal | 2.81 | 30.1 | 0.0022 | 0.62 |
| B2 | Rattle | 1.70 | 17.3 | 0.0080 | 2.26 |
| C1 | internal | 15.61 | 99.3 | 0.0027 | 1.49 |
| C1 | Rattle | 15.51 | 98.5 | 0.0137 | 7.65 |
| C2 | internal | 11.76 | 124.2 | 0.0032 | 0.98 |
| C2 | Rattle | 11.83 | 125.1 | 0.0171 | 5.19 |

- A thermal solve of the Rattle adapter costs 4.4 to 5.3 times that of the internal solver in
  the five pairs whose two runs had the same load (4.42, 4.79, 4.42, 5.13 and 5.29 for A1, A2,
  B1, C1 and C2), and 3.66 times in B2, whose two runs had not (below). In every run the
  thermal solves take less than 8 s of 1.7 to 15.6 hours.
- The hours and the neutronics cost are not a clean measure, since the number of runs side by
  side changed (section 1). The two runs of A1, A2, B1, C1 and C2 ran under the same load (those
  of B1 2.4 hours apart, both with eight runs side by side) and agree within 2 % in the cost of
  a pass. The two runs of B2 did not (16:26 to 19:15 and 18:44 to 20:26) and are not
  comparable: 30.1 against 17.3 s per pass.
- The C1 pair ran through every load: 157 and 149 s per pass (internal, Rattle) while eight
  runs ran side by side, and 49 and 51 s per pass when the pair ran alone, single windows
  between 36 and 68 s per pass. Its 99 s per pass is the mean over these.
- Other work on the same cores during the runs: short jobs on core 7 at 15:18 to 15:24 cost the
  Rattle run of C2 about 30 s; tests of the code ran on the freed cores 1 and 2 between 18:47
  and 19:00; two short runs of another test ran on cores 0 and 1 from 21:49 to 22:05.

## 4. Against the forecast

- **Maxima of the zero-power cases.** A1: 75.95 % at 0.6843 s where 75.8 % (75.4 to 76.2) at
  0.684 s (0.681 to 0.687) was forecast. B1: 319.23 % at 0.4629 s where 318.7 % (317.0 to
  320.8) at 0.463 s (0.461 to 0.464) was forecast. C1 repeats run T3 of TP5. All inside.
- **The two adapters, power (TP6-1).** Forecast: below 1e-5 in the full-power cases, which
  holds (at most 1.75e-7), and below 2e-5 in the zero-power cases, "not known". B1 is inside
  (1.39e-5). **A1 (2.59e-5) and C1 (4.11e-5) are outside the forecast**; they are inside the
  allowed 1e-4.
- **C1 against T3 (TP6-3).** Forecast: equal within 1e-9. Measured: equal in every digit.
- **Zero-power cases at 5 s against the stored runs.** Forecast: the power lower by 0 to 0.15,
  0 to 0.4 and 0 to 0.4 % of rated power, the Doppler temperature higher by 0 to 0.4, 0 to 1.3
  and 0 to 1.1 K (A1, B1, C1). The powers are inside (−0.021, −0.015, −0.000), and so are the
  Doppler temperatures of B1 and C1 (+0.078, +0.133 K). **The Doppler temperature of A1 is
  0.006 K lower, not higher: outside.**
- **Full-power cases against the stored runs.** Forecast: maxima higher by 0 to 0.05 % of rated
  power at the same window ends; at 5 s the power within 0.03 % of rated power and the
  temperatures within 0.05 K. All inside, apart from **the centre temperature of C2, which is
  0.117 K higher (0.116 K with the Rattle adapter): outside.**
- **Verdicts against the published values.** Forecast: those of TP3-4 to TP3-11 do not change,
  and TP3-8 stays failed. So it is.
- **Cost.** Forecast: a pass of the neutronics costs about 1.5 times that of the stored run;
  13 h for C1, 11 h for C2, 5 to 6 h for A1 and B1, 2 to 2.5 h for A2 and B2. **Missed:** a
  pass cost 1.8 to 2.2 times that of the stored run in eleven runs (1.15 times in the second
  run of B2, which had few neighbours), and the runs took 15.5 to 15.6 h (C1), 11.8 h (C2),
  7.0 h (A1), 6.0 to 6.1 h (B1), 3.3 h (A2) and 2.8 h (B2, internal). What held: the mean
  power needs fewer passes, and a thermal solve of the Rattle adapter costs several times that
  of the internal solver and stays far below a pass of the neutronics.

## 5. What follows for the other records

- **TP3 and TP4 keep their results.** Their runs use the end power, and their criteria were
  written for those.
- **The maxima to set beside the published ones on r = 4 are those of this record**, with the
  rod worth of the mesh (section 3.1). At KOMODO's windows the end power lowers the maximum by
  3.0 % (A1), 5.3 % (B1) and 11.5 % (C1) of the value with the mean power.
- **The time error that the mean power leaves was measured for C1 only** (TP5: 2.5 to 2.7 %
  below the limit of a vanishing window). For A1 and B1 the point-kinetics model of the
  specification gives 0.1 % and 0.4 %; no run with smaller windows was made for them.
- **`neacrp-fine-mesh.md`, section 5.4.** The maxima carried on to the published rod worths
  there come from runs with the end power on r = 8. This record does not repeat that step, and
  it has no run on r = 8.
- **The agreement of the two adapters holds through a pulse.** TP3 had compared their
  transients in case A2 only (TP3-1: 1.76e-7). In the zero-power cases the difference is up to
  230 times larger and stays a factor 2.4 inside the allowed value.
- **Note of 2027-01-01, the fuel density.** All runs of this record use 10412 kg/m³, the
  specification's value without the pellet dishing. With the dishing taken off (10282 kg/m³)
  the maximum of B1 is 316.04 % where this record has 319.23 %, 1.00 % of its value lower
  (criteria TP7, `neacrp-fuel-density.md`).

## 6. Not done, not determined

- Only the mesh r = 4 and only KOMODO's windows. Each run was made once.
- No run with smaller windows for A1 and B1, and none on r = 8 with the mean power.
- Why the critical boron of the two adapters differs by 3e-4 ppm was not examined (TP2-1
  allows 0.05 ppm).
- Why the two adapters differ more in A1 and C1 than forecast was not examined.
- The costs of the two adapters were not measured under equal and constant load.
- The solution of 1997 was not read; its values for C1 and C2 are not known here.
- The runner's `report` scores records made with the end power only. The verdicts of this
  record come from a script kept with the raw results outside the repository; the tables above
  give its numbers.
