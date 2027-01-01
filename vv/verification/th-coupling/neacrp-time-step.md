# NEACRP case C1: the time step (TP5)

Record begun 2026-12-31 at 12:50, when the last of the six runs had ended. The criteria TP5 are
in `docs/th_coupling.md`, section 8; they and a forecast were written there on 2026-12-30 before
the runs started. The six rows with an allowed value are met, and the maximum of each of the
five runs that had a forecast range lies inside it.

What the runs show: with KOMODO's windows (5 ms) and the power at the window's end given to the
thermal step, as in TP3 and TP4, the maximum power of case C1 on r = 4 is 475.4 % of rated. The
limit of a vanishing window is 552 %, so the recorded maximum lies about 14 % below it. Of the
two errors of the time scheme the thermal one is the larger. With the mean of the powers at the
start and the end of the window, the same windows give 537.3 %, which is 2.5 to 2.7 % below the
limit, in fewer passes.

Times are local times of the work log (the dated log of the runs, kept with the raw results
outside the repository). The `started` and `finished` fields of the records are in UTC, one hour
behind them. `<workspace>` is the workspace folder as the Python container sees it. Raw results
and logs are not tracked in the repository. The file `result-records-tp5.sha256` beside this
record holds the SHA-256 of the six result files, with paths relative to `<workspace>/work/`.

## 1. What was run

Case C1 (zero power, half core, 86 thermal channels) on r = 4 with nz = 57, one channel per
assembly, the internal thermal solver and implicit windows of constant width, from 0 to 0.5 s.
The sources are those of commit e783a9d of this branch, the commit that added the criteria; all
six records name the same sources (`aae5e5a421a13782`, package `7a993b95f2ba2d37`). The six runs
were started together on 2026-12-30 at 23:05, each on one thread of an Intel Core Ultra 7 265KF.

| Run | Window | Neutronics step | Power rule | Record in `<workspace>/work/tp5/results/` | Ended on 2026-12-31 | Hours |
|---|---|---|---|---|---|---|
| T0 | 5 ms | 5 ms | end | `tr_C1_r4_T0_w5_end.json` | 07:06 | 8.02 |
| T1 | 2.5 ms | 2.5 ms | end | `tr_C1_r4_T1_w2p5_end.json` | 08:30 | 9.42 |
| T2 | 1.25 ms | 1.25 ms | end | `tr_C1_r4_T2_w1p25_end.json` | 12:46 | 13.69 |
| T3 | 5 ms | 5 ms | mean | `tr_C1_r4_T3_w5_mean.json` | 06:31 | 7.44 |
| T4 | 2.5 ms | 2.5 ms | mean | `tr_C1_r4_T4_w2p5_mean.json` | 08:15 | 9.17 |
| T5 | 5 ms | 2.5 ms | end | `tr_C1_r4_T5_w5_step2p5_end.json` | 10:22 | 11.29 |

The thermal step is one per window in every run. The six runs start from the same steady state
and compute the same rod worth: critical boron 1145.1202 ppm and 967.36 pcm (207.36 pcm above
the delayed fraction), equal in the six records in every digit.

"The maximum" of a run is the vertex of the parabola through the logarithm of the power at the
window end with the highest power and at its two neighbours; the highest value at a window end
is given beside it. The growth rate is the logarithm of the ratio of the powers at 0.19 and
0.13 s, divided by 0.06 s.

## 2. Criteria

Scored on 2026-12-31 at 12:46 from the six records.

| Id | Statement | Measured | Allowed | Verdict |
|---|---|---|---|---|
| TP5-1 | T0 against the stored run of TP3: total power at every window end up to 0.5 s | 1.05e-11 relative at most (at 0.205 s), 101 of 101 times | 1e-4 relative | met |
| TP5-2 | Growth rate of T1 and T2 against 86.84 and 85.98 per second | 87.00 (+0.16) and 86.18 (+0.20) | 0.5 per second | met |
| TP5-3 | The maximum rises as the window shrinks; ratio (T1 − T0) / (T2 − T1) | 475.38, 513.30, 532.70 %; +37.92 and +19.40; ratio 1.954 | rising; 1.6 to 2.4 | met |
| TP5-4 | Limit of the end rule, 2 T2 − T1, against that of the mean rule, (4 T4 − T3) / 3 | 552.10 and 551.16 %: 0.17 % of the first apart | 2 % of the first | met |
| TP5-5 | T5 below T0 | 453.80 against 475.38 %: 21.58 lower | the direction | met |
| TP5-6 | Every window of the six runs converges | none unconverged in 1100 windows (2065 passes) | all | met |
| TP5-7 | Maximum, its time and the power at 0.5 s beside the forecast | section 3 | none | reported |

## 3. Results

Powers in % of rated power, temperatures in °C.

| Run | Maximum (vertex) | at | Highest window end | at | Growth rate per second | Power at 0.5 s | Doppler at 0.5 s | Highest centre at 0.5 s | Windows | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| T0 | 475.38 | 0.2462 s | 474.56 | 0.2450 s | 90.08 | 22.97 | 311.07 | 563.03 | 100 | 215 |
| T1 | 513.30 | 0.2512 s | 512.17 | 0.2500 s | 87.00 | 23.07 | 311.63 | 567.99 | 200 | 369 |
| T2 | 532.70 | 0.2527 s | 532.68 | 0.2525 s | 86.18 | 23.07 | 311.94 | 570.88 | 400 | 700 |
| T3 | 537.32 | 0.2462 s | 536.29 | 0.2450 s | 90.15 | 22.61 | 312.17 | 575.60 | 100 | 198 |
| T4 | 547.70 | 0.2513 s | 546.53 | 0.2525 s | 87.02 | 22.89 | 312.22 | 574.60 | 200 | 363 |
| T5 | 453.80 | 0.2513 s | 452.81 | 0.2500 s | 86.95 | 23.37 | 310.56 | 556.65 | 100 | 220 |

Against the forecast (`docs/th_coupling.md`, TP5; a point-kinetics model fitted to the stored
run with 5 ms):

| Run | Maximum forecast (range) | Measured | Time forecast | Measured | Growth rate forecast | Measured |
|---|---|---|---|---|---|---|
| T0 | 475.4 % (fitted) | 475.38 % | 0.246 s | 0.2462 s | 90.08 (stored run) | 90.08 |
| T1 | 514 % (499 to 528) | 513.30 % | 0.251 s | 0.2512 s | 86.7 to 86.8 | 87.00 |
| T2 | 534 % (513 to 551) | 532.70 % | 0.252 s | 0.2527 s | 85.9 to 86.0 | 86.18 |
| T3 | 540 % (518 to 556) | 537.32 % | 0.246 s | 0.2462 s | as T0 | 90.15 |
| T4 | 550 % (528 to 566) | 547.70 % | 0.251 s | 0.2513 s | as T1 | 87.02 |
| T5 | 453 % (442 to 466) | 453.80 % | 0.251 s | 0.2513 s | as T1 | 86.95 |

- The five maxima with a range lie inside it, each within 3 % of rated of the model's value.
- The model's limit of a vanishing window was 554 %, its ratio for TP5-3 was 1.94 and its two
  limits for TP5-4 were 554.3 and 553.4 %. Measured: 552.10 and 551.16 %, ratio 1.954.
- The growth rates of T1 and T2 lie about 0.2 per second above the forecast, inside the 0.5 that
  TP5-2 allows.
- The power at 0.5 s was forecast at 27.1 to 26.3 % (the model's values for T0 to T4; for T5
  the model gave 27.65 %, which the specification did not write down). It is 22.6 to 23.4 % in
  the six runs. This forecast was missed. It carries no criterion, and the specification had
  said that the model leaves the stored run after the pulse.

## 4. What the runs show

### 4.1 The two errors, one at a time

- **The neutronics step alone.** T5 differs from T0 only in the neutronics step, 2.5 ms inside
  windows of 5 ms. Its maximum is 21.58 % of rated lower and comes 5.1 ms later. Its growth rate
  (86.95 per second) is that of T1 (87.00).
- **The thermal window alone.** T1 differs from T5 only in the window, 2.5 ms against 5 ms, at
  the same neutronics step. Its maximum is 59.50 % of rated higher, at the same time to 0.1 ms.
- **Both together.** From T0 to T1 the maximum rises by 37.92 % of rated, the sum of the two.
  The thermal error is the larger one and has the sign of the whole.
- **The power rule.** With the mean power the maximum is higher by 61.94 % of rated at 5 ms
  (T3 against T0) and by 34.40 at 2.5 ms (T4 against T1). The rule moves neither the growth rate
  (90.15 against 90.08, 87.02 against 87.00 per second) nor the time of the maximum (the same to
  0.1 ms in both pairs).
- **The limit.** The end rule's maxima rise with a first-order ratio (1.954), which gives
  552.10 % for a vanishing window. The two runs with the mean rule give 551.16 % if their error
  is of second order. The two limits are 0.94 % of rated apart.

Distance of each maximum from the limit, in % of the limit (the two numbers belong to the two
limits):

| Run | Window, neutronics step, rule | Below the limit |
|---|---|---|
| T5 | 5 ms, 2.5 ms, end | 17.7 to 17.8 % |
| T0 | 5 ms, 5 ms, end (TP3 and TP4) | 13.7 to 13.9 % |
| T1 | 2.5 ms, 2.5 ms, end | 6.9 to 7.0 % |
| T2 | 1.25 ms, 1.25 ms, end | 3.3 to 3.5 % |
| T3 | 5 ms, 5 ms, mean | 2.5 to 2.7 % |
| T4 | 2.5 ms, 2.5 ms, mean | 0.6 to 0.8 % |

### 4.2 The time of the maximum and the growth rate

- The time of the maximum follows the neutronics step, not the window or the power rule:
  0.2462 s with 5 ms (T0, T3), 0.2512 to 0.2513 s with 2.5 ms (T1, T4, T5), 0.2527 s with
  1.25 ms (T2). The two differences are 5.06 and 1.45 ms, a ratio of 3.5, where a second-order
  error gives 4. Carried on with second order, the limit is 0.2532 s: with KOMODO's windows the
  maximum comes 7 ms early.
- The growth rates of T0, T1 and T2 are 90.08, 87.00 and 86.18 per second. The differences are
  3.08 and 0.83, a ratio of 3.7. Carried on with second order, the limit is 85.90 per second, so
  the growth with 5 ms is 4.9 % too fast. The exact rate that the specification had taken from
  the run with 5 ms by the formula for constant growth, 85.68, is 0.2 lower.

### 4.3 After the pulse

- The Doppler temperature at 0.5 s has risen from 286.00 °C by 25.07 K in T0 and by 26.17 K in
  T3. The limits of the two rules are 312.25 °C (end, first order) and 312.23 °C (mean, second
  order). T0 is 4.4 to 4.5 % short of the rise to the limit, T3 0.2 to 0.3 %.
- The power at 0.5 s differs by 0.8 % of rated between the six runs (22.61 to 23.37 %). The
  limits are 23.07 % (end) and 22.98 % (mean).
- The highest centre temperature at 0.5 s is 563.03 °C in T0 and 575.60 °C in T3; the limits are
  573.8 °C (end) and 574.3 °C (mean).

### 4.4 Cost

- The mean rule costs no more passes than the end rule: 198 against 215 at 5 ms, 363 against 369
  at 2.5 ms.
- Halving the window to 2.5 ms costs 1.7 times the passes, and to 1.25 ms 3.3 times.
- The hours in section 1 are not a clean measure. Six runs ran side by side at first; from
  08:03 on 2026-12-31 runs of another test shared the processor, eight side by side, while T1,
  T4, T5 and T2 were still running.

## 5. What follows for the other records

- **TP3 and TP4 keep their results.** Their runs use KOMODO's windows with the end rule, and
  their criteria were written for those.
- **The agreement of C1 on r = 4 with the published maximum had the time error in it.** The
  recorded 474.56 % (0.6 % below the published 477.3 %) is about 14 % below the limit of its own
  time scheme. The limit, 551 to 552 % at 0.253 s, is 15.5 to 15.7 % above the published maximum
  and 0.017 s before the published time (0.27 s).
- **On r = 8 the time step was not varied.** The run of TP4 gives 428.62 % at a window end and
  430.15 % at the vertex. If its relative time error were that of r = 4, the limit on r = 8 would
  be about 499 %, which is 4.5 to 4.7 % above the published maximum, where the recorded value is
  10.2 % below. This is an inference from another mesh, not a run.
- **`neacrp-fine-mesh.md`, section 5.4.** The maxima carried on to the published rod worths
  there (124, 268 and 441 %) hold the time error of their runs. The statement that the
  differences from the published maxima have no common sign rests on C1's 8 % below; an error of
  the size measured here would turn that sign. The time error of A1 and B1 was not measured, so
  whether the three differences then have a common sign is not determined.
- **The six cases are run again with the mean power** (TP6 in `docs/th_coupling.md`). The
  default of `--power-rule` is unchanged (`end`).

Note of 2026-12-31: since the commit of 2026-12-31 the default of `--power-rule` in
`neacrp_coupled` is `mean`; the last sentence above describes the state before it. Runs T0, T1,
T2 and T5 of section 1 used `end`; add `--power-rule end` to repeat them.

Note of 2026-12-31, after the runs of TP6: the six cases have been run with the mean power
(`neacrp-mean-power.md`). At KOMODO's windows the end power lowers the maximum of A1 and B1 on
r = 4 by 3.0 % and 5.3 % of the value with the mean power (C1: 11.5 %). No run with smaller
windows was made for A1 and B1, so their limits of a vanishing window are not measured.

## 6. Not done, not determined

- Only case C1, only the mesh r = 4, only the internal solver, only up to 0.5 s. Each run was
  made once.
- The order of the mean rule's error was not measured: there are two runs with it. The limit
  551.16 % assumes second order.
- The limit of a vanishing window was not approached further than 3.3 % (end rule, 1.25 ms) and
  0.6 % (mean rule, 2.5 ms).
- The time error of A1 and B1, and of any case on r = 8, was not measured.
- The published maximum is second-hand (`neacrp-coupled.md`, section 10). A refined reference
  solution of 1997 exists. It was not read: a search on 2026-12-31 found its values only
  third-hand, and they are not used here.

**Note of 2026-12-31, after the results report of 1993 was read.** The report
(NEA/NSC/DOC(93)25) was read later on the same day, on a scan and by two readers independently
(`neacrp-neutronics.md`, the note below the table of published values). It bears on section 5
in three ways:

- It prints the published maximum of C1 as 4.773 of the rated power at 0.268 s, with 295 time
  steps (Table 3.2), the smallest 2 ms (Table 4.3); the 0.27 s used above is the rounding of
  its Table 5.5.
  The limit of this record, 0.2532 s, is 0.015 s before 0.268 s.
  Note of 2027-01-01: since this date `REFERENCES` holds 0.268 s for C1 (Table 3.2), 0.517 s for B1
  and the rod worth of Table 3.1 (821.8, 89.5, 831.0, 99.1, 958.0, 78.1 pcm). This record was
  written with the rounded values; no verdict changes.
- Of its reference it says (page 5): "No attempt has been made up to now to obtain spatially
  and temporally converged reference solutions." The reference is PANTHER with 4 radial nodes
  per assembly and 16 axial layers.
- Its Table 4.3 gives, for C1, the same two sensitivities this record and `neacrp-fine-mesh.md`
  measure. PANTHER with one node per assembly instead of four gives 5.572 at 0.264 s instead
  of 4.773 at 0.268 s, which is 16.7 % more. PANBOX with one node per assembly gives 5.432,
  4.936 and 4.718 with a smallest time step of 5 ms, 2.5 ms and 0.8 ms (the last with automatic
  step control), at 0.270, 0.265 and 0.266 s: 13.1 % less with the smallest step than with
  5 ms. PANBOX's maximum falls as the step shrinks; with both rules of this record it rises.

The 15.5 to 15.7 % between the limit of this record and the published maximum are therefore
of the size by which the report's own codes move with mesh and time step. Which of the values
is nearer to the exact solution of the benchmark this does not show.
