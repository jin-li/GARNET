# NEACRP rod ejection on the mesh r = 8 (TP4)

Record begun 2026-12-28 at about 18:45, when the first of the four runs had ended. The criteria
TP4 are in `docs/th_coupling.md`, section 8; they and a forecast were written there on
2026-12-28 before the runs started. Case B2 has run: its six rows are met, and the range that
was expected for its centre temperature was missed by 0.05 K (section 3).

**Open:** the runs of A1, B1 and C1 had not ended when this was written. Their rows say "not
run" in section 2, and section 4 is empty.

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
the 32 records (the 31 of `neacrp-coupled.md` and B2 on r = 8) at about 18:40 on 2026-12-28.
The rows of TP2 and TP3 are unchanged: 40 met, 3 not met, 3 without criterion.

| Id | Subject | Measured | Allowed | Result |
|---|---|---|---|---|
| TP4-1 | B2, r=8, maximum power | 106.5 (+0.225) | 1 % of rated (ref 106.3 %) | pass |
| TP4-1 | B2, r=8, time of max | 0.1 (-0.02) | 0.03 s (ref 0.12) | pass |
| TP4-1 | B2, r=8, power at 5 s | 104.1 (+0.259) | 0.5 % of rated (ref 103.8 %) | pass |
| TP4-1 | B2, r=8, Doppler at 5 s | 551.2 (-0.847) | 5 K (ref 552.0) | pass |
| TP4-1 | B2, r=8, outlet at 5 s | 325.3 (+0.602) | 1 K (ref 324.7) | pass |
| TP4-2 | B2, r=8, max centre at 5 s | 1571.78 (-16.32); outside the expectation | 25 K (ref 1588.1); expected 1571.8 to 1572.2 C before the run | pass |
| TP4-3 | A1, r=8, power at 5 s | not run | 2 % of rated (ref 19.6 %) | not run |
| TP4-3 | A1, r=8, Doppler at 5 s | not run | 10 K (ref 324.3) | not run |
| TP4-3 | B1, r=8, power at 5 s | not run | 2 % of rated (ref 32.0 %) | not run |
| TP4-3 | B1, r=8, Doppler at 5 s | not run | 10 K (ref 349.9) | not run |
| TP4-3 | C1, r=8, power at 5 s | not run | 2 % of rated (ref 14.6 %) | not run |
| TP4-3 | C1, r=8, Doppler at 5 s | not run | 10 K (ref 315.9) | not run |
| TP4-4 | A1, r=8, rod worth | not run | 1 pcm (uncoupled 813.57 pcm) | not run |
| TP4-4 | B1, r=8, rod worth | not run | 1 pcm (uncoupled 829.27 pcm) | not run |
| TP4-4 | C1, r=8, rod worth | not run | 1 pcm (uncoupled 954.5 pcm) | not run |
| TP4-5 | A1, r=8, maximum power against r=4 | not run | above 73.64 % (r=4) | not run |
| TP4-5 | B1, r=8, maximum power against r=4 | not run | below 301.97 % (r=4) | not run |
| TP4-5 | C1, r=8, maximum power against r=4 | not run | below 474.56 % (r=4) | not run |
| TP4-6 | A1, r=8, maximum power and its time | not run | no criterion (published 117.9 % at 0.56 s; forecast 104 to 121 % at 0.5 to 0.59 s) | not run |
| TP4-6 | B1, r=8, maximum power and its time | not run | no criterion (published 244.1 % at 0.52 s; forecast 242 to 271 % at 0.51 to 0.54 s) | not run |
| TP4-6 | C1, r=8, maximum power and its time | not run | no criterion (published 477.3 % at 0.27 s; forecast 417 to 445 % at 0.255 to 0.28 s) | not run |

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

Open: no result yet. The forecast written before the runs is in `docs/th_coupling.md`,
section 8.

## 5. Not done, not determined

- The points of `neacrp-coupled.md`, section 10, hold here as well: the published values are
  second-hand, and which rod the reference's centre temperature belongs to was not determined.
- B2 on r = 8 was run once, with the internal solver only. It was not repeated, and no other
  adapter was run on this mesh.
- No run with 2 x 2 thermal channels per assembly was made on r = 8.
