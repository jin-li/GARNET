# ADF and reference-equivalence verification

The primary artifact is [adf-equivalence.pdf](adf-equivalence.pdf):
Cartesian assembly discontinuity factors (ADFs) and reference-factor
equivalence on analytical one- and two-group slabs, the Dall'Osso (PHYSOR
2014) slab, the Bernal 3D benchmark (map corrected 2026-12-07, records being rerun) and C5G7 UO2/MOX
colorsets, plus the unit-test record of the eight related test files.

```bash
make PYTHON=python        # figures, tables and PDF from data/ and ../../../studies/adf-gh200/
make data PYTHON=python   # rerun everything on CPU (about 5 minutes, one thread)
python run_cases.py bernal colorset   # or only some sections (slabs dallosso bernal colorset pytest)
python run_bernal_ladder.py 16        # Bernal ladder past r = 6, one refinement per call ([tight] = tolerance check)
```

- `run_bernal_ladder.py <r> [tight]` -> `data/bernal_ladder/r<r>.json` (r = 7, 8, 10, 12, 14, 16 run
  2026-12-05; `r7_tight.json` = tolerance check), merged into the Bernal table/figure by `make_figures.py`
- `run_cases.py` -> `data/slab1g.json`, `slab2g.json`, `dallosso.json`,
  `bernal.json`, `colorset_s2.json` (fresh s = 2 colorset rerun), `pytest.xml`
- stored inputs read by `make_figures.py`: `../../../studies/adf-gh200/colorset-cpu-s2-s4.json`,
  `colorset-cpu-s8-s16.json`, `contrast-r6-cpu.json` (CPU, 28 October 2026)
- `report.tex` uses `../../../common/garnetvv.sty`

Headline: reference factors reproduce the analytical and fine references to
round-off wherever a positive factor exists; Dall'Osso reproduces the paper's
Table 2 (k +6.9 pcm, node powers 0.0006) with the high-Pu MOX inside, the
opposite of the labels in the paper's Fig. 2 (paper internally inconsistent,
re-read 2026-12-07);
Bernal: the map was checked against the paper on 2026-12-07 and corrected (the four inner corners are
reflector, not fuel); the Bernal numbers below and in the PDF are still from the OLD map and are stale
until the rerun (`slurm/stage_and_submit_bernal_ladder.sh`); isolated-assembly C5G7 ADFs give no general
benefit on the two-point stencil.

Tests covered: `tests/verification/test_adf_slab_reference.py`,
`test_dallosso_adf_reference.py`, `test_cartesian_adf.py`,
`test_colorset_adf.py`, `test_equivalence.py`, `test_mixing.py`,
`test_griffin_xs.py`, `test_form_functions.py`. GPU cases (14) skip without
CUDA; the GH200 campaign in `../../../studies/adf-gh200/` has not been run.

## Bernal: map checked against the paper (2026-12-07) -- records below STALE

Bernal-García et al. 2016 (local copy `dev-refs/Bernal-Garcia_2016_ANE97_ADF.pdf`)
was read on 2026-12-07. Table 1 (cross sections and ADFs), section 3.1 (1170
nodes of 20 cm, 10 levels, material 4 at the bottom and 5 at the top, zero-flux
boundaries, lateral ADFs only) and the PARCS / VALKIN eigenvalues (1.041186 /
1.040374) match the example. The map did not: Fig. 8 (assembly power errors)
shows the fuel region as 9 x 9 nodes WITHOUT its four corners, and the top face
of Fig. 5 shows those inner corners (a, b) = (4, 4) as material 6, where the
example had fuel material 2 (32 of 1170 nodes), and the front corner of Fig. 5
shows the centre column 6 levels tall (two material-3 nodes under it), where
the example had 7. The axis columns (4 levels) agree; (2,2) is read as 6
levels from the perspective of Fig. 6 only. Fixed as `paper_map()`
(`provisional_map()` kept as the record of the old one), pinned by
`test_bernal_map_matches_the_paper`.

Paper map, ADF off / on vs VALKIN (local CPU, 2026-12-07): r = 4 -106.9 / -273.1,
r = 5 -84.6 / -264.7, r = 6 -65.2 / -254.2 pcm. **Open:** with ADFs the estimated
converged k is about -205 pcm from VALKIN and -286 from PARCS, outside every
k the paper publishes (VALKIN, PARCS and its own FVM, 1.0398-1.0412); the same
geometry without ADFs (+11 / -70) or with the (2,2) column one level shorter
(+24 / -58) fits them. Analysis and sensitivities: `docs/bernal_adf_benchmark.md`,
"Consistency with the published eigenvalues". The ladder past r = 6 and the PDF
still have to be rerun (`slurm/stage_and_submit_bernal_ladder.sh`, merlin7 CPU);
until then everything below and the Bernal part of the PDF belong to the old map.

## Bernal ladder past r = 6 (2026-12-05, OLD map) -- superseded

The core map is still the figure-based reconstruction, unchecked against
Bernal-García et al. 2016 (paper to be supplied by the user), so every number
here is provisional. Delta = 1e5 (k - k_ref), absolute (the report previously
quoted relative differences, which are ~4 % smaller). ADF off / on vs VALKIN
1.040374: r = 7 +67.7 / -130.3, r = 8 +79.1 / -123.1, r = 10 +94.5 / -113.0,
r = 12 +104.0 / -106.6, r = 14 +110.1 / -102.4, r = 16 +114.2 / -99.6 pcm
(ADF worth -198.0 ... -213.8 pcm). Monotone past r = 4, observed order rising
towards 2 (three-point fit 12-14-16: p = 1.72 off, 1.65 on, 1.86 worth).
Richardson limits (12-14-16 fit and p = 2 from 14-16): ADF off +127.6 to
+130.1 pcm, ADF on -90.3 to -88.0 pcm vs VALKIN (-171.5 to -169.2 vs PARCS),
worth -218.2 to -217.9 pcm; remaining error at r = 16 about 16 / 12 / 4.5 pcm.
The coarse triples 3-6-12 (non-monotone) and 4-8-16 (p < 1) are pre-asymptotic.
r = 7 at tol_k 1e-10 / tol_source 1e-9 moves k by <= 1.5e-9: the drift is
discretisation, not iteration error. Cost (one thread, loaded host): r = 16
4.8 M cells, 36 outers / 2039 inners (ADF on), 52 min off + on, 4.0 GB peak
RSS; whole ladder ~1.4 h. PDF rebuilt (7 pp).
