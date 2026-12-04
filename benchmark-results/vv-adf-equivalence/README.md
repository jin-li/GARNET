# ADF and reference-equivalence verification

The primary artifact is [vv-adf-equivalence.pdf](vv-adf-equivalence.pdf):
Cartesian assembly discontinuity factors (ADFs) and reference-factor
equivalence on analytical one- and two-group slabs, the Dall'Osso (PHYSOR
2014) slab, the Bernal 3D benchmark (provisional map) and C5G7 UO2/MOX
colorsets, plus the unit-test record of the eight related test files.

```bash
make PYTHON=python        # figures, tables and PDF from data/ and ../adf-gh200/
make data PYTHON=python   # rerun everything on CPU (about 5 minutes, one thread)
python run_cases.py bernal colorset   # or only some sections (slabs dallosso bernal colorset pytest)
```

- `run_cases.py` -> `data/slab1g.json`, `slab2g.json`, `dallosso.json`,
  `bernal.json`, `colorset_s2.json` (fresh s = 2 colorset rerun), `pytest.xml`
- stored inputs read by `make_figures.py`: `../adf-gh200/colorset-cpu-s2-s4.json`,
  `colorset-cpu-s8-s16.json`, `contrast-r6-cpu.json` (CPU, 28 October 2026)
- `report.tex` uses `../vv-common/garnetvv.sty`

Headline: reference factors reproduce the analytical and fine references to
round-off wherever a positive factor exists; Dall'Osso differs from the paper
by -862 pcm independently of the mesh (input interpretation unresolved);
Bernal uses an unverified map; isolated-assembly C5G7 ADFs give no general
benefit on the two-point stencil.

Tests covered: `tests/verification/test_adf_slab_reference.py`,
`test_dallosso_adf_reference.py`, `test_cartesian_adf.py`,
`test_colorset_adf.py`, `test_equivalence.py`, `test_mixing.py`,
`test_griffin_xs.py`, `test_form_functions.py`. GPU cases (14) skip without
CUDA; the GH200 campaign in `../adf-gh200/` has not been run.
