# Coupling through preCICE: test inventory and stored records

The primary artifact is [vv-precice-coupling.pdf](vv-precice-coupling.pdf).
pyprecice exists only in the cluster environments (`envs/precice`,
`envs/precice-aarch64`), so nothing is computed here: `run_cases.py` parses
the stored records into `data/records.json`.

```bash
make PYTHON=python        # tables, figure and PDF from data/
make data PYTHON=python   # re-parse the stored records
```

Sources: `results/precice-validation/` (S_N toy tests, CPU and GH200, jobs
11830821, 11831416, 498177), `results/full-suite/*/task7.xml`
(`test_coupled_precice.py`: skipped, no pyprecice), `docs/coupling.md` section 6
(archived HP-MR lockstep numbers), and `data/hpmr-20261204/`: the first
recorded pass of `test_coupled_precice.py` (6/6, merlin7 CPU cn014, job
11858160, preCICE 3.5.0), copied from `results/precice-hpmr/` (JUnit, pytest
log, provenance, participant CSV traces and preCICE logs). `make_figures.py`
reads that directory directly. The S_N preCICE tests live on branch
`time-rollback-coupling`, not on `main`. There is no GH200 preCICE run of the
HP-MR test yet.
