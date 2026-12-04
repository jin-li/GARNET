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
(archived HP-MR lockstep numbers). The S_N preCICE tests live on branch
`time-rollback-coupling`, not on `main`. `test_coupled_precice.py` has no
stored passing record; see the report's review notes.
