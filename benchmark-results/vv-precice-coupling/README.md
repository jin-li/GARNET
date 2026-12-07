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
`time-rollback-coupling`, not on `main`.

GH200 run of the HP-MR test (2026-12-07): `data/hpmr-gh200-20261207/`, 6/6
passed in 68 s (gmerlin7 gh-hourly, NVIDIA GH200, job 639457, preCICE 3.5.0
built from source in `envs/precice-aarch64`, CuPy 13.6), staged from HEAD
07391bf plus uncommitted docstring/record edits that do not touch the coupling
path (listed in its PROVENANCE.txt). The participants and the internal driver
run with device "auto", i.e. on the GPU when CuPy finds one; the log does not
print the device. Same results as the CPU record: 33 iterations in both
couplings (2-D and 3-D), max |dk| between the preCICE and the internal
coupling 4.9e-13 (2-D) / 5.0e-13 (3-D), T_max lockstep <= 4.9e-10 K (in and
out); final k equal to the CPU run to 12 decimals in 2-D, 4e-12 in 3-D. In the
PDF (section "GH200 run", rebuilt 2026-12-07).
