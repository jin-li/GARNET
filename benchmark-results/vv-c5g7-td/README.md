# C5G7-TD 2D kinetics exercises

The primary artifact is [vv-c5g7-td.pdf](vv-c5g7-td.pdf): the unit-test
acceptance checks with their measured values, static worths of all 17 cases,
selected 4 s traces and a time-step check, pin-cell homogenized at one cell
per pin. No published C5G7-TD trace is stored in the repository, so the
report is behavioural and self-convergence evidence only.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 30 min on one CPU thread)
```

Tests covered: `tests/validation/test_c5g7_td.py`.
