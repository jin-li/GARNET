# Transient kinetics verification

The primary artifact is [vv-transient-kinetics.pdf](vv-transient-kinetics.pdf):
temporal convergence of BE, Crank-Nicolson and BDF2-6 (uniform and graded
start) against exact infinite-medium kinetics (Radau, matrix exponential),
adaptive BDF error/work against rtol, delayed spectra against exact and dense
references, interior-event restarts, space-time diffusion/SDP1/SDP3 against
point kinetics, equilibrium of unperturbed transients, IQS accuracy against a
full coupled transient, and the slow-step convergence fixes (audit O12/O13).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun every section on CPU (about 10 minutes, one thread)
```

- `run_cases.py [section ...]` -> `data/<section>.json` (ode, ramp, step,
  adaptive, spectra, dense, events, pk, pkfloor, equilibrium, iqs, slowstep); problems
  are imported from the unit tests below
- `make_figures.py` -> `figures/`, `tables/`
- `report.tex` uses `../vv-common/garnetvv.sty`

Tests covered: `tests/verification/test_kinetics_reference.py`,
`test_transient_point_kinetics.py`, `test_timescheme.py`,
`test_delayed_spectra.py`, `test_transient_spn_equilibrium.py`,
`test_quasistatic_accuracy.py` (tabulated); `test_transient_events.py`,
`test_quasistatic.py`, `test_multigroup_step.py` (exact identities, not
tabulated).
