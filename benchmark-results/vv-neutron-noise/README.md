# Neutron noise: point kinetics, FEMFFUSION and localization

The primary artifact is [vv-neutron-noise.pdf](vv-neutron-noise.pdf): the
frequency-domain `NoiseSolver` against the exact zero-power transfer function
(1e-3 Hz to 10 kHz; diffusion, SP3, SP5; 1 and 6 delayed families; Cartesian
and triangular), against FEMFFUSION's 1D two-group noise case (diffusion and
SP3, 60 to 480 cells), and the global-to-local transition on TWIGL.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun the cases on CPU (about 20 s)
```

- `run_cases.py` -> `data/transfer.json`, `data/femffusion.json`, `data/localization.json`
- `make_figures.py` -> `figures/`, `tables/`

Tests covered: `tests/validation/test_noise_point_kinetics.py`,
`tests/validation/test_noise_femffusion.py`.
