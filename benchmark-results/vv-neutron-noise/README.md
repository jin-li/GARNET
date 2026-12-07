# Neutron noise: point kinetics, FEMFFUSION and localization

The primary artifact is [vv-neutron-noise.pdf](vv-neutron-noise.pdf): the
frequency-domain `NoiseSolver` against the exact zero-power transfer function
(1e-3 Hz to 10 kHz; diffusion, SP3, SP5; 1 and 6 delayed families; Cartesian
and triangular), against FEMFFUSION's 1D two-group noise case (diffusion and
SP3, 60 to 960 cells; diffusion also against FEMFFUSION refined to 120/240/480
elements, showing joint second-order convergence), and the global-to-local
transition on TWIGL.

Added 2026-12-07 (PDF section "Joint convergence against refined FEMFFUSION (SP3)"): SP3 against FEMFFUSION's Full_SPN input
refined to 60/120/240/480 elements (`refined_sp3_reference`, merlin7 job
11927775): joint second order down to 240 cells (group-1 mesh-matched L2
3.30e-3/8.41e-4/2.29e-4/9.66e-5), then a ~8e-5 floor that is a uniform phase
offset of 7.9e-5 rad (not diagnosed). FEMFFUSION's refined Full_SPN static-flux
printout is defective (2^-r times a one-sided sub-element value), so the
comparison normalizes through its power block. Test:
`test_femffusion_1d_2group_sp3_noise_joint_convergence`; details in
`garnet/benchmarks/femffusion_noise.py`. The SPN ladder of
`data/femffusion_spn_ladder.json` stays as the record of why that input was
not used.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun the cases on CPU (about 35 s)
```

- `run_cases.py` -> `data/transfer.json`, `data/femffusion.json`, `data/localization.json`
  (reads `data/femffusion_spn_ladder.json`, FEMFFUSION's SPN ladder collected
  from `results/femffusion-refs/out/noise/`)
- `make_figures.py` -> `figures/`, `tables/`

Tests covered: `tests/benchmarks/test_noise_point_kinetics.py`,
`tests/benchmarks/test_noise_femffusion.py`.
