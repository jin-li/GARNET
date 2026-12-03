# Steady S_N <-> conduction coupling through preCICE: tight vs loose

Two participants on the small problem of `garnet.benchmarks.sn_thermal_toy`
(2-D triangular S_N eigenvalue with zone-wise temperature feedback; steady
conduction with a volumetric sink). Both run `garnet.coupling_backends.PreciceAdapter`
on a pseudo-time stepper (`garnet.steady_steppers`); only the configuration
differs:

| config | scheme | what it shows |
|---|---|---|
| `precice-config-explicit.xml` | 40 `serial-explicit` windows | loose coupling, no rollback |
| `precice-config-implicit.xml` | 1 `serial-implicit` window, exactly 22 iterations, no acceleration | tight coupling with rollback; bit-identical to the first 22 explicit windows |
| `precice-config-implicit-relaxed.xml` | 1 window, constant relaxation 0.5, relative convergence 1e-12 | a different iteration, the same fixed point |

```bash
bash examples/precice_sn/run.sh examples/precice_sn/precice-config-implicit.xml /tmp/precice-sn/implicit
```

needs a Python with pyprecice on `PATH` (conda-forge: `pyprecice numpy scipy`,
e.g. with micromamba: `micromamba create -p ENV -c conda-forge python=3.12
pyprecice numpy scipy pytest`). The comparison is
`tests/validation/test_precice_sn_steady.py`.

preCICE 3.5 notes: a relative convergence limit must be in [1e-12-ish, 1]
(1e-14 is rejected) and an absolute one positive; to force a fixed number of
iterations set `min-iterations` = `max-iterations`.

## Transient

`make_config.py OUT.xml {implicit|explicit} WINDOW N_WINDOWS [TOL]` writes the
configuration; the participants take `transient WINDOW` after their usual
arguments (see `tests/validation/test_precice_sn_transient.py`). From the
coupled steady state, a reactivity insertion in one fuel zone with transient
conduction: the explicit coupling drifts from the implicit one by an error
that halves with the window.

On the cluster, `envs/precice` (from `tools/cluster/install_precice_env.sh`,
x86_64: login and merlin7 CPU nodes) has pyprecice, numpy, scipy and pytest.
