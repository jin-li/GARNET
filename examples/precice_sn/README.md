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

## preCICE on the cluster

Two project environments (gitignored, one-time installs, re-used by every run):

| nodes | environment | made by | contents |
|---|---|---|---|
| login, merlin7 CPU (x86_64) | `envs/precice` | `tools/cluster/install_precice_env.sh` (conda-forge, ~5 min) | preCICE 3.5, pyprecice, numpy, scipy, pytest |
| gmerlin7 GH200 (aarch64) | `envs/precice-aarch64` | `tools/cluster/build_precice_aarch64.sh`, **on a GH200 node** (~25 min) | the same, preCICE built from source (conda-forge has no aarch64 preCICE), + cupy 13.6 / CUDA 12.6 |

The participants solve on the GPU with `GARNET_TEST_DEVICE=gpu` (default
`cpu`); the validation tests pass it through:

```bash
# merlin7 CPU node
PYTHONPATH=. GARNET_TEST_DEVICE=cpu envs/precice/bin/python -m pytest tests/validation/test_precice_sn_*.py
# GH200 node
PYTHONPATH=. GARNET_TEST_DEVICE=gpu envs/precice-aarch64/bin/python -m pytest tests/validation/test_precice_sn_*.py
```

Both pass (2026-12-03): 5 tests in ~7 min on a CPU node, ~20 min on a GH200 —
the toy (12x12 mesh) is pure overhead on the GPU (a CUDA context and kernel
compilation per participant process, launch latency per tiny solve); the GPU
run shows the coupling works there, not that it is faster. The tests and
`run.sh` give each participant one thread (OMP / OpenBLAS / MKL): with the
node's default (16) the two participants oversubscribe it (CPU: 1211 s vs 435 s).
