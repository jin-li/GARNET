# ANL-7416 Problem 8-A1 (r-z kinetics)

The primary artifact is [vv-anl7416-8a1.pdf](vv-anl7416-8a1.pdf): initial
eigenvalue and frozen ramp worth against the book's solutions on refined
meshes, the power trace against Exhibit A, the re-derived vertex-centred scheme
of the reference codes (`dev-refs/anl8a1_vertex_scheme.py`), time-step
sensitivity and the non-symmetric divergence-form operator.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 20 min on one CPU thread)
```

The refine-8 transient (54k cells) is not rerun; its trace is quoted from
`garnet/benchmarks/anl_bss8.py`.

Tests covered: `tests/validation/test_anl7416_8a1.py`.
