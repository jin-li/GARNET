# Reflected slab: exact one-group eigenvalue and flux

The primary artifact is [vv-reflected-slab.pdf](vv-reflected-slab.pdf): the
one-group reflected slab (Lamarsh Ch. 7) on an 8-mesh ladder (9 to 1440
cells) against the exact transcendental eigenvalue and the exact cos/sinh flux,
plus the `garnet.Model` route against the low-level solver.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (seconds)
```

Test covered: `tests/validation/test_reflected_slab.py`.
