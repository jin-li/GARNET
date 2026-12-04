# BIBLIS-2D and IAEA-3D diffusion benchmarks

The primary artifact is [vv-biblis-iaea.pdf](vv-biblis-iaea.pdf): mesh
ladders of k and assembly/node powers. BIBLIS k against the FEMFFUSION FE3
limit 1.025258 (powers against GARNET's finest mesh: no reference assembly
powers are stored); IAEA-3D k and node powers against the FEMFFUSION FE3
reference of `../garnet-vs-femffusion/data/reference/iaea3d.json`, with the
fine meshes (r = 6..28) taken from that study's stored GH200 records.

```bash
make PYTHON=python        # figures, tables and PDF from data/ and the stored GH200 records
make data PYTHON=python   # rerun BIBLIS (r <= 32) and IAEA (r <= 4) on CPU, a few minutes
```

Test covered: `tests/validation/test_biblis_iaea.py`.
