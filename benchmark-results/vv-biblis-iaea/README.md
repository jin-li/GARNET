# BIBLIS-2D and IAEA-3D diffusion benchmarks

The primary artifact is [vv-biblis-iaea.pdf](vv-biblis-iaea.pdf): mesh
ladders of k and assembly/node powers. BIBLIS (published cross sections, the
default since 2026-12-04) k against the published 1.02511 and assembly powers
against the published PANIC map (Cherezov et al., Ann. Nucl. Energy 206 (2024)
110575, Fig. 2), plus FEMFFUSION's material-1 Sigma_a2 (`xs="femffusion"`)
against FEMFFUSION's FE3 limit 1.025258; IAEA-3D k and node powers against the FEMFFUSION FE3
reference of `../garnet-vs-femffusion/data/reference/iaea3d.json`, with the
fine meshes (r = 6..28) taken from that study's stored GH200 records.

```bash
make PYTHON=python        # figures, tables and PDF from data/ and the stored GH200 records
make data PYTHON=python   # rerun BIBLIS (r <= 32) and IAEA (r <= 4) on CPU, a few minutes
# one family only: OMP_NUM_THREADS=1 PYTHONPATH=../.. python run_cases.py biblis   (~1 min)
```

Test covered: `tests/validation/test_biblis_iaea.py`.
