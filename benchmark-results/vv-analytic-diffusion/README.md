# Analytic verification: diffusion, SP3 and conduction

The primary artifact is [vv-analytic-diffusion.pdf](vv-analytic-diffusion.pdf):
mesh-refinement ladders of every structured and unstructured diffusion
discretisation (Cartesian, SP3, r-z, tri-z, hexahedra, skewed and jittered
triangles) against closed-form bare-reactor eigenvalues, the exact invariants
(reflective = k_inf, inert axis, cross-solver equality), and the sinked-slab
conduction solution.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun the cases on CPU (about 1 minute)
```

- `run_cases.py` -> `data/ladders.json`, `data/invariants.json`, `data/conduction.json`
- `make_figures.py` -> `figures/`, `tables/`
- `report.tex` uses `../vv-common/garnetvv.sty`

Tests covered: `tests/verification/test_diffusion_analytic.py`,
`test_sp3_analytic.py`, `test_cylindrical.py`, `test_tri_prisms.py`,
`test_mesh_skewed.py`, `test_unstructured_mesh.py`, `test_conduction.py`.
