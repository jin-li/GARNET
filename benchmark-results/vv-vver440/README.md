# VVER-440 2D: triangular-mesh diffusion against FEMFFUSION

The primary artifact is [vv-vver440.pdf](vv-vver440.pdf): the Chao–Shatilla
VVER-440 core on body-fitted triangles (refine 1–8), k against the converged
FEMFFUSION diffusion reference 1.003441 (FE degree 3–5 / refinement ladder of
2026-12-04 in `data/femffusion_ladder.json`; the former 1.00349 was the
unrefined FE3 run, 4.9 pcm high), assembly-power self-convergence maps, the
60-degree map symmetry and the bulk +0.1$ transient of the test suite. The
FEMFFUSION Gmsh-mesh cases run only when a FEMFFUSION checkout is found
(`tests/_femffusion.py`).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (a few minutes, one thread)
```

Test covered: `tests/benchmarks/test_vver440.py`.
