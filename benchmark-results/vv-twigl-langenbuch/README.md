# TWIGL 2D and Langenbuch/LMW 3D kinetics

The primary artifact is [vv-twigl-langenbuch.pdf](vv-twigl-langenbuch.pdf):
TWIGL static eigenvalue and step/ramp power against Hageman & Yasinsky
(mesh and time-step ladders, BE vs BDF2, Model-API path), and the Langenbuch
3D core: static k against FEMFFUSION's FE3 limit and the rod-bank transient on
20/10/5/2.5 cm cells against the QUANDRY trace (mesh limit of the peak
1.7257 +- 0.0069; converged GARNET +3.3 % above QUANDRY at 20 s, +1.9-2.5 % at
40-60 s, gap unexplained).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 20-30 min on one CPU thread)
```

- `run_cases.py [twigl] [langenbuch]` -> `data/twigl.json`, `data/langenbuch.json`
- `run_fine_mesh.py` (GH200, `slurm/stage_and_submit_langenbuch_fine.sh`) ->
  `data/fine-mesh-20261204/lmw-r{2,4,8}-dt{0.25,0.1}.json` + `PROVENANCE.txt`;
  `make_figures.py` writes the Richardson extrapolation to `richardson.json` there
- `data/test-pin-20261204.json`: values pinned in `test_langenbuch_transient_shape`
  and the deliberate-break results
- FEMFFUSION reference: `../garnet-vs-femffusion/data/reference/langenbuch3d.json`

Tests covered: `tests/benchmarks/test_twigl_langenbuch.py`, `tests/benchmarks/test_model_twigl.py`.
