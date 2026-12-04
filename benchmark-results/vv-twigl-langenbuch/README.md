# TWIGL 2D and Langenbuch/LMW 3D kinetics

The primary artifact is [vv-twigl-langenbuch.pdf](vv-twigl-langenbuch.pdf):
TWIGL static eigenvalue and step/ramp power against Hageman & Yasinsky
(mesh and time-step ladders, BE vs BDF2, Model-API path), and the Langenbuch
3D core: static k against FEMFFUSION's FE3 limit and the rod-bank transient.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 20-30 min on one CPU thread)
```

- `run_cases.py [twigl] [langenbuch]` -> `data/twigl.json`, `data/langenbuch.json`
- FEMFFUSION reference: `../garnet-vs-femffusion/data/reference/langenbuch3d.json`

Tests covered: `tests/validation/test_twigl_langenbuch.py`, `tests/validation/test_model_twigl.py`.
