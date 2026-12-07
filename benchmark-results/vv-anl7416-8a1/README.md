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

The refine-8 transient (53,760 cells) is not part of `make data`; the first
edition quoted its trace from the comment in `garnet/benchmarks/anl_bss8.py`
(written 2026-07-17, 171d25f). **Recomputed 2026-12-04** by
`run_refine8.py` (`OMP_NUM_THREADS=2 PYTHONPATH=../.. python run_refine8.py`,
same call as `run_cases.py`: BE, dt 0.02 s, 200 steps, CPU) at commit
`409c1e3` (other agents' uncommitted edits in `garnet/benchmarks/` and in
`garnet/transient.py`'s SDP1/SDPN solvers were present; neither is on this
diffusion path): 16.5 min wall, 962,458 inner iterations, k0 = 0.867195.
It reproduces the quoted 3-digit trace to ≤ 0.0009 in P/P0 (≤ 0.05 %) at every
Exhibit A time; P(4 s) = 2.8873 (quoted 2.887, Exhibit A 2.659, +8.6 %).
Record: `data/transient-refine8.json` (provenance, full trace, inner
iterations, stored values). The PDF now plots and tabulates the recomputed
trace (two Exhibit A deviations move by 0.1 % in the last digit: +0.5→+0.6 %
at 0.4 s, +3.9→+4.0 % at 1.2 s); conclusions unchanged.

Tests covered: `tests/benchmarks/test_anl7416_8a1.py`.
