# Takeda model 1: GARNET 2D/1D against MPACT on equal terms

The primary artifact is [takeda-2d1d-mpact.pdf](takeda-2d1d-mpact.pdf). It
compares GARNET's 2D/1D solver with MPACT's published 2D/1D results on Takeda
model 1. GARNET uses planar S_N, isotropic axial leakage, and diffusion or SP3
axially, in two forms:
- triangular prisms with finite-difference axial layers, for the
  axial-closure study;
- exact Cartesian cells with nodal 5 cm planes, on the benchmark's quarter
  core, which is MPACT's domain.

Both codes use the same benchmark data, MPACT's quadrature and the same axial
closures. Accuracy is judged against the Takeda–Ikeda Monte Carlo reference
(±60 pcm).

Results:
- **Mesh limit.** The Cartesian mesh limit is −727.7 pcm (SP3) and
  −1228.8 pcm (diffusion), against MPACT's −736 and −1238. Converged, GARNET
  is 8–9 pcm above MPACT. The earlier triangle extrapolation, −749 / −1258,
  was 21 / 29 pcm low.
- **Time to accuracy, quarter core** (GH200 job 1397684, median of 3 warm
  solves):
  - SP3 at 1.25 cm cells: −749.5 pcm in 1.93 s;
  - SP3 at 0.625 cm cells: −733.2 pcm in 6.44 s;
  - at these two points GARNET is 21.8 and 5.5 pcm from its own mesh limit.
- **MPACT's time** is 5.6 s on 500 Titan processors. Its timing scope and
  tolerances are not stated, so the times are context, not a speedup claim.

The report also covers mesh, quadrature and region-flux convergence, the
voided case, an axial finite-difference diagnosis on GARNET's Cartesian
solvers, a full 3D S_N cross-check, and the cost of the triangle runs on one
GH200.

Rebuild the figures, tables and PDF from the stored data with:

```bash
cd vv/validation/takeda-2d1d-mpact
make PYTHON=python   # an interpreter with numpy, matplotlib and garnet's dependencies
```

Inputs and generated assets:

- `data/2d1d/*.json`: 40 GARNET 2D/1D records (`tools/bench_takeda.py run 2d1d`;
  GH200 jobs 348801–348804, 351252, 358586, 358587);
- `data/3d/*.json`: eight full 3D S_N records (`tools/bench_takeda.py run 3d`);
- `data/cartesian_2d1d/*.json`: 22 Cartesian 2D/1D time-to-accuracy records:
  quarter and full core, case 2 at h = 2.5–0.15625 cm, case 1 at 1.25 cm.
  - They come from GH200 array job 1397684, run on commit cce7deb plus the
    quarter-core change.
  - They were written by `takeda_cart.py`, which is in this directory.
  - `data/cartesian_2d1d/PROVENANCE.md` has the job, the code checksums, the
    versions, the settings and the timing protocol;
- `data/cartesian_fd.json`: the Cartesian finite-difference check, written by
  `cartesian_fd_check.py` (CPU, a few minutes);
- `data/mpact_references.json`: the published MPACT values and the benchmark
  reference: Stimpson, Collins and Downar, "A 2-D/1-D transverse leakage
  approximation based on azimuthal, Fourier moments", NSE 185(2) (2017),
  Tables I–III ([OSTI 1344985](https://www.osti.gov/servlets/purl/1344985));
  Young, Collins and Martin, "2-D/3-D reactor analysis using orthogonal-mesh
  S_N with embedded 2-D method of characteristics", M&C 2017, Table III. Both
  checked against the full texts on 2026-12-02;
- `make_figures.py`: figures, tables and the number macros used in the text,
  including the mesh extrapolation;
- `report.tex`: LaTeX source;
- `figures/`, `tables/`: generated.

The solver itself is documented in
[docs/sn_2d1d_solver.md](../../../docs/sn_2d1d_solver.md).
