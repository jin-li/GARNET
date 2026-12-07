# Takeda model 1: GARNET 2D/1D against MPACT on equal terms

The primary artifact is [takeda-2d1d-mpact.pdf](takeda-2d1d-mpact.pdf). It
compares GARNET's 2D/1D solver (planar S_N on triangular prisms, isotropic
axial leakage, finite-difference diffusion or SP3 axially) with MPACT's
published 2D/1D results on Takeda model 1. Both codes use the same benchmark
data, MPACT's quadrature and the same axial closures. Accuracy is judged
against the Takeda–Ikeda Monte Carlo reference (±60 pcm). Mesh-converged,
GARNET gives −749 pcm (SP3) and −1258 pcm (diffusion), against MPACT's −736
and −1238. The report also covers mesh, quadrature and region-flux
convergence, the voided case, an axial finite-difference diagnosis on
GARNET's Cartesian solvers, a full 3D S_N cross-check, and the cost on one
GH200.

Rebuild the figures, tables and PDF from the stored data with:

```bash
cd benchmark-results/takeda-2d1d-mpact
make PYTHON=python   # an interpreter with numpy, matplotlib and garnet's dependencies
```

Inputs and generated assets:

- `data/2d1d/*.json`: 40 GARNET 2D/1D records (`tools/bench_takeda.py run 2d1d`;
  GH200 jobs 348801–348804, 351252, 358586, 358587);
- `data/3d/*.json`: eight full 3D S_N records (`tools/bench_takeda.py run 3d`);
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
[docs/sn_2d1d_solver.md](../../docs/sn_2d1d_solver.md).
