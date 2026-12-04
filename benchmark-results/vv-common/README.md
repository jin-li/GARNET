# Shared scaffold for the V&V reports

Every `benchmark-results/vv-*/` directory is one LaTeX-rendered report built
the same way (template: `../vv-analytic-diffusion/`):

| File | Role |
|---|---|
| `run_cases.py` | computes the cases with garnet and writes `data/*.json` with `vvtools.provenance()` (date, commit, host, versions) |
| `make_figures.py` | `data/` -> `figures/*.pdf|png`, `tables/*.tex`, `tables/numbers.tex` (number macros used in the text) |
| `report.tex` | `\usepackage{../vv-common/garnetvv}`; tables and plots first, little prose |
| `Makefile` | `REPORT := <name>` + `include ../vv-common/report.mk` |
| `README.md` | what the report shows, how to rebuild, which tests it covers |

```bash
make PYTHON=/path/to/python        # figures, tables and PDF from stored data
make data PYTHON=/path/to/python   # rerun the cases
```

`garnetvv.sty` uses only amsmath, amssymb, array, graphicx and url, which
exist on the Merlin login node and on a minimal TeX Live (hyperref is left out:
it needs etoolbox, which the WSL TeX Live lacks). `vvtools.py` holds the
palette, table writer, number macros, number formatting and observed-order
helper.

## Index (December 2026)

Review/rerun queue for everything below: [REVIEW_QUEUE.md](REVIEW_QUEUE.md)
(70 items: 7 H, 29 M, 34 L). Unfinished SVEA-96 Optima2 work:
[SVEA_OPTIMA2_STATUS.md](SVEA_OPTIMA2_STATUS.md).

**New verification reports (recomputed on CPU, `make data` reruns):**

| Report | Pages | Covers |
|---|---|---|
| [vv-analytic-diffusion](../vv-analytic-diffusion/vv-analytic-diffusion.pdf) | 4 | Cartesian/SP3/r-z/tri-z/unstructured convergence to analytic k; conduction |
| [vv-transient-kinetics](../vv-transient-kinetics/vv-transient-kinetics.pdf) | 10 | BE/CN/BDF orders vs Radau/expm, adaptive BDF, delayed spectra, events, IQS |
| [vv-sn-transport](../vv-sn-transport/vv-sn-transport.pdf) | 6 | LA-13511 spheres, SCB orders, DSA/CMFD, S_N adjoint, hybrid |
| [vv-eigen-solvers](../vv-eigen-solvers/vv-eigen-solvers.pdf) | 6 | Wielandt, Krylov, preconditioner, SPN/SDPN adjoints, perturbation |
| [vv-adf-equivalence](../vv-adf-equivalence/vv-adf-equivalence.pdf) | 6 | ADF slabs, Dall'Osso, Bernal, C5G7 colorsets |
| [vv-thermal-coupling](../vv-thermal-coupling/vv-thermal-coupling.pdf) | 5 | feedback, power edit, coupled fixed point, coupled transients |

**New validation reports:**

| Report | Pages | Covers |
|---|---|---|
| [vv-biblis-iaea](../vv-biblis-iaea/vv-biblis-iaea.pdf) | 4 | BIBLIS-2D, IAEA-3D (k, node powers) |
| [vv-vver440](../vv-vver440/vv-vver440.pdf) | 2 | VVER-440 2D on triangles |
| [vv-reflected-slab](../vv-reflected-slab/vv-reflected-slab.pdf) | 2 | one-group reflected slab, exact |
| [vv-twigl-langenbuch](../vv-twigl-langenbuch/vv-twigl-langenbuch.pdf) | 5 | TWIGL 2D, Langenbuch/LMW 3D kinetics |
| [vv-anl7416-8a1](../vv-anl7416-8a1/vv-anl7416-8a1.pdf) | 3 | ANL-7416 8-A1 r-z kinetics |
| [vv-c5g7-td](../vv-c5g7-td/vv-c5g7-td.pdf) | 3 | C5G7-TD exercises (behavioural) |
| [vv-hpmr](../vv-hpmr/vv-hpmr.pdf) | 6 | HP-MR drum worth, symmetry, 3-D, local refinement, pin power |
| [vv-hpmr-sph](../vv-hpmr-sph/vv-hpmr-sph.pdf) | 4 | SPH formulation, HP-MR SPH, SPH-DF |
| [vv-neutron-noise](../vv-neutron-noise/vv-neutron-noise.pdf) | 4 | noise vs point kinetics and FEMFFUSION |
| [vv-precice-coupling](../vv-precice-coupling/vv-precice-coupling.pdf) | 3 | preCICE tests (stored cluster records only) |

**Stored records rendered as PDFs (no reruns; `make` only):** adaptive-bdf-error-norm,
adaptive-bdf-order-selection, transient-step-convergence, hpmr-iqs-gh200,
hpmr-quasistatic-cpu, transient-sdpn-inner-solver, gpu-paths-gh200,
transient-numerics-assessment, exponential-prototype, exponential-second-order,
transient-acceleration. Not rendered: lra2d-bdf-cpu (no machine-readable data),
adf-gh200 (folded into vv-adf-equivalence).

**Pre-existing reports:** takeda-2d1d-mpact (on `2D-1D-transport-v2`),
lra2d-adaptive-bdf-report, godiva-genfoam, carreno2024-sdpn-vv,
garnet-vs-femffusion, sn-anisotropic-vv.
