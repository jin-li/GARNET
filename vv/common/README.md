# Shared scaffold for the V&V reports

Most record folders (`vv/<category>/<record>/`) are LaTeX-rendered reports built
the same way (template: [`../verification/analytic/analytic-diffusion/`](../verification/analytic/analytic-diffusion/)):

| File | Role |
|---|---|
| `run_cases.py` | computes the cases with garnet and writes `data/*.json` with `vvtools.provenance()` (date, commit, host, versions) |
| `make_figures.py` | `data/` -> `figures/*.pdf|png`, `tables/*.tex`, `tables/numbers.tex` (number macros used in the text) |
| `report.tex` | `\usepackage{../../common/garnetvv}` (`../../../common/garnetvv` under `verification/*`); tables and plots first, little prose |
| `Makefile` | `REPORT := <name>` (the folder name) + `include ../../common/report.mk` (one more `../` under `verification/*`) |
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

## Index

The catalogue of all records (validation, verification by reference type, and
method/performance studies, with PDFs, tests, status and dates) is
[../README.md](../README.md). Open items and the review/rerun queue: [../OPEN.md](../OPEN.md).
Unfinished SVEA-96 Optima2 work: [SVEA_OPTIMA2_STATUS.md](SVEA_OPTIMA2_STATUS.md).
