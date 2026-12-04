# HP-MR microreactor: behavioural validation

The primary artifact is [vv-hpmr.pdf](vv-hpmr.pdf) (6 pages): absorber-area
exactness (centroid raster vs polar volume mixing), 2-D mesh ladders of k and
all-drum worth, worth curves against drum angle, single-drum symmetry, 3-D
extrusion and the unstructured-wedge cross-check, hanging-node local
refinement, pin-resolved assembly geometry, and cell / pin power maps.
Placeholder 2-group data (behaviour only); the pin map uses the vendored
11-group library.

```bash
make PYTHON=python                        # figures, tables and PDF from data/
make data PYTHON=python                   # rerun every section (~30 min, one thread)
python run_cases.py ladder2d worth        # or a subset of sections
```

Sections of `run_cases.py` -> `data/<section>.json`: absorber, ladder2d,
worth, symmetry, threed, unstructured3d, localrefine, assembly, powermap.

Tests covered: `tests/validation/test_hpmr.py`, `test_hpmr_3d_mesh.py`,
`test_local_refine.py`, `tests/verification/test_drum_absorber.py`,
`test_hpmr_assembly_pin_power.py`, `test_hpmr_zones.py`.
