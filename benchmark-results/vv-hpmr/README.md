# HP-MR microreactor: behavioural verification

The primary artifact is [vv-hpmr.pdf](vv-hpmr.pdf) (9 pages): absorber-area
exactness (centroid raster vs polar volume mixing), 2-D mesh ladders of k and
all-drum worth, worth curves against drum angle, single-drum symmetry, 3-D
extrusion and the unstructured-wedge cross-check, hanging-node local
refinement, pin-resolved assembly geometry, cell / pin power maps, and the
11-group reconstructed pin powers against the committed pin-resolved S_N
reference (`garnet/benchmarks/data/hpmr_pin_power_sn_r16.npz`), their
orientation on a drum state without symmetry (`asym1`, against its own S_N
reference since 2026-12-07; the earlier pin-resolved diffusion reference is
kept as a comparison column), and the per-group form functions with fixed-k
fuel-zone SPH (Kumar et al. 2026) against the net-absorption S_N reference
(`hpmr_pin_power_sn_r16_net.npz`), with what in that workflow is circular,
including the footprint orientation on `asym1`. SPH-DF and interpolation
between drum angles are not in this report yet: see "Open investigations" in
`../vv-common/REVIEW_QUEUE.md`. Placeholder 2-group data (behaviour
only); the pin maps use the vendored 11-group library.

```bash
make PYTHON=python                        # figures, tables and PDF from data/
make data PYTHON=python                   # rerun every section (~30 min, one thread)
python run_cases.py ladder2d worth        # or a subset of sections
```

Sections of `run_cases.py` -> `data/<section>.json`: absorber, ladder2d,
worth, symmetry, threed, unstructured3d, localrefine, assembly, powermap, pinref (~1 min),
orient (~1 min), kumar (~20 s), kumarasym (~20 s). orient and kumarasym were
rerun on 2026-12-07 (S_N asym1 reference); the other sections keep their earlier data.

Tests covered: `tests/benchmarks/test_hpmr.py`, `test_hpmr_3d_mesh.py`,
`test_local_refine.py`, `tests/verification/test_drum_absorber.py`,
`test_hpmr_assembly_pin_power.py`, `test_hpmr_zones.py`.
