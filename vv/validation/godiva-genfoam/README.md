# Godiva with GeN-Foam's S_N data (validation: critical experiment)

The primary artifact is [godiva-genfoam.pdf](godiva-genfoam.pdf) (26 November
2026). It replicates GeN-Foam's `Godiva_SN` tutorial: the bare HEU sphere Godiva
(R = 8.7407 cm), a critical experiment (k = 1.000). GARNET solves it with
GeN-Foam's own 23-group P2 data, read in place by `garnet.genfoam`:

- 1D spherical S_N, extrapolated in mesh and angle, gives the k of the data.
  Its gap to the experiment comes from the 23-group data, not from either solver.
- 3D triangular-prism S_N with P2 scattering, extrapolated over five meshes
  (12,216 to 501,906 prisms), agrees with the 1D value.
- GeN-Foam's tutorial value is first-order discretization error.

Reference: the critical experiment, so this record counts as **validation**. The
comparison with GeN-Foam's own k is code-to-code verification.

```bash
make PYTHON=python    # figures, tables and PDF from data/ (no recomputation)
```

Data: `data/godiva_1d.json` (`tools/godiva_1d.py ND OUT`) and `data/3d/*.json`
(`tools/godiva_3d.py ND h ...` on GH200 via `slurm/run_garnet_gh.sh`), where `ND`
is the tutorial's `nuclearData` (not stored in this repository). See the
report's Reproduction section.

Tests: there is no Godiva test. `tests/verification/test_genfoam.py` checks the
GeN-Foam nuclear-data reader; it reads the real Godiva file only when
`GARNET_GENFOAM_NUCLEARDATA` points to it.

Index of all records: [../../README.md](../../README.md).
