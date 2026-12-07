# Anisotropic scattering in the triangular S_N solver

The primary artifact is [sn-anisotropic-vv.pdf](sn-anisotropic-vv.pdf) (17
November 2026, branch SPH-dev, built with pandoc from `report.md`).
`TriSNTransportSolver(scattering_order=L)` scatters anisotropically up to Legendre
order L. The note verifies it with:

- code-level identities: zero higher moments reproduce the isotropic solver, the
  two sweep engines agree, and an infinite medium keeps k = k_inf;
- the LA-13511 analytic criticality benchmarks (Sood et al. 1999): bare cylinders
  and slabs that are exactly critical, with linearly anisotropic or P2 scattering;
- an independent 1-D discrete-ordinates reference.

Reference type: analytic (exactly critical) and an independent solver, so this is
verification.

```bash
make PYTHON=python    # needs pandoc and a TeX with booktabs/geometry (see Makefile)
```

Tests covered: `tests/verification/test_tri_sn_anisotropic.py`,
`tests/verification/test_tri_sn_sood.py`. Isotropic S_N verification:
[vv-sn-transport](../vv-sn-transport/).

Index of all records: [../README.md](../README.md).
