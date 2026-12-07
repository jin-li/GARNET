# SP3 / SP_N with P3 scattering anisotropy against semi-analytic solutions

The primary artifact is [vv-sp3-semianalytic.pdf](vv-sp3-semianalytic.pdf).

Reference: Babcsány and Kis, *Semi-analytical methods for SP3 equations solver
verification including third-order scattering anisotropy*, Ann. Nucl. Energy
148 (2020) 107671 (open access, CC BY-NC-ND; local copy
`dev-refs/Babcsany-Semi-analytical-SP3.pdf`, untracked). One-group,
homogeneous slab / infinite cylinder / sphere, SP3 with scattering moments up
to P3, coupled Marshak vacuum, k-eigenvalue.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun the cases on CPU (about 2 min)
```

## What was added (2026-12-07)

- `garnet/benchmarks/sp3_semianalytic.py`: the paper's semi-analytic method
  (slab, cylinder, sphere: k, critical size, bucklings, phi0/phi2) and an
  independent slab P_N solution of any odd order (= SP_N in 1-D).
- `anisotropic_scattering=True` on `SP3EigenSolver`, `TriSP3EigenSolver`,
  the SPN family (SP1/SP5/SP7, `SPNEigenSolver`) and SDPN: every moment slot
  takes Sigma_l = Sigma_t - Sigma_s,l from the materials' `sigma_s_moments`
  (`Material.sigma_moment`; exact in one group, within-group moments only with
  several groups). Default off; isotropic/default runs are bit-identical
  (eight cases checked: k, iteration counts, flux hash).
- Coupled Marshak vacuum for the SP3 block on r-z grids, on request
  (`SP3EigenSolver(..., marshak_vacuum=True)`); the r-z default stays the
  per-moment Robin term (13 pcm low on the paper's cylinder, 99 pcm on the
  critical one).

## Results

| check | result |
|---|---|
| module vs paper | k = 1.17799 (slab 100 cm, cylinder R 77.453155, sphere R 101.711739); critical sizes 43.003868 / 33.791853 / 44.663923 cm to 1e-6; B1 = 3.0358e-2, B2 = 0.9270i; Capilla 0.652956; Appendix A amplitudes to 1e-5 |
| P3 slab vs U-form SP3 | equal to 1e-12 (Table 1 slab, Capilla) |
| GARNET SP3, critical slab | +3.076 / +0.775 / +0.194 / +0.0485 pcm at 100-800 cells; phi2 error 1.6e-2 -> 2.6e-4, phi0 2.7e-4 -> 5.2e-6 |
| GARNET SP3 r-z, critical cylinder | +1.247 / +0.313 / +0.078 / +0.0196 pcm; phi2 9.7e-3 -> 1.6e-4, phi0 8.8e-5 -> 1.6e-6 |
| GARNET SP3, paper's 1 m slab / R 77.45 cylinder | +0.024 / +0.009 pcm at 800 cells (k rounds to the published 1.17799) |
| GARNET SP3, Capilla (isotropic) | +0.041 pcm at 800 cells |
| GARNET SP1/SP5/SP7 vs slab P1/P5/P7 | second order, 0.024-0.090 pcm at 800 cells (critical slab and Capilla) |

Observed orders on the finest pair 1.99-2.00 (all cases). Deliberate breaks
at 800 cells (test bounds 0.1 / 0.05 pcm in k and 5e-4 / 3.5e-4 in phi2 for
slab / cylinder), worst ratio to a bound, slab / cylinder: P3 dropped
13x / 19x; P2 dropped 75x / 141x; both 64x / 126x; Sigma_3 taken from
Sigma_1 90x / 127x; per-moment Robin vacuum 2080x / 2960x; the correct
solver sits at 0.5x. An r-z Marshak face without its weight R misses the
critical cylinder by about 17 900 pcm.

Paper detail: Appendix A scales phi2 to max |phi2| = 1 on its own, so its
C/A is not the physical phi2/phi0 ratio (-6.534e-4 in every geometry).

Not covered: the sphere in GARNET (no spherical diffusion/SP_N grid); the
paper's Hébert hexagonal benchmark (numerical comparison only); multigroup
anisotropy (no reference); SDPN anisotropy has its slot structure proven
symbolically (`test_sdpn_derivation.py`) but no semi-analytic reference.

Tests covered: `tests/verification/test_sp3_semianalytic.py`,
`tests/verification/test_sdpn_derivation.py`
(`test_tables_hold_for_per_order_cross_sections`).
