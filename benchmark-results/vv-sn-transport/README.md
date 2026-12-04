# S_N transport verification

The primary artifact is [vv-sn-transport.pdf](vv-sn-transport.pdf): spherical
S_N against the LA-13511 critical spheres (angular and shell convergence, flux
ratios, negative controls), axial corner balance on prisms and in-plane
step/SCB order, 23 exact identities (k_inf limits, sweep-engine equality,
hybrid limits), DSA/CMFD/Krylov acceleration (same k, iteration counts), the
triangular S_N adjoint (forward = adjoint k, perturbation reciprocity,
broken-adjoint controls, Lambda/beta_eff) and hybrid S_N/diffusion drum worth.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun on CPU (~15 min, one thread; install numba or the spheres are very slow)
```

Tests covered: `tests/verification/test_sn.py`, `test_sn_dsa.py`,
`test_sphere_sn.py`, `test_tri_sn.py`, `test_tri_sn_prism_scb.py`,
`test_tri_sn_adjoint.py`, `test_hybrid_sn.py`, `test_hybrid_tri_sn.py`.
Anisotropic scattering: `../sn-anisotropic-vv`; 2D/1D: Takeda report.
