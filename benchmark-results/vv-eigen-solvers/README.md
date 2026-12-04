# Eigenvalue iteration, Krylov solvers and adjoints

The primary artifact is [vv-eigen-solvers.pdf](vv-eigen-solvers.pdf):
Wielandt and Anderson outer acceleration (eigenpair unchanged, outer counts,
histories) on IAEA-3D, an upscatter core, tri prisms and r-z; Neumann
preconditioning and CG/GMRES/BiCGStab comparisons; SPN/SDPN adjoints against
dense transposes; first-order perturbation theory; 28 SPN/SDPN operator
identities; and a caveats section listing what looked questionable.

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun on CPU (~5 min, one thread)
```

Tests covered: `tests/verification/test_wielandt.py`,
`test_solver_convergence.py`, `test_preconditioner.py`,
`test_linalg_krylov.py`, `test_adjoint.py`, `test_sdpn_adjoint.py`,
`test_perturbation.py`, `test_sdpn_symmetric.py`, `test_spn_marshak.py`,
`test_sdp1.py`.
