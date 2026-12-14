# CNRS MSFR cavity benchmark: precursor drift (steady state)

The primary artifact is [msfr-cavity-drift.pdf](msfr-cavity-drift.pdf). It
covers steps 0.2 (static fuel) and 1.1 (circulating fuel) of Tiberga et al.,
Ann. Nucl. Energy 142 (2020) 107428, with diffusion, SP3 and S_N, and the
adjoint-weighted beta_eff with circulation. The transient phase (step 2.1) is
not part of it.

**The velocity field is a copy, not a fluid solution.** GARNET has no fluid
solver. A stream function, divergence-free and impermeable by construction,
was calibrated on the step 0.1 velocity centerlines and the step 0.3
temperature centerlines. Step 1.1 was not used, so its numbers are
predictions.

| step 1.1, 200 x 200 | drho (pcm) | delayed source AA' / BB' (% from the codes' mean) |
|---|---|---|
| diffusion | -63.28 | 0.91 / 0.63 |
| SP3 | -62.87 | 0.97 / 0.67 |
| S_N (3 x 8) | -62.95 | 0.95 / 0.65 |
| benchmark codes | -60.7 to -63.0 | 0.14-0.67 among themselves |

- **beta_eff** (diffusion): 680.0 pcm static, 616.5 pcm circulating. The
  unweighted fraction stays sum(beta) = 688.3 pcm: no precursor leaves the
  closed cavity, so the loss is the precursors' lower importance near the
  walls.
- **The centerlines are not enough:** copies matching the velocity
  centerlines give drho from -71.6 to -47.5 pcm. The step 0.3 temperature
  pins the flow under the lid.
- **Mesh:** the drift reactivity is still converging (first-order upwind):
  -67.3, -65.0, -63.3 pcm on 50, 100, 200 cells per side (diffusion).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun the cases (about 3 min on 4 CPU threads)
PYTHONPATH=../../../.. python calibrate_flow.py   # recalibrate the copy (about 5 min)
```

- **Case:** `garnet/benchmarks/msfr_cavity.py` (Appendix A data, `CavityFlow`,
  the steady solves, centerlines, `beta_effective`).
- **Data:**
  - `garnet/benchmarks/data/msfr_cavity_flow.json`: the copy's coefficients.
  - `garnet/benchmarks/data/msfr_cavity_reference.npz`: the raw centerlines of
    steps 0.1, 0.2, 0.3 and 1.1 from Zenodo, doi:10.5281/zenodo.3588365
    (CC BY 4.0), unmodified.
- **Run:** `data/cases.json` and `data/fields.npz`, 2026-12-11, on the
  uncommitted `feature/precursor-drift` working tree (base `199dac6`).
- **Tests:** `tests/benchmarks/test_msfr_cavity.py` (6 tests at 100 x 100,
  about 10 s; SP3 and S_N drift as `slow`). Broken on purpose, each break is
  caught: Moltres' Sigma_s(4->4) value, the flow reversed, the centerline-only
  copy.
- **Data caveat:** Moltres' SP0 file has Sigma_s(4->4) = 2.17472e-2, where
  Table A.17 has 2.17472e-1. It is harmless in Moltres, which reads the
  removal from its own file; here absorption is total minus scattering, and
  the misprint gives k = 0.34.
