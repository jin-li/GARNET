# GARNET V&V records

This directory holds the stored evidence behind GARNET's verification and
validation: one folder per study. Each folder has the data, the scripts that made
it and, for most studies, a PDF report. This page lists every folder, sorted by
the kind of reference it is compared with.

- **Terminology.** A comparison with a numerical benchmark (another code, a
  published deterministic solution, a closed-form solution, or self-convergence)
  is **verification**. **Validation** means comparison with experimental data or
  with an extremely high-quality reference such as Monte Carlo.
- **Feature by feature.** [docs/verification_validation.md](../docs/verification_validation.md)
  maps each solver feature to its tests and acceptance criteria.
- **Tests.** The pytest suite has the same split: [tests/verification/](../tests/verification/)
  (exact references), [tests/benchmarks/](../tests/benchmarks/) (code-to-code and
  analytic benchmark verification) and [tests/validation/](../tests/validation/)
  (Monte Carlo or experiment). See [tests/README.md](../tests/README.md).
- **How a record is built.** Most `vv-*` folders follow one scaffold:
  `run_cases.py` writes `data/*.json` with provenance, `make_figures.py` writes
  figures and tables, and `make` builds the PDF from the stored data without
  rerunning anything. See [vv-common/README.md](vv-common/README.md).
- **Open items.** The review and rerun queue is
  [vv-common/REVIEW_QUEUE.md](vv-common/REVIEW_QUEUE.md).

Dates are the last recorded run or edition in each folder's README or report.

## Validation (experiment or Monte Carlo reference)

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [godiva-genfoam](godiva-genfoam/) | Godiva bare HEU sphere with GeN-Foam's 23-group P2 data: 1D and 3D S_N, mesh- and angle-extrapolated; the gap to k = 1 comes from the data | critical experiment (k = 1.000); GeN-Foam (code) | [PDF](godiva-genfoam/godiva-genfoam.pdf) | none (reader only: [test_genfoam.py](../tests/verification/test_genfoam.py)) | current, 2026-11-26 |
| [carreno2024-sdpn-vv](carreno2024-sdpn-vv/) (C5G7 part) | SP_N/SDP_N on the C5G7 quarter core: k, pin powers and flux traverses | Monte Carlo: MCNP k = 1.18655, NEA MCNP pin powers, OpenMC fluxes | [PDF](carreno2024-sdpn-vv/carreno2024-sdpn-vv.pdf) | [test_c5g7.py](../tests/validation/test_c5g7.py) | current, 2026-10-30 (PDF rebuilt 2026-12-05) |
| takeda-2d1d-mpact | 2D/1D transport (planar S_N, diffusion or SP3 axially) on Takeda model 1, compared with MPACT under identical conditions; mesh-converged Δk −749 / −1258 pcm against MPACT's −736 / −1238 | Monte Carlo: Takeda–Ikeda (±60 pcm); MPACT (code) | on branch `2D-1D-transport-v2` | on that branch | report of 2026-11-30; not on `main` |

## Verification: analytic, exact and self-convergence

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [vv-analytic-diffusion](vv-analytic-diffusion/) | Mesh ladders of every diffusion discretisation (Cartesian, SP3, r-z, tri-z, unstructured, skewed), exact invariants, conduction | analytic (closed-form eigenvalues, `cosh` slab) | [PDF](vv-analytic-diffusion/vv-analytic-diffusion.pdf) | [test_diffusion_analytic.py](../tests/verification/test_diffusion_analytic.py), [test_sp3_analytic.py](../tests/verification/test_sp3_analytic.py), [test_conduction.py](../tests/verification/test_conduction.py), ... | current, 2026-12-04 |
| [vv-sp3-semianalytic](vv-sp3-semianalytic/) | SP3 with P0-P3 scattering anisotropy and coupled Marshak vacuum (slab, r-z cylinder), SP1/5/7 vs slab P_N, deliberate breaks; reference module reproduces every number of Babcsány & Kis (2020) | semi-analytic (Babcsány & Kis 2020; independent slab P_N) | [PDF](vv-sp3-semianalytic/vv-sp3-semianalytic.pdf) | [test_sp3_semianalytic.py](../tests/verification/test_sp3_semianalytic.py), [test_sdpn_derivation.py](../tests/verification/test_sdpn_derivation.py) | current, 2026-12-07 |
| [vv-reflected-slab](vv-reflected-slab/) | One-group reflected slab (Lamarsh Ch. 7), 9 to 1440 cells, low-level and Model API | analytic (transcendental eigenvalue, exact flux) | [PDF](vv-reflected-slab/vv-reflected-slab.pdf) | [test_reflected_slab.py](../tests/benchmarks/test_reflected_slab.py) | current, 2026-12-04 |
| [vv-sn-transport](vv-sn-transport/) | Spherical, triangular and prism S_N: LA-13511 critical spheres, SCB order, 23 exact identities, DSA/CMFD/Krylov, S_N adjoint, hybrid drum worth | analytic (LA-13511), exact identities | [PDF](vv-sn-transport/vv-sn-transport.pdf) | [test_sn.py](../tests/verification/test_sn.py), [test_sphere_sn.py](../tests/verification/test_sphere_sn.py), [test_tri_sn.py](../tests/verification/test_tri_sn.py), ... | current, 2026-12-04 |
| [sn-anisotropic-vv](sn-anisotropic-vv/) | Anisotropic scattering (P_L) in the triangular S_N solver | analytic (LA-13511 cylinders and slabs); independent 1-D S_N | [PDF](sn-anisotropic-vv/sn-anisotropic-vv.pdf) | [test_tri_sn_anisotropic.py](../tests/verification/test_tri_sn_anisotropic.py), [test_tri_sn_sood.py](../tests/verification/test_tri_sn_sood.py) | current, 2026-11-17 |
| [vv-transient-kinetics](vv-transient-kinetics/) | Temporal order of BE/CN/BDF2-6, adaptive BDF, delayed spectra, events, space-time vs point kinetics, IQS | exact kinetics (Radau, matrix exponential), dense references | [PDF](vv-transient-kinetics/vv-transient-kinetics.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py), [test_timescheme.py](../tests/verification/test_timescheme.py), ... | current, 2026-12-04 |
| [vv-eigen-solvers](vv-eigen-solvers/) | Wielandt/Anderson outer acceleration, Krylov solvers and preconditioners, SPN/SDPN adjoints, perturbation theory, 28 operator identities | exact identities, dense transposes | [PDF](vv-eigen-solvers/vv-eigen-solvers.pdf) | [test_wielandt.py](../tests/verification/test_wielandt.py), [test_sdpn_adjoint.py](../tests/verification/test_sdpn_adjoint.py), ... | current, 2026-12-04 |

## Verification: code-to-code reactor benchmarks

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [vv-biblis-iaea](vv-biblis-iaea/) | BIBLIS-2D and IAEA-3D mesh ladders of k and assembly/node powers | published PANIC (code); FEMFFUSION FE3 | [PDF](vv-biblis-iaea/vv-biblis-iaea.pdf) | [test_biblis_iaea.py](../tests/benchmarks/test_biblis_iaea.py) | current, 2026-12-04 |
| [vv-vver440](vv-vver440/) | VVER-440 on body-fitted triangles, refine 1–8; assembly powers; bulk transient | FEMFFUSION k = 1.003441; self-convergence (powers) | [PDF](vv-vver440/vv-vver440.pdf) | [test_vver440.py](../tests/benchmarks/test_vver440.py) | current, 2026-12-04 |
| [vv-twigl-langenbuch](vv-twigl-langenbuch/) | TWIGL step/ramp and Langenbuch/LMW 3D rod-bank transient, mesh and time-step ladders | Hageman & Yasinsky (published); FEMFFUSION; QUANDRY | [PDF](vv-twigl-langenbuch/vv-twigl-langenbuch.pdf) | [test_twigl_langenbuch.py](../tests/benchmarks/test_twigl_langenbuch.py), [test_model_twigl.py](../tests/benchmarks/test_model_twigl.py) | current, 2026-12-04 |
| [vv-anl7416-8a1](vv-anl7416-8a1/) | ANL-7416 8-A1 r-z kinetics: k0, ramp worth, power trace, refine-8 transient | ANL-7416 book codes (TWODTA, TWODQD, ADEP), Exhibit A | [PDF](vv-anl7416-8a1/vv-anl7416-8a1.pdf) | [test_anl7416_8a1.py](../tests/benchmarks/test_anl7416_8a1.py) | current, 2026-12-04 |
| [lra2d-adaptive-bdf-report](lra2d-adaptive-bdf-report/) | Adaptive variable-order BDF on LRA-2D with feedback: accuracy, convergence, controller histories, matched-error cost | ANL-7416 reference data; Cherezov et al. (FEMCORE) | [PDF](lra2d-adaptive-bdf-report/adaptive-bdf-lra-benchmark.pdf) | [test_lra2d.py](../tests/benchmarks/test_lra2d.py) | current, edition of 2026-12-04 |
| [vv-c5g7-td](vv-c5g7-td/) | C5G7-TD exercises: static worths of all 17 cases, 10 s traces, time-step and mesh order | self-convergence; static eigenvalue worth (no stored code trace) | [PDF](vv-c5g7-td/vv-c5g7-td.pdf) | [test_c5g7_td.py](../tests/benchmarks/test_c5g7_td.py) | current, 2026-12-05 |
| [carreno2024-sdpn-vv](carreno2024-sdpn-vv/) (Brantley–Larsen part) | SP_N/SDP_N eigenvalues and flux on the Brantley–Larsen problem | Carreño et al. 2024 Table 6; OpenMOC; TWODANT S16 | [PDF](carreno2024-sdpn-vv/carreno2024-sdpn-vv.pdf) | [test_brantley_larsen_2d.py](../tests/benchmarks/test_brantley_larsen_2d.py) | current, 2026-10-30 |
| [garnet-vs-femffusion](garnet-vs-femffusion/) | Time to accuracy against FEMFFUSION: IAEA-3D, Langenbuch, 11-group HP-MR, +0.5 $ HP-MR transient; CPU and GH200 | FEMFFUSION (code), converged common reference | [PDF](garnet-vs-femffusion/garnet-vs-femffusion.pdf) | [test_femffusion_equivalence.py](../tests/benchmarks/test_femffusion_equivalence.py) | current, 2026-11 (PDF rebuilt 2026-12-05) |
| [vv-neutron-noise](vv-neutron-noise/) | Frequency-domain noise: transfer function from 1e-3 Hz to 10 kHz, 1D two-group FEMFFUSION case, localization on TWIGL | exact zero-power transfer function; FEMFFUSION | [PDF](vv-neutron-noise/vv-neutron-noise.pdf) | [test_noise_point_kinetics.py](../tests/benchmarks/test_noise_point_kinetics.py), [test_noise_femffusion.py](../tests/benchmarks/test_noise_femffusion.py) | current, 2026-12-04 |
| [vv-adf-equivalence](vv-adf-equivalence/) | Assembly discontinuity factors and reference-factor equivalence: slabs, Dall'Osso, Bernal 3D (provisional map), C5G7 colorsets | analytic slabs; Dall'Osso (published); fine-mesh GARNET references | [PDF](vv-adf-equivalence/vv-adf-equivalence.pdf) | [test_adf_slab_reference.py](../tests/verification/test_adf_slab_reference.py), [test_cartesian_adf.py](../tests/verification/test_cartesian_adf.py), [test_colorset_adf.py](../tests/verification/test_colorset_adf.py), ... | current, 2026-12-05 (Bernal map provisional) |
| [vv-hpmr](vv-hpmr/) | HP-MR microreactor: exact absorber areas, mesh ladders, drum-worth curves, symmetry, 3-D, local refinement, pin powers | behavioural (placeholder XS); GARNET pin-resolved S_N reference; self-convergence | [PDF](vv-hpmr/vv-hpmr.pdf) | [test_hpmr.py](../tests/benchmarks/test_hpmr.py), [test_local_refine.py](../tests/benchmarks/test_local_refine.py), [test_hpmr_assembly_pin_power.py](../tests/verification/test_hpmr_assembly_pin_power.py), ... | current, 2026-12-04 |
| [vv-hpmr-sph](vv-hpmr-sph/) | SPH equivalence: rate preservation, flux-volume vs fixed-k, gauge, HP-MR SPH against SP3/SDP1/SDP2, SPH-DF tables in drum angle | GARNET transport references (SP3, SDP_N, S_N) | [PDF](vv-hpmr-sph/vv-hpmr-sph.pdf) | [test_hpmr_sph.py](../tests/benchmarks/test_hpmr_sph.py), [test_sph.py](../tests/verification/test_sph.py), ... | current, 2026-12-04 |

## Verification: coupling and multiphysics

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [vv-thermal-coupling](vv-thermal-coupling/) | Power edit, mixed-cell heat-pipe sinks, energy balance, HP-MR coupled fixed point (Picard, Anderson), Doppler/expansion feedback, coupled transients | exact identities and energy balance; self-convergence | [PDF](vv-thermal-coupling/vv-thermal-coupling.pdf) | [test_feedback.py](../tests/verification/test_feedback.py), [test_coupling.py](../tests/verification/test_coupling.py), ... | current, 2026-12-04 |
| [vv-precice-coupling](vv-precice-coupling/) | preCICE coupling against the internal driver: identity mapping, lockstep iterates, shared fixed point (stored cluster records only) | internal `CoupledSolver` (code) | [PDF](vv-precice-coupling/vv-precice-coupling.pdf) | [test_coupled_precice.py](../tests/benchmarks/test_coupled_precice.py) | current, 2026-12-04 (first pass 6/6 on CPU; no GH200 run yet) |

## Numerical methods and performance studies

These records support decisions about solvers, time stepping and hardware. Their
accuracy checks are self-convergence or comparisons between GARNET methods.

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [adaptive-bdf-error-norm](adaptive-bdf-error-norm/) | Concatenated vs blockwise adaptive-BDF error norm (audit O11) | self-convergence | [PDF](adaptive-bdf-error-norm/adaptive-bdf-error-norm.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py) | current, 2026-10-29 |
| [adaptive-bdf-order-selection](adaptive-bdf-order-selection/) | Automatic BDF order selection (audit O15) | exact ramp reference; best fixed order | [PDF](adaptive-bdf-order-selection/adaptive-bdf-order-selection.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py) | current, 2026-11-02 |
| [transient-step-convergence](transient-step-convergence/) | Fixed-point transient-step fixes (audit O12/O13), BiCGStab excursion, Anderson history policy | monolithic reference; self-convergence | [PDF](transient-step-convergence/transient-step-convergence.pdf) | [test_transient_step_tolerance.py](../tests/verification/test_transient_step_tolerance.py), [test_transient_tri_sn_levels.py](../tests/verification/test_transient_tri_sn_levels.py) | current, 2026-12-05 |
| [transient-sdpn-inner-solver](transient-sdpn-inner-solver/) | BiCGStab vs GMRES as the transient SDP_N inner solver (audit O7) | GMRES reference runs | [PDF](transient-sdpn-inner-solver/transient-sdpn-inner-solver.pdf) | [test_sdpn_symmetric.py](../tests/verification/test_sdpn_symmetric.py) | pre-O13 record (2026-10-29), rechecked 2026-12-04; post-fix evidence in transient-step-convergence |
| [transient-acceleration](transient-acceleration/) | Index of transient optimization steps 01–10a (accepted and rejected), HP-MR adaptive-BDF speedup | self-convergence; matched error | [PDF](transient-acceleration/transient-acceleration.pdf) | — | current, 2026-12-04 |
| [transient-numerics-assessment](transient-numerics-assessment/) | Standard-library probes (point-kinetics BE vs lagged FTM, error-norm units, cost model); does not run GARNET | analytic probes | [PDF](transient-numerics-assessment/transient-numerics-assessment.pdf) | — | rendered 2026-12-04 |
| [exponential-prototype](exponential-prototype/) | Shared-frequency exponential (FTM) diffusion prototype | BE and adaptive BDF (self) | [PDF](exponential-prototype/exponential-prototype.pdf) | — | decision record, 2026-10-25: kept as experimental, not promoted |
| [exponential-second-order](exponential-second-order/) | Second-order exponential neutrons (FTM2), development checkpoints 1–8 | independent kinetics references; self-convergence | [PDF](exponential-second-order/exponential-second-order.pdf) | [test_exponential_theta.py](../tests/verification/test_exponential_theta.py), [test_exponential_transient.py](../tests/verification/test_exponential_transient.py), ... | experimental; checkpoints 2026-10-25 to 10-28, rendered 2026-12-04 |
| [hpmr-iqs-gh200](hpmr-iqs-gh200/) | Guarded adaptive IQS for HP-MR coupled transients on GH200 | full diffusion at half time step | [PDF](hpmr-iqs-gh200/hpmr-iqs-gh200.pdf) | [test_quasistatic.py](../tests/verification/test_quasistatic.py) | current, rerun 2026-12-04 |
| [hpmr-quasistatic-cpu](hpmr-quasistatic-cpu/) | 2D HP-MR quasi-static methods vs full diffusion on CPU | full diffusion | [PDF](hpmr-quasistatic-cpu/hpmr-quasistatic-cpu.pdf) | [test_quasistatic.py](../tests/verification/test_quasistatic.py) | current, rerun 2026-12-04 |
| [lra2d-bdf-cpu](lra2d-bdf-cpu/) | LRA-2D coupled BDF run on CPU: peaks, temperatures, work counts | Cherezov et al. (published) | [PDF](lra2d-bdf-cpu/lra2d-bdf-cpu.pdf) | [test_lra2d.py](../tests/benchmarks/test_lra2d.py) | current, rerun 2026-12-04 |
| [gpu-paths-gh200](gpu-paths-gh200/) | GPU-only code paths (fused SDP_N blocks, device solves, CUDA graphs) on GH200 (audit O4) | CPU counterparts | [PDF](gpu-paths-gh200/gpu-paths-gh200.pdf) | [test_gpu_paths.py](../tests/verification/test_gpu_paths.py) | current, 2026-10-29 |
| [adf-gh200](adf-gh200/) | GH200 ADF campaign (planned); holds the CPU colorset baselines used by vv-adf-equivalence | — | none | [test_cartesian_adf.py](../tests/verification/test_cartesian_adf.py) | prepared, not yet run (2026-12-04) |
| [neumann-precond-gpu](neumann-precond-gpu/) | Neumann polynomial preconditioner, degrees 0–3, on GPU | Jacobi PCG | none | [test_preconditioner.py](../tests/verification/test_preconditioner.py) | prepared, not yet run on GPU (2026-12-05; job planned 2026-12-07) |

## Known gaps

- **takeda-2d1d-mpact** is not on `main`. Its sources and report are on branch
  `2D-1D-transport-v2`. The local folder holds only an ignored `build/` and
  an untracked `build_log.txt`, so on GitHub `main` the folder does not exist and
  has no README. A README added here would collide with the branch's folder at
  merge, so none was added.
- **No GPU numbers yet** for adf-gh200 and neumann-precond-gpu (prepared, not run),
  and no GH200 run of the HP-MR preCICE test.
- **Local PDF builds have no clickable links.** The local TeX Live lacks
  `etoolbox.sty`, so hyperref is skipped (the reports load it only where
  `etoolbox.sty` exists). For the same reason `garnetvv.sty` never loads hyperref.
- **sn-anisotropic-vv** needs pandoc and a fuller TeX (see its Makefile), so it
  is not rebuilt locally.
- **Provisional or missing references:** the Bernal 3D core map in
  vv-adf-equivalence is reconstructed and provisional; C5G7-TD has no stored
  reference trace; the HP-MR cross sections are placeholders, so vv-hpmr and
  vv-hpmr-sph check behaviour and consistency, not physics.
- **Open investigation, parked 2026-12-07:** SPH-DF tables in drum angle
  (HP-MR) have no test yet; at 45/180 deg spacing they lose to no equivalence
  in k (consistent with the control-drums skill's coarse-table numbers), and
  the recommended 5 deg spacing is still to be checked on x86 tables; see
  [vv-hpmr-sph/open-sphdf-interpolation](vv-hpmr-sph/open-sphdf-interpolation/README.md).
- Everything else under review is in [vv-common/REVIEW_QUEUE.md](vv-common/REVIEW_QUEUE.md)
  (its "Open investigations" section first).
