# Test suite layout

The [Testing and Verification Manual](../docs/testing/index.md) is the complete
guide to test selection, coverage, optional dependencies, evidence limits, failure
triage and package/manual checks. It accompanies the
[User Manual](../docs/user/index.md) and
[Software Methodology Manual](../docs/methodology/index.md).

The default suite has three parts: `verification/` (exact references),
`benchmarks/` (code-to-code and analytic benchmark verification) and
`validation/` (Monte Carlo or experimental references). Preserved low-level
tests under `legacy/` are inactive unless `--run-legacy` is supplied.

Terminology: any comparison with a numerical benchmark (another code, a
published deterministic solution, a closed-form solution, or self-convergence)
is *verification*. *Validation* is reserved for comparison with experimental
data or with extremely high-quality references such as Monte Carlo.

The stored studies behind these tests (data, scripts and PDF reports) are
indexed in [vv/README.md](../vv/README.md).

## Root feature tests

Active `tests/test_*.py` modules cover synthetic Serpent records and native
moments, ADF/interface conventions, meshes, NEM/polynomial references, coupled
moment operators, static branch libraries/qualification gates, and static
kinetics production/families/projection. See the
[coverage map](../docs/testing/coverage.md) for representative modules and their
evidence limits. GPU mocks check API contracts; only actual-device cases supply
hardware execution evidence. Report skips with `python -m pytest -q -ra`.

## `verification/` — is the *mathematics* solved correctly?

Checks against **exact references**: analytic eigenvalues (bare-box buckling,
infinite-medium k∞, the 1D slab limit), discretization *order* (error must
fall 4× per mesh doubling), exact invariants (symmetry planes, reflective ⇒
k = k∞, extruded-2D ⇒ 3D equality), cross-solver equivalence on identical
meshes, spec parsing, and exact file transcription (FEMFFUSION readers).
These checks isolate numerical and API contracts from reactor-data validation.
Some verification cases are marked `slow`; unmarked cases also vary in cost.
Optional FEMFFUSION reader and other dependency checks skip when unavailable.
`_femffusion.py` locates external FEMFFUSION reference inputs using
`$FEMFFUSION_DIR`, a sibling `FEMFFUSION`, then `~/FEMFFUSION`; a test skips
when a required file is missing.

| File | Pins down |
|---|---|
| `test_diffusion_analytic.py` | Cartesian FV vs exact bare-reactor solutions, 2nd-order convergence |
| `test_cylindrical.py` | cylindrical (r-z) FV vs the exact bare-cylinder (Bessel-mode) eigenvalue, 2nd-order convergence, inert axis bc |
| `test_sp3_analytic.py` | SP3 vs the exact analytic SP3 eigenvalue |
| `test_spn_marshak.py` | dedicated SP3 coupled Marshak vacuum = U-form SP3; Marshak on active-mask faces (embedded box = bare box) |
| `test_sdpn_symmetric.py` | symmetrized SDPN blocks are self-adjoint and leave k unchanged; CG/GMRES/BiCGStab auto-selection, steady and transient; a transient `linear_solver` swap leaves the power history unchanged |
| `test_sdpn_adjoint.py` | SP3/SPN/SDPN adjoint k and importance vs an independently assembled dense transpose, Cartesian and r-z |
| `test_solver_convergence.py` | default and BiCGStab SDP3 converge on BIBLIS; power iteration stops on an error bound; excised cells carry no source |
| `test_wielandt.py` | Wielandt-shifted outer iteration (fixed and adaptive) leaves the eigenpair unchanged: diffusion, SP3/SP5/SDP3, triangular prisms, r-z, forward and adjoint; converges on an upscatter core where plain power iteration stops early |
| `test_boundary_conditions.py` | bc spec forms; symmetry-plane invariant |
| `test_hex_lattice.py` | hex topology, k = k∞ invariant, BC ordering |
| `test_tri_boundaries.py` | unmasked tri/hex outer edges take `bc`; axial active/inactive faces are mask boundaries; discontinuity-factor adjoint = dense left eigenvector |
| `test_drum_absorber.py` | drum absorber area fractions = exact annular-sector areas (lattice and HP-MR builders) |
| `test_hpmr_assembly_pin_power.py` | pin-resolved HP-MR assembly: deck pin counts and packing; exact per-cell constituent areas sum to the analytic pin areas; mixed fractions converge; pin-power reconstruction |
| `test_pin_power_3d.py` | pin powers from 3-D prismatic fluxes: per layer, one layer or axially integrated; bad shapes rejected |
| `test_tri_prisms.py` | tri-z extrusion: slab limit, order, extruded-2D = 3D |
| `test_axial_diffusion.py` | independent column matrices, diffusion-operator equivalence, Robin slab convergence, mixed boundaries, and conservative axial currents |
| `test_sn_2d1d.py` | planar S_N / axial diffusion: independent fixed-source/angular eigenproblems, dimensional limits, upscatter, signed sources, step/SCB currents, thin layers, blended fission spectra, normalized currents and convergence reporting |
| `test_tri_sn_2d1d.py` | CMFD 2D/1D on stacked planes: dense isotropic and P2 (Legendre-kernel) angular eigenproblems, 2D limit (step/SCB, P0/P2), prototype fixed point, axial-D rules, thin-layer outer counts, GPU = CPU |
| `test_unstructured_mesh.py` | unstructured FV ≡ structured FV on the same mesh |
| `test_mesh_skewed.py` | second-order convergence on skewed and jittered triangulations with the non-orthogonal correction; uncorrected two-point flux is inconsistent |
| `test_mesh_df.py`, `test_mesh_df_correction.py` | mesh face/boundary discontinuity factors vs literal matrices, direct trace elimination and a dense eigenpencil; exact transpose and adjoint `k`; unit factors = plain operator; refusal with the non-orthogonal correction |
| `test_mesh_moments.py` | mesh diffusion/SP3/SDP1 vs dense FV pencils on unequal 2-D and 3-D cells with every boundary class; mesh SPN/SDPN = Cartesian SPN/SDPN on uniform rectangles; Marshak trace elimination; refused capabilities |
| `test_nodal_mesh.py` | masked rectilinear meshes without vertices vs the hexahedral assembler; face closure, exact half-width distances, conservative current |
| `test_mesh_gmsh.py` | Gmsh 2.x reader: any tag count, non-contiguous node ids, planar meshes outside xy; MSH 4, binary and higher-order files refused |
| `test_model_api_audit.py` | `Model.from_grid` on 2-D grids, `add_box` width warning, axial region over a drum clears the absorber blend |
| `test_transient_point_kinetics.py` | transient stack vs the exact point-kinetics ODE |
| `test_timescheme.py` | BDF/θ coefficients and history predictors; the published Eq. (44) error norm and its blockwise variant (unit-invariant, per field); variable-step error constants; step-controller bounds and order choice at a capped width |
| `test_kinetics_reference.py` | homogeneous transients vs independent `expm`/Radau multigroup kinetics; temporal orders, event and Crank–Nicolson restarts, adaptive startup, BDF3 order cap and graded startup, automatic order against the best fixed order, S_N with BDF3, slow-step convergence of the diffusion, SDP1, SP3, SDP3 and S_N steps |
| `test_transient_spn_equilibrium.py` | unperturbed diffusion/SPN/SDPN transients hold power, Cartesian and r-z, shared and distinct delayed spectra |
| `test_transient_events.py` | events snap onto nearby step ends; restarts on the step leaving an event; `on_step` receives retainable copies |
| `test_quasistatic_accuracy.py` | predictor–corrector IQS vs a full spatial transient: faster than first order in `shape_dt`, exact when `shape_dt = dt` (x-z and r-z) |
| `test_delayed_spectra.py` | shared and family-specific delayed spectra vs independently assembled two-group neutron/precursor equations, with BDF1/BDF2 and both diffusion step solvers |
| `test_transient_model_api.py` | shared Cartesian/r-z/triangular histories, event schedules, accepted-step callbacks, initial-state compatibility and cylindrical coupling |
| `test_exponential_damping.py` | damped transformed BDF2, independent kinetics/stiff-mode references, six precursor families, unequal widths, event/fallback guards and coupled API regression |
| `test_exponential_adaptive.py` | physical-state FTM error control, complete trial rollback, volume/mask norms, events, six-family Radau and localized multigroup matrix-exponential references |
| `test_exponential_output.py` | physical midpoint/chord width control, rapid-growth power/integral refinement, constant-power spectral redistribution, changing-fission power output and accepted-half-step replay on three geometries |
| `test_exponential_estimator.py` | unequal-width physical-history prediction, unchanged audit trajectories, two-solve work, event/rejection replay, guarded alignment and discarded BE-fallback work |
| `test_exponential_estimator_ramp.py` | state-driven history rejection on a smooth insertion, same-trial oracle failures, independent Radau error and accepted-half-step replay |
| `test_exponential_precursor_production.py` | FTM2 linear-transformed, linear-physical and PARCS-style quadratic-physical precursor production: exact mapped three-node products, zero-frequency control, second order, mapped-kinetics equilibrium and spatial-solver agreement, startup/restart/BE-fallback history, adaptive replay and six-family Radau |
| `test_exponential_twigl.py` | independent spatial generator vs kernel actions, augmented-exponential state/integral reference, ramp-corner continuity, conservative mesh restriction and all physical gates for six transient methods |
| `test_linalg_krylov.py` | GMRES/BiCGStab options: match CG on SPD systems through every solver entry point; solve a convection-dominated non-symmetric system where CG provably diverges; the non-symmetric divergence-form cylindrical stencil (`symmetric_operator=False`) equals the SPD-weighted one |
| `test_gpu_paths.py` | GPU-only paths against CPU or uncaptured counterparts: fused SDPN block (forward and transposed) and SDP3 forward/adjoint solves, per-material β transient start, PCG CUDA-graph capture, GMRES CGS2. Skips without a CUDA device |
| `test_cartesian_adf.py` | Cartesian ADF face law vs independently assembled matrices (masks, transpose, currents, traces, factor scaling, invalid input); dense two-group forward/adjoint eigenpairs; ADF kernel-source edits; on a GPU, fused vs unfused vs CPU stencils and GPU vs CPU solves |
| `test_adf_slab_reference.py`, `test_dallosso_adf_reference.py` | reference-factor equivalence against analytical heterogeneous one- and two-group slabs |
| `test_colorset_adf.py` | C5G7 colorset ADF workflow: homogenized isolated assemblies keep k∞; symmetric library factors; node-level reference XS + DF reproduce the fine reference exactly, and inadmissible (negative-trace) nodes are reported |
| `test_femffusion_io.py` | .xsec/XML readers vs the files' exact contents |
| `test_serpent_xs.py`, `test_serpent_xs_contract.py` | Serpent `*_res.m` literal parsing (expressions never executed), record selection, field validation, reduced-absorption/production-scattering mapping, non-fissile and power fields; reflective one-cell k and spectrum vs an independent dense eigenproblem |
| `test_serpent_adf_reader.py` | Serpent four- and six-face ADF tallies: face-major shapes, signed net current, native geometry, invalid lengths and statistics; CMM/TRC diffusion choice; micro-group fields |
| `test_conduction.py` | conduction vs the exact sinked-slab `cosh` solution (2nd order, Dirichlet and Robin, Cartesian and tri-prism); the discrete energy balance as an exact identity |
| `test_power_density.py` | power normalizes to the rated watts; independent of the eigenvalue flux's arbitrary scale; kappa- vs nu-weighting; mixing |
| `test_kappa_consistency.py` | κΣf in the power edit, SPH homogenization and mixed cells; fissile materials with and without κΣf rejected |
| `test_feedback.py` | temperature feedback: negative sign, linearity in the coefficient, Doppler/expansion separability, and a zeroed feedback bit-identical to no hook |
| `test_feedback_mixed_cells.py` | Doppler/expansion in volume-mixed cells evaluated per material, then blended; tabulated reference temperatures |
| `test_thermal_mixed_cells.py` | heat-pipe sink in mixed cells: blended h·T_sink, h-weighted equilibrium, energy balance |
| `test_coupling.py` | the coupled fixed point: exact limits (zero feedback, zero power), contraction, conservation, accelerator-independence |
| `test_coupling_convergence.py` | steady coupling stops on the fixed-point residual and returns one state; `uncoupled_k`, `criticality_search`, `coupling_vertices` |

## `benchmarks/` — code-to-code and analytic benchmark verification

Community benchmark cores and reactor models solved end-to-end and compared
with published deterministic solutions (PANIC, the ANL-7416 book codes,
Hageman & Yasinsky, Cherezov et al., Carreño et al. 2024), with other codes
(FEMFFUSION, the internal coupling driver), with closed-form solutions, or
with their own mesh limit (self-convergence). None of these references is a
measurement or a Monte Carlo result, so this is verification, not validation.
The problem definitions **and their reference values** live together in
`garnet/benchmarks/` (e.g. `garnet.benchmarks.twigl.P_REFERENCE`); tests
import them from there, so there is a single source of truth for every
published number. Stored studies are in `vv/vv-*/`.

| File | Benchmark | Reference |
|---|---|---|
| `test_reflected_slab.py` | one-group reflected slab (Lamarsh Ch. 7), low-level and Model API | closed-form eigenvalue; 2nd-order convergence |
| `test_brantley_larsen_2d.py` | Brantley–Larsen 2D, SPN/SDPN | Carreño et al. 2024 Table 6 (deterministic) |
| `test_biblis_iaea.py` | BIBLIS 2D, IAEA 3D | published PANIC k and assembly powers; FEMFFUSION FE3 k and node powers |
| `test_vver440.py` | VVER-440 2D (tri + Gmsh mesh; the mesh cases need a FEMFFUSION checkout) | FEMFFUSION converged k = 1.003441 |
| `test_femffusion_equivalence.py` | IAEA-3D and Langenbuch builders as FEMFFUSION's example inputs (needs a FEMFFUSION checkout) | node-by-node material map, cross sections, boundary conditions |
| `test_twigl_langenbuch.py` | TWIGL 2D, Langenbuch/LMW 3D kinetics | published power histories |
| `test_model_twigl.py` | TWIGL through the Model API | Hageman & Yasinsky (1969) static k and power at 0.1 s / 0.5 s |
| `test_lra2d.py` | LRA-2D (ANL-7416) with adiabatic feedback | ANL specification and static `k`'s; adiabatic/Doppler laws; coupled adaptive run with the thermal startup predictor |
| `test_anl7416_8a1.py` | ANL-7416 Problem 8-A1 (r-z kinetics) | book k's + Exhibit A power trace |
| `test_c5g7_td.py` | OECD/NEA C5G7-TD diffusion kinetics | no stored code trace: inverse-kinetics reactivity vs the static worth of the perturbed state, spec-mandated worth ordering |
| `test_noise_point_kinetics.py` | frequency-domain noise, homogeneous reflected core | exact zero-power reactor transfer function |
| `test_noise_femffusion.py` | 1D two-group noise slab, diffusion and SP3 | FEMFFUSION noise output; mesh-matched joint convergence |
| `test_hpmr.py` | HP-MR microreactor 2D/3D | behavioural (placeholder XS): symmetry, drum worth, mesh stability |
| `test_hpmr_3d_mesh.py` | HP-MR 3D unstructured wedges (slow) | the structured tri-prism solver on the same mesh |
| `test_hpmr_sph.py` | SPH on the 2D HP-MR (slow) | TriSP3 reaction rates; uncorrected-reflector rates; gauge-invariant factor ratios |
| `test_hpmr_sph_reference_families.py` | SPH with SP3/SDP1/SDP2 references (slow) | each transport family's rates; cross-family absorber-factor agreement |
| `test_local_refine.py` | locally refined HP-MR drum band | k = k∞ on a homogeneous medium; exact absorber area; drum worth |
| `test_coupled_precice.py` | HP-MR neutronics/thermal coupled through preCICE | the internal `CoupledSolver` — exact mapping, lockstep iterates, shared fixed point. Skips without `pyprecice`; run it in the env that has it (see `docs/coupling.md`) |

## `validation/` — comparison with Monte Carlo or experiment

Only tests whose reference is a measurement or a Monte Carlo solution. The
validation evidence that lives in stored studies rather than tests is listed
in [`validation/README.md`](validation/README.md).

| File | Benchmark | Reference |
|---|---|---|
| `test_c5g7.py` | OECD/NEA C5G7 MOX 2D | OpenMC/MCNP transport k = 1.18655; pin-resolved: NEA MCNP pin powers and Carreño et al. 2024 Table 7 (slow) |

Related directories: `garnet/benchmarks/` holds the benchmark *problem
builders + reference constants* (importable library code);
`examples/` holds runnable demo scripts (`speed_benchmark.py` is the
CPU-vs-GPU performance harness, not a physics benchmark); `dev-refs/` holds
third-party reference inputs used to derive data, never imported.

## API migration and preserved tests

The cylindrical, transient point-kinetics, per-material kinetics, triangular
kinetics-theory, TWIGL/LMW and ANL-7416 modules use model methods wherever the
calculation fits the diffusion API. Specialized low-level engine tests remain
active. The legacy collection retains comparison coverage for earlier entry points.

Earlier low-level versions are stored under `legacy/verification/` and
`legacy/benchmarks/` (named `legacy/validation/` before 2026-12-05). Two cases in `test_transient_point_kinetics.py` were adapted
during integration: the monolithic-feedback fixture now requests tighter
eigenvalue/source convergence and asserts balance, and schedule validation
expects the current BDF/FTM error wording. These files are not a byte-for-byte
snapshot; use source history for the original revision.
These are a reproducible comparison with the earlier entry points, not a
second default copy of each test:

```bash
python -m pytest tests                         # current API and engine checks
python -m pytest tests/legacy --run-legacy      # preserved low-level checks
python -m pytest tests --run-legacy             # both sets
```

The usual `slow` marker still applies. `-o addopts=` includes slow cases;
`--run-legacy` controls archived collection independently. See the
[transient guide](../docs/transient_api.md#test-migration-and-evidence) and
[V&V report](../docs/qa/check_log_2026-10.md#transient-api-and-cylindrical-check).
