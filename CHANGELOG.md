# Changelog

User-visible changes: what a script or a coupling host may need to change.
The work plan and its rationale are in
[docs/model_api_expansion_plan.md](docs/model_api_expansion_plan.md).

## 2026-12-11

### Added

- **AMD GPUs** through CuPy's ROCm build: `device="rocm"` (or `"hip"`), and the
  `rocm` install extra. `"gpu"` accepts either family; an explicitly requested
  GPU never falls back to the CPU ([docs/amd_rocm.md](docs/amd_rocm.md); PR #1).
- **Serpent 2 reader:** `garnet.read_serpent_xs` and `read_serpent_results`
  read fixed-state `_res.m` group constants without executing the file.
  `burn_step=` selects a depletion step, `to_diffusion_material(energy_unit=)`
  gives `kappa_fission` in MeV/cm or J/cm, and the ADF tallies are returned
  in Serpent's face order ([docs/serpent_xs.md](docs/serpent_xs.md); PR #3).
- **Mesh discontinuity factors and mesh SP_N/SDP_N:** `face_df` and
  `boundary_df` on mesh diffusion; `MeshSP1/SP3/SDP1/SPN/SDPNEigenSolver`; and
  `garnet.nodal_mesh.build_rectilinear_mesh_3d` for masked rectilinear meshes
  ([docs/mesh_solvers.md](docs/mesh_solvers.md); PR #4).
- **Time integration:**
  - one page for every method,
    [docs/time_integration.md](docs/time_integration.md);
  - `time=TimeControl(...)` on every transient `solve()`;
  - quasi-static marching as `TimeControl(quasistatic=QuasiStatic(shape_dt=,
    method=))` on `transient()` and `coupled_transient()`;
  - `stepper()` for every transient method, with adaptive BDF coupling
    windows.
- **Self-contained checkpoints:** `state_to_bytes()` writes a format number
  and a problem fingerprint, and carries `k0` and the rest of the t = 0
  state, so a checkpoint restores onto a fresh stepper of the same problem.

### Changed

- **Mesh flux normalization:** `MeshDiffusionEigenSolver` now normalizes the
  flux to a **volume-mean** fission source of 1, where it used a cell mean;
  structured grids keep the cell mean. `k` is unchanged, but scripts that
  compare raw mesh flux magnitudes see a different scale; normalize before
  comparing.
- **Mesh solver defaults:**
  - A bare `Mesh` given to `MeshDiffusionEigenSolver` gets the non-orthogonal
    correction, as `UnstructuredDiffusionSolver` does.
  - The default linear solver is GMRES for any nonsymmetric mesh operator: a
    non-orthogonal mesh now builds without `linear_solver="gmres"`.
  - The mesh SP_N/SDP_N solvers default to the coupled Marshak vacuum, as the
    Cartesian ones do.
- **Nodal mesh convention:** `build_rectilinear_mesh_3d` takes `(nx, ny, nz)`
  masks and tags, and numbers sides x−, x+, y−, y+, z−, z+, as `garnet.adf`
  and `Grid` do. PR #4's version used `(nz, ny, nx)` and x−, y−, x+, y+.
- **`region_side_traces`** no longer counts faces next to inactive cells as
  region interfaces (PR #2).
- **One result record for every method:** every transient result, and every
  stepper's `result()`, carries `time_scheme`, `time_orders`, `step_widths`
  and `step_iterations`. Transport results used to report `"backward-euler"`
  for any scheme.
- **Checkpoints:** bytes written before 2026-12-10 are refused, as are
  adaptive diffusion checkpoints written before the time-integration rework,
  with the field named. Regenerate stored checkpoints.

### Deprecated (warn now, removed in a later release)

- The transport solvers' loose time keywords: `TransientSNSolver.solve(time_scheme=...,
  adaptive_bdf=...)` and the same on the SP_N, SDP_N, SDP1 and 2D/1D solvers.
  Use `time=TimeControl(...)`.
- `transient(quasistatic=True, shape_dt=, shape_method=)` and the same on
  `coupled_transient`. Use `time=TimeControl(quasistatic=QuasiStatic(...))`.

### Fixed

- The Serpent reader:
  - checks a record's values when the record is used, so one bad universe no
    longer makes the whole file unreadable;
  - converts negative reduced absorption (Be, D2O);
  - refuses a transposed scattering layout, checked against Serpent's
    out-scatter sums.
- A transient refuses a mesh eigen solver with discontinuity factors, which
  the time steps would not carry.

## Fork (jin-li/GARNET) entries

Changes of this fork that are not part of upstream GARNET, oldest integration last.

### Unreleased: upstream integration (28 October 2026)

- Merge upstream through `44dc990`: shared diffusion transient API and
  cylindrical model, experimental exponential integration and Cartesian ADFs.
- Preserve fork fixed-source convergence, mesh/NEM, branch XS, kinetics and
  optional GPU environments. Route every adjoint fixed-source operation and
  residual through the matching transposed Cartesian ADF operator.
- Verify the combined three-group forward/adjoint solver against an independent
  dense pencil; retain the legacy transient tests as an opt-in suite.
- Extend the user and methodology manuals with the new APIs and their limits.
  Upstream Cartesian ADF tests do not qualify PRATIC whole-face NEM factors.

### Unreleased: static branch cross sections

- Import returned Serpent data with explicit universe mapping and honest
  retrospective provenance; preserve unknown executable and ACE identities.
- Build five-point thermal stars with training-role, density-path and
  evidence-policy checks, plus explicit diagnostic-only construction.
- Check receiving NEM solutions with the full production matrix and independent
  volume/interface/boundary balances; expose separate eigenvalue, source and
  balance convergence controls without changing legacy stopping behavior.
- Add immutable Serpent branch records, explicit bounded absolute interpolation,
  full fission-matrix and whole-face ADF transfer, and a fresh CPU NEM factory.
- Add reactivity/temperature-coefficient/rod-worth validation helpers that
  distinguish interpolation error from model bias and unresolved precision.
- Add a data-free example and manual chapters. These experimental interfaces
  require withheld transport states for reactor interpolation qualification;
  existing feedback and transient APIs retain their behavior.

### Unreleased — ISONEES feature consolidation

- Preserve CPU/CUDA support and add the verified optional AMD/ROCm environment.
- Import fixed-state Serpent constants with explicit energy, scattering,
  production, uncertainty and provenance conventions.
- Add common-mesh diffusion/SP3/SDP1, masked rectilinear geometry, conservative
  scalar interface factors and diffusion face-current export.
- Settle multigroup fixed sources before eigenvalue updates; preserve physical
  roundoff bounds and bound many-group Krylov acceleration memory and work.
- Restore the historical locally refined HPMR distance convention through an
  explicit two-dimensional assembler option; keep face-normal metrics available.
- Make transient-owned initialization defaults precision-aware and preserve
  strict explicit accuracy requests.
- Add experimental CPU cuboid NEM, higher-order responses and matching fuel and
  reflector homogeneous-reference/factor interfaces.
- Add native kinetics/ACE/MDEP data readers, explicit raw regional production
  contracts and static diffusion/NEM forward-adjoint parameter projections.
- Retain native higher-moment CPU/hybrid-GPU operators and homogeneous
  moment-hierarchy condensation as explicit experimental interfaces.
- Add synthetic workflows, two HTML/PDF manuals, packaging checks and CI.

Existing APIs and defaults are retained. CPU-only NEM is separate from the
existing GPU solvers. Whole-face factors and subface extensions have different
assumptions. Static adjoint projections are not a transient NEM implementation;
branch XS is experimental and transient temperature/rod-motion coupling remains
future work. See the
[feature inventory](docs/development/integration_inventory.md) and
[manuals](docs/index.md) for support and qualification limits.
