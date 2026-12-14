# Changelog

User-visible changes: what a script or a coupling host may need to change.
The work plan and its rationale are in
[docs/model_api_expansion_plan.md](docs/model_api_expansion_plan.md).

## Unreleased

### Added

- **Moving precursors (liquid fuel):** `PrecursorFlow` and `ExternalLoop`
  carry delayed-neutron precursors with a velocity field and return them
  through a delay-line loop, in the diffusion steady state and transient
  (`TransientSolver(precursor_flow=)`, `Model.stepper(precursor_flow=)`).
  `coupled_flow` builds the field from MOOSE input fields.
  - Methods: diffusion, SP_N/SDP_N and the Cartesian S_N transients and their
    steppers.
  - Time schemes: backward Euler, BDF and the theta-method; fixed-point and
    monolithic steps, adaptive BDF, implicit feedback.
  - Grids: Cartesian and r-z.
  - Needs `kinetics.chi_delayed`. Zero velocity is today's solver bit for bit
    ([docs/precursor_drift.md](docs/precursor_drift.md)).
- `garnet.time_march`'s start-up predictor subtracts a stepper's
  `precursor_transport_rates()` when it has one (moving fuel); the base
  `KineticsStepper` returns None without a moving field.
- Transient results carry `precursor_inlet` and `precursor_outlet` (empty
  without flow).
- `garnet.benchmarks.msfr_cavity`: the CNRS MSFR cavity benchmark (Tiberga et al.
  2020), steady static and circulating fuel, with a calibrated stream-function copy
  of the lid-driven flow and the benchmark's raw centerlines
  ([report](vv/verification/code-to-code/msfr-cavity-drift/msfr-cavity-drift.pdf)).
- **Periodic triangular lattices for diffusion, SP_N and SDP_N:**
  `TriReactor(bc="periodic")` (and the low-level `TriDiffusionEigenSolver`,
  `TriSP*`/`TriSDP*` solvers) wrap the lattice into a torus, rows, columns and
  prism layers each on its own; diffusion transients too. A homogeneous torus
  gives k_inf exactly. Hybrid, 2D/1D, quasi-static and the SPH-DF
  partial-current helpers refuse it ([docs/model_api.md](docs/model_api.md)).

### Changed

- `TransientSolver.solve(rebalance=)` defaults to `None`: off as before,
  except for the steps of a moving precursor field.

### Fixed

- **Periodic triangular S_N through the Model API:** `TriReactor(bc="periodic")`
  wraps the lattice to a torus for `method="sn"` (steady and transient, CPU LU
  engine), as `TriSNTransportSolver(bc="periodic")` does. On prisms the two
  directions are independent: `bc=("periodic", "periodic", "vacuum")` wraps
  in-plane only, `set_boundary(z="periodic")` axially only. It was refused
  ("vacuum core edge only"). Diffusion, SP_N, hybrid and 2D/1D refuse a
  periodic lattice with a message naming `method="sn"`.
- `TriReactor.set_boundary(z=(bottom, top))` takes the pair its docstring
  promises; it raised.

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
