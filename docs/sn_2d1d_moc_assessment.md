# MOC or S_N as the planar engine of GARNET's 2D/1D solver (GPU)

Date: 27 November 2026. Status: **measurements done** (GH200, A100). Follows the [feasibility study](moc_2d1d_feasibility_2026-10-26.md),
which recommended building 2D/1D with planar S_N first and evaluating MOC
afterwards. The S_N 2D/1D solver now exists ([solver](sn_2d1d_solver.md)).

## The question, narrowed

The 2D/1D driver needs from its planar engine:

1. one transport sweep of all planes for a given source (isotropic, plus an
   angular part for P_L), returning scalar flux and moments;
2. net currents on the faces of the CMFD cells;
3. a diffusion operator for DSA on the same cells.

The CMFD, the axial diffusion operator, the implicit axial coupling (a
within-group Krylov solve whose operator is one planar sweep) and the outer
iteration do not care how (1) is computed. MOC would replace the sweep, not
the method. So the question is: **for the same accuracy, is a GPU MOC sweep
cheaper than a GPU S_N sweep, and does MOC need fewer of them?**

Two different comparisons hide in that question, and they give different
answers:

- **A. Same regions** — MOC tracking the existing triangles (flat source per
  triangle, same volume-mixed materials).
- **B. True geometry** — MOC tracking circles and arcs (pin layers, the B4C
  arc), with flat-source regions that follow the material boundaries.

## A. Same regions: work per sweep

For parallel tracks at spacing δ, a track crosses the three line families of
a triangular lattice of side h on average `6 / (π (√3/2) h) = 2.205 / h` times
per cm (Cauchy–Crofton). Per azimuth this gives

```text
MOC segments per triangle  =  (√3/4) h² · 2.205 / (h δ)  =  0.955 h / δ
```

against one S_N cell update per direction (verified against generated tracks
to 0.05 %). Both methods do this per polar angle and per direction (MOC sweeps
each track both ways), so for the same angular quadrature:

| HP-MR mesh | h (cm) | δ = 0.1 cm | δ = 0.05 cm | δ = 0.02 cm |
|---|---|---|---|---|
| refine 8 | 1.93 | 18 | 37 | 92 |
| refine 16 | 0.97 | 9 | 18 | 46 |
| refine 32 | 0.48 | 4.6 | 9 | 23 |

These are MOC segment updates per S_N cell update. Tracks also need spacing
well below the region size, or the region volumes (and hence the flat-source
balance) are sampled badly; the usual rule is several tracks per region
width. So on the same triangles MOC does **5–90 times more updates**. In
arithmetic a segment update (exp, two multiply-adds, an atomic add) is no
cheaper than a step S_N update (a gather of the upwind faces, a division).
On the GPU, however, what an update costs is set by how the work is
scheduled:

- **MOC:** all tracks × polar angles × directions × planes are independent in
  a vacuum-boundary sweep. At refine 8 and δ = 0.05, 20 planes, 2 polar
  angles: 3 million threads, no synchronization inside a sweep. Costs:
  atomics for region tallies, track-length divergence, and segment data
  streamed from memory.
- **S_N levels engine:** a sweep is a sequence of dependency levels (CUDA
  graph replay). Each level updates every cell in the wavefront, for all
  directions, in all stacked planes. Costs: a barrier per level and gathers
  of upwind values.

Measured (`tools/moc_vs_sn_sweep_bench.py`, jobs 320682–320684): one group,
the 20 stacked planes of the pin-resolved HP-MR at refine 8 (422,400
triangles in all, h = 1.93 cm), `n_polar = 2`, `n_azi = 16` (32 directions;
MOC: 8 azimuths over π, both ways, 2 polar angles), mean of 20 sweeps after a
warm-up. The MOC kernel was checked against a NumPy loop of the same
recurrence before timing (fp64 to 2.5e-16, fp32 to 2e-7); the same check with
one sweep direction broken misses by 34 %.

| GH200 (A100) | update unit | ns / update | ms / sweep |
|---|---|---|---|
| S_N step, levels engine (256 levels, CUDA graph) | cell × direction | 1.16 (1.81) | 15.7 (24.5) |
| S_N SCB, levels engine | cell × direction | 3.75 (5.98) | 50.7 (80.8) |
| MOC fp64, δ = 0.1 cm (18 segments per cell and azimuth) | segment × polar × direction | 0.022 (0.037) | 5.5 (9.1) |
| MOC fp64, δ = 0.05 cm (37) | same | 0.025 (0.047) | 12.2 (23.2) |
| MOC fp64, δ = 0.02 cm (92) | same | 0.029 (0.063) | 35.8 (78.1) |
| MOC fp32, δ = 0.1 / 0.05 / 0.02 cm | same | 0.016 / 0.020 / 0.025 | 4.1 / 9.8 / 30.6 |

With 80 planes (GH200) the S_N step sweep takes 52.3 ms (0.97 ns per update)
and SCB 195 ms, MOC fp64 at δ = 0.05 cm 48.0 ms. All three scale nearly
linearly with the plane count. The levels engine is therefore not
latency-bound by its 256 sequential levels; it is slow per update.

**On the GPU an MOC segment update is 40–50 times cheaper than a level-
scheduled S_N update**: one independent thread per track and direction, the
angular flux in a register, segment data shared by every polar angle,
direction and plane (cache reuse). The S_N levels engine runs several gather,
reduce and scatter kernels per level over irregular index lists. This more
than offsets the extra segments: **on the same triangles, an MOC sweep at
δ = 0.05 cm costs 0.8 times a step S_N sweep and 0.24 times an SCB sweep;
at δ = 0.1 cm 0.35 and 0.11 times.** This reverses the expectation from the
update counts alone.

Two caveats. The tracks are synthetic: they have the segment count and
locality of tracking the triangle mesh, but the kernel omits the surface
tallies for the CMFD currents (more atomics) and the flux finalization; a real
solver would cost somewhat more per sweep. And the S_N levels engine is
itself a candidate for the same treatment: a kernel that sweeps one direction
across a plane in registers, as MOC does along a track, could recover much of
the gap.

Accuracy at equal regions also favours neither method by default. Step S_N is
first order and numerically diffusive; SCB is second order. Flat-source MOC
integrates the streaming exactly along each track but keeps the flat-source
error and adds a track-sampling error. On the HP-MR core neither dominates the
error today (next section).

## B. True geometry: where MOC could win

On the pin-resolved HP-MR the leading spatial error is **geometric**: pin
layers and the 1 cm B4C arc are volume-mixed into raster triangles.

- The S_N k converges only to **first order** in the mesh with the drums in:
  refine 48 is still about 120 pcm from the limit (SPH audit §10.6).
- The drum angle produces a **mesh ripple** on k(θ): 7.3 pcm RMS, worst
  −20 pcm, +27 pcm at 88.75° at refine 32
  ([arc-conforming reference plan](arc_conforming_reference_plan.md)).
- Every refinement multiplies the S_N cost by about 4 in 2D, so the error per
  unit cost falls only slowly.

MOC on constructive geometry removes the mixing. Regions follow the pin
layers and the arc, and the arc rotates under fixed tracks: only the drum
disks need re-tracing at each angle. The error left is flat source (reduced
by ring and sector subdivision, or a linear source) and track/angle sampling,
both convergent at higher order than the mixing error. For comparison B the
work counts above do not apply: the region count is set by the geometry
(pin rings and sectors) rather than by the raster, and the comparison is
time-to-accuracy, not time per sweep.

The S_N alternative for the same error is the arc-conforming unstructured
mesh (rotor/stator) of the [plan](arc_conforming_reference_plan.md). It needs
an S_N solver on unstructured triangles, which GARNET's structured `TriGrid`
solver is not. That is comparable effort to an MOC sweep on constructive
geometry, and MOC also handles the circular pins, which the rotor plan does
not.

## Other GPU considerations

- **Memory.** A steady MOC sweep keeps angular flux only at track ends. The
  S_N levels engine keeps per-(cell, direction) buffers, and with SCB corner
  tables of 9 values per cell, direction and group; the feasibility study
  measured 480 MB for 20 layers at refine 2 and 11 groups. Measured peak
  device memory (CuPy pool) on the pin-resolved HP-MR at refine 4, nz = 40
  (211,200 prisms, 11 groups, P2): 2D/1D 5.6 GB (step) and 12.2 GB (SCB),
  full 3D S_N 10.4 GB (step) and 27.2 GB (SCB, six corners, one group's
  tables resident). The planar solve needs half the directions of the 3D one
  at the same polar cosines. At refine 8 and nz = 20 the 3D SCB tables alone
  would be about 8 GB per group.
- **Krylov inner iterations.** The implicit axial coupling applies the planar
  sweep many times per outer. Whatever engine is cheaper per sweep wins
  proportionally; nothing in the coupling favours either.
- **Transients.** Backward-Euler transport needs the old angular flux as a
  source. S_N has it per cell; MOC would need it per segment, or an
  approximation (feasibility study). The 2D/1D solver is steady-state only
  for now, so this does not decide anything yet.
- **Where the time goes.** Measured on GH200, pin-resolved HP-MR at refine 4,
  nz = 10, 11 groups, P2, multigrid CMFD (jobs 320322/320323):

  | | total | planar / 3D sweeps | CMFD eigensolve | diffusion start |
  |---|---|---|---|---|
  | 2D/1D (7 outers) | 643 s | 7.4 s | 465 s | 162 s |
  | full 3D S_N (10 outers) | 234 s | ~23 s | 197 s | — |

  The transport sweeps are about **1 %** of the 2D/1D time and 10 % of the
  3D time. The rest is the 3D CMFD power iteration (`_cmfd_power`: Anderson-
  accelerated power iteration, converged to a fission-source change of 1e-9
  at every outer, each step a multigrid-preconditioned BiCGStab solve per
  group). Counted on a CPU case: 315, 257, 187, ... power iterations per CMFD
  call in 2D/1D, 95, 84, 68, ... in 3D. No planar engine could make the solve
  faster until this cost came down.

  **Since fixed for 2D/1D** ([solver document](sn_2d1d_solver.md#the-cmfd-eigensolve)):
  an inexact CMFD tolerance, then a Wielandt-shifted multigroup CMFD
  assembled and solved on the device (shift 0.03, one AMG V-cycle per group,
  one sweep). Refine 4, step, nz = 20: 795 s → 203 s → 57–70 s. Afterwards:

  | GH200 | total | CMFD | transport sweeps |
  |---|---|---|---|
  | refine 4, step, nz = 20 | 70 s | 49 s | 15 s |
  | refine 4, SCB, nz = 40 | 127 s | 46 s | 70 s |
  | refine 4, SCB, nz = 160 | 380 s | 42 s | 305 s |
  | refine 8, step, nz = 20 | 182 s | 107 s | 53 s |

  The transport now takes 30–80 % of the time and dominates on fine axial
  meshes, so a faster planar sweep pays off directly.

## Recommendation

1. **The CMFD had to be fixed first, and now is (for 2D/1D).** It took ~97 %
   of the 2D/1D time on the GPU; with the inexact, Wielandt-shifted, device
   CMFD it is 10–60 % (above). Full 3D S_N still uses the old CMFD (~85 % of
   its time) and would gain from the same module.
2. **Per sweep, MOC beats the current S_N levels engine on GPU even on the
   same triangles**: 0.8 times the step cost and 0.24 times the SCB cost at
   δ = 0.05 cm. Its kernel is the GPU-natural shape (independent tracks,
   register-resident recurrence); the level-scheduled S_N update is 40–50
   times more expensive than an MOC segment update. Before concluding that
   MOC is faster than S_N in general, the S_N sweep deserves the same
   treatment (a fused per-direction kernel); today's comparison is MOC's
   kernel shape against S_N's level scheduling as much as MOC against S_N.
3. **MOC's larger benefit is geometry.** On constructive geometry (pin rings,
   the rotating B4C arc) it removes the volume-mixing error that keeps the
   HP-MR S_N reference at first-order mesh convergence and causes the k(θ)
   ripple, the error the arc-conforming mesh plan targets for S_N, and with
   the arc rotating under fixed tracks only the drum disks need re-tracing.
   Combined with point 2, a planar MOC engine is the stronger candidate for
   the 2D/1D solver's radial transport, provided the CMFD is fixed first.
   The decision experiment: 2D pin-resolved HP-MR, MOC on constructive
   geometry against S_N on refine 16/32/48 rasters, time to reach a given
   error in k, drum worth, k(θ) ripple and pin RMS, against an extrapolated
   reference.
4. **Keep the 2D/1D driver engine-agnostic.** The planar interface above
   (sweep, face currents, DSA operator) is what an MOC engine has to
   provide. On constructive geometry its CMFD cells would be coarser than its
   flat-source regions (pin cells or the raster triangles), as in MPACT;
   that restriction/prolongation is the one new piece of coupling.
