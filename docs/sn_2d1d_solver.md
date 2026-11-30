# 2D/1D transport with planar S_N: the CMFD solver

Date: 27 November 2026, updated 28 November (SP3 axial, Takeda model 1).
Status: **implemented and verified on CPU and GH200; CMFD tuned; HP-MR
comparison with full 3D S_N done at refine 4 (3D SCB to dz = 0.83 cm,
extrapolated); SP3 axial option; Takeda model 1 compared with MPACT on
equal terms, mesh-converged**.

This updates the [CPU prototype](sn_2d1d_prototype.md) (October 2026) to the
current triangular S_N solver. The equations are unchanged: the *simplified*
2D/1D formulation of the [implementation plan](sn_2d1d_implementation_plan.md),
i.e. radial transport in every axial layer, an isotropic (P0) axial leakage
source, and axial diffusion columns:

```text
Omega_xy . grad psi + Sigma_t psi = S psi + chi F phi / k - L_z phi
L_z phi = (J_z,top - J_z,bottom) / dz,   J_z from the two-point diffusion law
```

What is new is how they are solved, and what the planar solver now carries:

| | Prototype (`SN2D1DSolver`) | Solver (`TriSN2D1DSolver`) |
|---|---|---|
| Planes | one Python solver per distinct layer, one group at a time | all layers in **one** planar `TriSNTransportSolver` on a stacked grid |
| Outer iteration | power iteration around a GMRES fixed-source solve | **3D CMFD**: radial faces drift-corrected to the S_N currents, axial faces the diffusion operator itself |
| Axial coupling | inside the GMRES operator | inside each group's within-group Krylov solve (`axial_coupling="implicit"`), or lagged (`"lagged"`, the classic 2D/1D iteration) |
| Scattering | isotropic | isotropic or **P_L** (`scattering_order`), true total |
| Axial D | 1/(3 Sigma_t) | `"auto"`: **out-scatter transport-corrected** D when the data carry P_L moments, else 1/(3 Sigma_t); also `"material"` |
| Engines | CPU LU / CPU levels | LU, levels, **GPU levels** (CUDA graphs) |
| Radial boundary | vacuum, or periodic with LU | vacuum |

The prototype stays in the code as the independent reference for the fixed
point.

## Stacked planes

`stacked_plane_layout(radial_shape, nz)` places the `nz` copies of the radial
`(nr, nc, 2)` lattice in the rows of one 2D grid, with one inactive row
between consecutive planes. Only the bottom edge of a down triangle and the
top edge of an up triangle cross a row boundary, so the separator row
decouples the planes completely: each one sees its own radial vacuum
boundary. Consequences:

- Every feature of the planar solver applies unchanged: step/SCB, the LU and
  level-scheduled engines, DSA, P_L moments, volume-mixed cells. The 2D/1D
  module adds no transport kernel.
- The Kahn levels of the stack are those of one plane, so a GPU sweep has the
  depth of a single plane with `nz` times wider levels.
- The planes must have the same active footprint (materials may differ by
  layer), and the radial boundary must be vacuum.

## Outer iteration

Each outer iteration:

1. starts (first outer only) from a fine-mesh 3D diffusion eigenpair built
   from the CMFD operator itself with no drift (Marshak current on radial
   vacuum faces). A flat start gives the first sweeps the axial leakage of a
   flat flux at a vacuum end: strongly negative sources, and drift
   coefficients fitted to negative fluxes; the CMFD then failed at every
   outer on the first test problem;
2. solves every group's within-group problem in all layers at once, Gauss-Seidel
   over groups (below);
3. sweeps each group once more with the converged source to get consistent
   (scalar flux, radial face current) pairs;
4. assembles the 3D CMFD operator on the prisms: `TriSNTransportSolver._cmfd_matrix`
   on the stacked grid (radial drift terms, odCMFD damping, removal) plus the
   axial diffusion operator, and solves the CMFD eigenproblem with the shared
   `_cmfd_power` (LU or multigrid, on the device with `cmfd_solver="mg"`);
5. replaces the scalar flux by the CMFD flux and rescales the higher moments.

At the fixed point the transport sweep reproduces the CMFD flux, so the CMFD
balance (S_N radial currents, diffusion axial currents) is the 2D/1D balance.
No separate axial solve is needed: the CMFD contains it.
`result.transport_residual` reports the largest relative difference between
the last sweep and the CMFD flux.

## Axial coupling: why the leakage is not lagged

The classic 2D/1D iteration lags the axial leakage: the planes see
`-L_z phi_old` as a fixed source. With the CMFD above this is **unstable for
thin layers**, as Kelley and Larsen, and Kong et al. (2023), found by Fourier
analysis. A layer-to-layer error mode `e` produces a lagged leakage
`~(4 D / dz^2) e`, so the plane flux error grows like `1/dz^2`, and the drift
coefficients fitted to that plane flux carry it into the CMFD. Measured on a
C5G7-data extrusion (4 x 4 rhombi, h = 1.26 cm, 12 cm high, partly inserted
rod, reflective bottom, vacuum top, step, 4 directions), outer iterations to
`tol_k = 1e-9`:

| Layers (dz) | lagged, w = 1 | w = 0.85 | w = 0.7 | w = 0.5 | implicit |
|---|---|---|---|---|---|
| 2 (6 cm) | 14 | 14 | 13 | 19 | 16 |
| 6 (2 cm) | diverges | 35 | 14 | 23 | 16 |
| 12 (1 cm) | diverges | diverges | diverges | 70 | 16 |
| 24 (0.5 cm) | diverges | diverges | diverges | — | 16 |
| 48 / 96 | — | — | — | — | 16 / 16 |

(`w` under-relaxes the flux the planes' leakage is evaluated from; it changes
the path, not the fixed point.) Relaxation only postpones the problem: the
admissible `w` shrinks with `dz`.

The default `axial_coupling="implicit"` removes the lag. Each group's
within-group problem is solved for all layers together, by flexible GMRES on

```text
(I - T (Sigma_s,gg - L_z)) phi = T q,
```

`T` being the stacked planar sweep. The preconditioner is DSA with the same
"scattering" `Sigma_s,gg - L_z`, i.e. fine-mesh 3D diffusion on the stacked
cells (planar DSA operator plus the axial operator): exact LU on the host,
capped PCG on the device. Planar sweeps stay two-dimensional; the layers
couple through one sparse matrix-vector product per Krylov iteration.
Three things that do **not** work, found on the way:

- *Source iteration with `L_z` implicit.* `L_z` acts as a negative
  within-group scattering of magnitude `~D/dz^2`. The Fourier symbol of
  DSA-accelerated source iteration with scattering ratio `c = -K` reaches
  `|rho| ~ 3` at `K = 100`; it diverged at 12 layers. The DSA-preconditioned
  operator has spectrum `1 - rho` in about `[1, 5]`, which Krylov handles.
- *Implicit diagonal only* (lag the neighbour coupling, take the diagonal
  `Sigma_z = (c_+ + c_-)/dz` implicitly). Stable, with 16 outers at every
  `dz`, but with inner iterations growing from 89 to 4913 between 2 and 96
  layers. Each plane mostly repeats its neighbours' old radial shape, so
  each outer adds little new transport information.
- *Putting `Sigma_z` into the total cross section* (the "transverse leakage
  splitting" used with MOC). It acts on the angular flux, while the leakage
  it replaces is isotropic: it adds an isotropic pseudo-scattering of
  strength `Sigma_z` and isotropizes the planar flux in thin layers. On the
  test above k moved by **+722 pcm**, a different equation.

With the 3D diffusion preconditioner the inner Krylov count grows only from
89 to 217 between 2 and 96 layers, and the outer count is constant:

| Layers | 2 | 6 | 12 | 24 | 48 | 96 |
|---|---|---|---|---|---|---|
| outers | 16 | 16 | 16 | 16 | 16 | 16 |
| within-group Krylov iterations (total) | 89 | 98 | 126 | 163 | 197 | 217 |
| k | 0.0353687010 | 0.0349988035 | 0.0349534538 | 0.0349418646 | 0.0349389445 | 0.0349382130 |

The lagged coupling remains available (`axial_coupling="lagged"`, with
`solve(relaxation=...)`) for comparison and for thick layers, where it needs
no 3D preconditioner.

## Verification

`tests/verification/test_tri_sn_2d1d.py` (17 cases, 2 of them GPU-only):

| Check | Reference | Result |
|---|---|---|
| Isotropic k and flux, both couplings, LU and levels | dense angular step equations assembled independently (prototype test module) | k within 1e-7 pcm |
| P2 scattering, 2 groups with upscatter, out-scatter axial D, LU and levels | **new** dense angular equations with the Legendre kernel `sum_l (2l+1) Sigma_s,l [P_l(O.O') + P_l(O.Obar')]/2` | k within 1e-7 pcm (isotropic dense solve differs by > 100 pcm) |
| z-invariant layers, reflective ends, step/SCB, P0/P2 | original 2D `TriSNTransportSolver` | k within 2e-9, planes identical to 1e-8 |
| SCB fixed point | prototype `SN2D1DSolver` (power iteration around GMRES) | k within 1e-9 |
| Axial D rules | `transport_corrected(m).diffusion`, `1/(3 total)`, `m.diffusion` | 1e-14 |
| Thin layers 2 / 8 / 32 | outer counts within 3; k converges in dz | pass |
| GPU levels vs CPU, P0 and P2 | same solver on CPU | pass on GH200 (k within 2e-8) |

Negative controls (each broken ingredient against tolerance 1e-4 pcm):
separator row removed 2391 pcm; l >= 1 moments dropped 47 pcm;
`D = 1/(3 Sigma_t)` instead of out-scatter 98 pcm; axial operator left out of
the CMFD 1288 pcm; axial operator left out of the Krylov operator (or the
plane leakage left out with lagged coupling) 5.3 pcm, and no convergence.

Against the prototype on the C5G7-data case above (6 layers, LU engine, one
dedicated CPU core of a GPU node, best of 3, prototype tol_k 1e-10 /
tol_source 1e-9, CMFD solver tol_k 1e-11 / tol_source 1e-9):

| Scheme | Solver | k | Δ vs prototype (pcm) | outers | sweeps | t (s) |
|---|---|---|---|---|---|---|
| step | prototype | 0.0349988035 | — | 45 | 204,246 | 5.53 |
| step | CMFD, implicit | 0.0349988035 | +2.7e-7 | 19 | 609 | 0.156 |
| step | CMFD, lagged w = 0.7 | 0.0349988035 | +2.9e-7 | 20 | 641 | 0.158 |
| SCB | prototype | 0.0335305963 | — | 45 | 220,038 | 11.08 |
| SCB | CMFD, implicit | 0.0335305963 | +3.5e-7 | 17 | 588 | 0.205 |
| SCB | CMFD, lagged w = 0.7 | 0.0335305963 | +3.7e-7 | 17 | 557 | 0.195 |

Same fixed point; 35–54 times faster, with about 340 times fewer sweeps. At
6 layers of 2 cm the lagged coupling still converges with relaxation (see the
table above for thinner layers).

## HP-MR: 2D/1D against full 3D S_N

Pin-resolved HP-MR core (`build_hpmr3d_pins`: 11-group ENDF/B-8 pin
constants with P0–P5 moments, net absorption, exact pin-layer blends, B4C arc
volume-mixed; 160 cm fuel, 20 cm Be axial reflectors, vacuum ends), P2
scattering with the true total, planar `n_polar=2, n_azi=16` (32 directions)
against 3D `n_polar=4, n_azi=16` (64 directions, the same absolute polar
cosines), tol_k 1e-7, tol_source 1e-6, multigrid CMFD, GH200, single runs.

### Axial convergence at refine 4, drums in (0°)

Refine 4 is a coarse radial mesh (h = 3.86 cm against 1 cm fuel pins); it is
used here because full 3D S_N can be refined axially there. Inner
iterations: within-group Krylov iterations (2D/1D) or sweeps (3D).

| Method, scheme, nz (dz) | k | outers | inners | t (s) | GB |
|---|---|---|---|---|---|
| 3D step, 10 / 20 / 40 / 80 | 0.810519 / 0.866230 / 0.900945 / 0.920563 | 10–15 | 573–645 | 234–773 | 1.7–21.7 |
| 3D SCB, 10 (20 cm) | 0.840995 | 8 | 502 | 193 | — |
| 3D SCB, 20 (10 cm) | 0.900134 | 8 | 493 | 253 | — |
| 3D SCB, 40 (5 cm) | 0.934528 | 9 | 461 | 383 | 26.6 |
| 3D SCB, 80 (2.5 cm) | 0.951757 | 10 | 422 | 558 | — |
| 3D SCB, 160 (1.25 cm), fused sweep + Wielandt CMFD | 0.959375 | 9 | 394 sweeps | 190 | 49.2 |
| 3D SCB, 240 (0.83 cm), same | 0.961452 | 8 | 368 sweeps | 235 | 76.2 |
| 3D SCB, 320 | out of memory (97 GB of 120) | | | | |
| 2D/1D step, 10 / 20 / 40 / 80 | 0.937945 / 0.939464 / 0.941071 / 0.941661 | 8 | 134–139 | 593–795 | 1.1–10.9 |
| 2D/1D SCB, 10 | 0.959478 | 7 | 120 | 672 | 2.6 |
| 2D/1D SCB, 20 | 0.961078 | 7 | 120 | 810 | 5.9 |
| 2D/1D SCB, 40 | 0.962705 | 7 | 120 | 570 | 11.9 |
| 2D/1D SCB, 80 | 0.963298 | 11 | — | 388 | — |
| 2D/1D SCB, 160 (1.25 cm) | 0.963469 | 10 | — | 729 | — |
| 2D/1D SCB, 40, axial D = 1/(3 Sigma_t) | 0.967118 | 10 | — | — | — |
| 2D/1D SCB, 40, axial D = library D | 0.967118 | 10 | — | — | — |

(2D/1D times are with the exact power-iteration CMFD; see the CMFD section
for the faster solves. Times are single runs on GH200.)

Findings:

- **Full 3D S_N converges slowly in z, step barely at all.** 3D step moves
  by 5571, 3471, 1962 (x1e-5 in k) per halving of dz; 3D SCB with corner
  balance in z by 5914, 3439, 1723, 762. The observed order rises with
  refinement: p = 1.18 from dz = 5/2.5/1.25 cm, 1.35 from 2.5/1.25/0.83 cm.
  The second fit extrapolates to **k ≈ 0.9643**, an upper bound since p is
  still growing. (The earlier first-order extrapolation, 0.969, was wrong
  by ~500 pcm.) A 3D reference at 5–10 cm layers, as first used here, is
  off by thousands of pcm.
- **2D/1D is much less sensitive to dz**: 160, 163, 59, 17 (x1e-5) for SCB,
  second order from dz = 5 cm on (ratio 3.5), limit ≈ 0.96353. Its axial
  operator is diffusion, which handles thick layers.
- **The 2D/1D closure error is therefore about −80 to −100 pcm** (2D/1D
  0.96353 against 3D SCB ≲ 0.9643) on this core, not the +3132 pcm obtained
  against 3D SCB at dz = 5 cm. SP3 axially gives the same (below).
- **The axial D rule is worth ~475 pcm**: 1/(3 Sigma_t) (identical to the
  library D for these data) gives 0.967118 against 0.962705 with the
  out-scatter D. With a flux-weighted *in-scatter* correction,
  Sigma_tr,g = Sigma_t,g − sum_g' Sigma_s1[g'→g] phi_g'/phi_g (per-material
  spectra of the out-scatter solution; D changes by −11 to +6 %), k is
  0.965019 at nz = 40. Both alternatives land above the 3D limit; the
  out-scatter rule (MPACT's) is the closest.
- **Radially the two methods agree**: at nz = 40 the z-integrated fission
  rate per cell agrees to 0.41 % RMS (max 1.5 %), the radial power shares
  within 0.16 %. The axial shape differs most next to the Be axial
  reflectors, where both the 3D discretization and the axial closure are
  hardest.
- On a small test core the 2D/1D-to-3D gap falls to zero with the axial
  leakage (−4.0, −1.7, −0.47, −0.03 % in k for heights 8, 16, 32, 64 cm):
  the two solvers agree where the closure holds.

### Against published 2D/1D errors (MPACT, nTRACER, others)

MPACT and nTRACER use planar MOC with a pin-wise 1D axial solver. MPACT
offers NEM diffusion, SENM, SP3/P3 (production) and S_N. Its axial leakage
in the planes is isotropic and flat per pin, negative sources are handled by
leakage splitting, and its D is 1/(3 (Sigma_t - Sigma_s1)), the out-scatter
rule used here by default (MPACT theory manual v4.4, Eqs. 5.26, 6.21c, 7.5).
nTRACER uses SP3 SENM axially. GARNET's two-point finite-difference
diffusion with isotropic leakage is the simplest form of the method, below
MPACT's NEM diffusion.

| Code, axial solver / leakage | Problem | Δk vs reference (pcm) | Pin power error | Source |
|---|---|---|---|---|
| MPACT, diffusion / SP3, isotropic | VERA problem 3 assembly | −123 / −122 | RMS 0.28 / 0.16 %, max 0.76 / 0.43 % | Collins et al., JCP 326 (2016) |
| MPACT, diffusion / SP3 | Watts Bar 1 core | −81 / −79 | max 3.5 / 2.9 % | Collins et al. (2016) |
| MPACT, NEM / SP3 / S_N isotropic / S_N Fourier leakage | C5G7 3D unrodded, rodded A, rodded B | −122/−122/−178; −60/−58/−71; —; +8/+22/+26 | rodded B max 3.6 % (diffusion), 1.0 % (SP3) | Stimpson, Collins, Downar, NSE 185 (2017) |
| MPACT, same | **Takeda model 1, rodded** (small, leaky; reference ±60 pcm) | **−1238 / −736 / −721 / −4** | reflector flux 4.7 % (diffusion) | Stimpson et al. (2017), Table I |
| MPACT, NEM / P3, isotropic | Takeda model 1, rodded | −950 / −445 | — | Young et al., M&C 2017 |
| PANX (variational nodal), 1D diffusion | C5G7 3D UR / rA / rB | −107 / −157 / −227 | top slice RMS 1.7–2.9 % | Zhang et al., NSE 186 (2017) |
| DeCART, diffusion → NEM-S_N | C5G7 3D UR / rA / rB | −95/−74/−110 → −40/−11/−12 | — | Hursin et al., NSE 176 (2014) (abstract) |
| **GARNET, FD diffusion / SP3, isotropic** | **HP-MR refine 4** | **≈ −90 / ≈ −100** (vs extrapolated 3D S_N) | fission rate RMS 0.41 %, max 1.5 % | this document |
| **GARNET, FD diffusion / SP3, isotropic** | **Takeda model 1, rodded** | **≈ −1258 / ≈ −749** mesh-converged (n = 20, dz = 1 cm: −1401 / −895) | reflector flux 4.6 / 1.6 % (g1) at n = 20, dz = 1 | [Takeda section](#takeda-model-1-equal-terms-with-mpact) |

No 2D/1D-against-3D comparison for a fast or heat-pipe microreactor was found
in the MPACT, nTRACER or PROTEUS literature.

- **HP-MR's ~−90 pcm is at the LWR level.** In LWR assemblies and cores the
  2D/1D-specific error is tens of pcm with SP3 (the ~100 pcm MPACT-KENO
  biases are already present in 2D). On the one small, leaky benchmark,
  rodded Takeda, diffusion axially costs 950–1240 pcm and SP3/P3 or
  isotropic S_N still 445–740 pcm. HP-MR (2 m tall, 20 cm Be axial
  reflectors) is axially large and smooth; Takeda (50 cm, void/rod channel)
  is not. (This bullet first read "−500 pcm, consistent with Takeda", from
  the wrong first-order 3D extrapolation.)
- **The sign matches.** Every diffusion-axial result above under-predicts k
  (diffusion over-estimates axial leakage; Zhang et al. 2017), and the error
  grows with rod insertion and shorter cores.
- **Two error sources, of similar size on leaky cores.** On rodded Takeda,
  moving from diffusion to SP3 or S_N gains ~500 pcm (Stimpson: 502; Young:
  505), and isotropic leakage costs the remaining ~720 pcm: S_N axially with
  isotropic leakage gives −721, with Fourier leakage moments −4. On C5G7 the
  same two terms are 55–120 pcm and ~70 pcm. On HP-MR, diffusion → SP3 is
  −10 pcm (below) while the D rule is worth ~440 pcm.
- **The D rule.** Production 2D/1D uses the out-scatter (P1) transport
  correction, as GARNET does. That 1/(3 Sigma_t) lands closer to the 3D
  limit here should be read as error cancellation (Stimpson et al. found
  isotropic and flat-leakage errors cancelling on C5G7), not as a better
  rule.
- **Pin powers and where the errors sit.** GARNET's 0.4 % RMS / 1.5 % max is
  inside the published 0.2–0.8 % RMS and 0.7–3.5 % max. The literature puts
  the largest errors at axial transport boundary layers -- rod tips, axial
  reflectors, vacuum ends (Collins 2016; Jarrett et al., M&C 2017; Zhang's top
  slice) -- where GARNET's axial shapes differ most.
- **Remedies in the literature**, in order of effect on leaky cores:
  anisotropic axial leakage (Fourier / polar moments in the planes) and an
  SP3 or S_N axial solver. Thin layers do not remove a closure error, and
  below ~1 cm they bring instability (MPACT S_N stopped at 0.89 cm, Kong et
  al. 2023 diverged at 0.6 cm), which GARNET's implicit coupling avoids.

### SP3 axial closure (MPACT's production choice)

`axial_solver="sp3"` replaces the axial diffusion by the 1D SP3 (in 1D, P3)
equations of each pin column, still with an isotropic leakage source in the
planes: the closure MPACT uses in production and nTRACER's (as SP3 SENM).
Module `garnet.axial_sp3`.

With isotropic in-plane sources, the radial transverse leakage among them,
the second SP3 equation loses its source term once the first one is used
to eliminate it:

```text
L          = -d/dz (D1 d(phi0 + 2 phi2)/dz)          (axial leakage)
0          = -d/dz (D2 dphi2/dz) + Sigma_2 phi2 + 2/5 L,   D2 = 9/(35 Sigma_3)
```

For a given scalar flux `phi0` the second line fixes `phi2` (a tridiagonal
solve per column), so `L` is a **linear operator on phi0**,
`L = (B11 - B12 B22^-1 B21) phi0`. Nothing else in the solver changes:

- the within-group Krylov solve applies it implicitly, exactly where the
  diffusion operator was (preconditioned by the diffusion DSA, which is only
  approximate now; FGMRES does not need more);
- the CMFD keeps the diffusion axial operator plus **axial drift terms**
  fitted to the SP3 currents of the transport flux (MPACT's axial D-hat), so
  its sparsity pattern, AMG hierarchy and device assembly are unchanged;
- vacuum ends use Brantley and Larsen's coupled Marshak conditions,
  `J1 = Phi/2 - 3 phi2/8`, `J2 = -3 Phi/40 + 21 phi2/40` (the law of
  GARNET's Cartesian SP3 block), reflective ends zero current in both moments;
- D1 follows `axial_diffusion` (out-scatter by default), and
  `Sigma_2,3 = Sigma_t - sum_g' Sigma_s,l[g -> g']` when the data carry
  those moments (HP-MR has P0–P5), else `Sigma_t`.

Verification (`tests/verification/test_tri_sn_2d1d.py`):

| Check | Result |
|---|---|
| One column, two groups with upscatter, reflector/fuel/reflector, vacuum–vacuum and reflective–vacuum, against GARNET's Cartesian `SP3EigenSolver` on a (1, 1, 40) grid | k within 2e-9 (diffusion form: against `DiffusionEigenSolver`, same) |
| Planar S_N + SP3 axial, isotropic and P2, LU and levels engines, against dense equations carrying phi2 and the Marshak surface values as explicit unknowns | k within 1e-9, fluxes 1e-7 |
| Same on GH200 against CPU (levels engine, P0 and P2) | pass, with the rest of the 2D/1D tests (80 passed, job 347005) |
| Negative controls | phi2 decoupled (diffusion): dk 6e-4–2e-3; Marshak cross terms dropped: 1e-5–3e-4 (column: 1e-4); Sigma_2 = Sigma_t with P2 data: 1e-4; CMFD axial drift dropped: no convergence |

On the 4-layer toy the outer count rises from 15–17 to 19.

HP-MR, refine 4, drums in, SCB, P2, fused sweep, Wielandt CMFD (GH200,
jobs 347006/7; the diffusion k are those of the table above):

| nz (dz) | k, diffusion | k, SP3 | SP3 − diffusion (pcm) | outers diffusion / SP3 | t SP3 (s) |
|---|---|---|---|---|---|
| 20 (10 cm) | 0.961078 | 0.961084 | +0.6 | 7 / 7 | 72 |
| 40 (5 cm) | 0.962705 | 0.962614 | −9.1 | 7 / 7 | 84 (diffusion: 84) |
| 80 (2.5 cm) | 0.963298 | 0.963194 | −10.4 | 11 / 7 | 117 |
| 160 (1.25 cm) | 0.963469 | 0.963367 | −10.2 | 10 / 7 | 232 |
| 40, D1 = 1/(3 Sigma_t) | 0.967118 | 0.967040 | −7.8 | 10 / 7 | 84 |

Refine 8, nz = 20, step (jobs 347009 and the fused rerun above): drums in
0.9577111 (+17 pcm against diffusion), out 1.0580057 (+22 pcm), 9 outers
each, 162 / 151 s against 137 / 129 s with diffusion. The extra time is in
the CMFD eigensolve (115 s against 93 s), whose axial drift now changes
every outer, and the host drift fit (5 s).

Findings:

- **On HP-MR the axial closure is not where the error is.** Diffusion →
  SP3 moves k by about −10 pcm at every layer thickness (+17 to +22 pcm at
  refine 8 with step), against ~500 pcm on rodded Takeda in MPACT. The core
  is 2 m tall with 20 cm Be reflectors: the axial flux is smooth, and the
  SP3 correction to the axial leakage is second order in its curvature.
- **SP3 leaves the D rule's ~430 pcm unchanged** (0.967040 against
  0.962614 at nz = 40). The axial transport correction of the anisotropic
  scattering dominates; the angular closure does not.
- **SP3 costs nothing in iterations** on HP-MR (7 outers, the same inner
  counts). It converges in fewer outers than diffusion at nz = 80 and 160.
- **2D/1D against 3D:** SP3's limit ≈ 0.96338 against 3D ≲ 0.9643: about
  −100 pcm.

## Takeda model 1: equal terms with MPACT

The rendered report, with figures, the stored run records and a `make`
rebuild, is [benchmark-results/takeda-2d1d-mpact](../benchmark-results/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf).
This section keeps the working record.

The one benchmark on which MPACT's 2D/1D closures were compared head to head
(Stimpson, Collins and Downar, NSE 185 (2017), Tables I–II; Young et al.,
M&C 2017) is Takeda model 1 (NEACRP-L-330, 1991): a 30 cm two-group core
in a 10 cm reflector, with a 5 × 5 cm channel that is void (case 1) or
holds a control rod over its full height (case 2). References: k = 0.97800
(case 1) and 0.96240 (case 2), ± 60 pcm (Monte Carlo); region-averaged
fluxes for case 2 (Stimpson Table II). It is small and leaky, so the
closure errors that are tens of pcm on LWR cores and on HP-MR are hundreds
here.

**Model** (`garnet.benchmarks.takeda`, driver `tools/bench_takeda.py`). Full
core (the 2D/1D solver needs vacuum radial faces) on triangular prisms with
n triangle rows per 5 cm (side 10/(n√3) cm): every y interface lies on a
row boundary, triangles cut by an x interface get the volume-weighted blend
of their exact area fractions, and the outer x faces are zigzags whose rows
hold a centred run of triangles sized by error diffusion, so region volumes
are exact to < 0.01 %. Layers of height dz divide 5 cm. Cross sections:
report Appendix 3, transport-corrected, isotropic, D = 1/(3 Σ_tr) in the
axial solver.

**Equal terms.** MPACT's settings (Stimpson Table I): planar MOC, 16 azimuths
and 4 polar angles per octant, isotropic axial leakage, NEM diffusion or
NEM-SP3 axially, 5 cm planes. GARNET: planar S_N with the same quadrature
(`n_polar=4, n_azi=64`), SCB, isotropic leakage, finite-difference (FD)
diffusion or FD SP3 axially, Wielandt CMFD, `tol_k = 1e-7`,
`tol_source = 1e-6` (1e-5 at n = 20, below), one GH200. What differs:
MOC on the exact Cartesian geometry against S_N on blended triangles, and
**nodal against finite-difference axial solvers** -- MPACT's NEM is
converged at 5 cm planes, GARNET's FD is not (below), so GARNET runs thin
layers. Jobs 348801–348804, 351252.

### Rodded core (case 2)

Layer thickness, n = 10 (Δk in pcm; time = solve, after a 2–6 s setup):

| dz (cm) | diffusion Δk | SP3 Δk | SP3 − diff. | outers (diff./SP3) | t SP3 (s) | GPU GB |
|---|---|---|---|---|---|---|
| 5 | −2233 | −1613 | +620 | 7 / 8 | 62 | 2.6 |
| 2.5 | −1887 | −1336 | +551 | 6 / 6 | 30 | 5.2 |
| 1.25 | −1553 | −1041 | +512 | 7 / 6 | 41 | 10.3 |
| 1 | −1497 | −989 | +508 | 7 / 6 | 54 | 12.9 |
| 0.5 | −1416 | −908 | +508 | 7 / 6 | 151 | 25.6 |
| 0.25 | −1394 | −885 | +509 | 7 / 6 | 497 | 48.5 |

Radial mesh, dz = 2.5 cm:

| n (side, cm) | diffusion Δk | SP3 Δk | t SP3 (s) | GPU GB |
|---|---|---|---|---|
| 5 (1.15) | −2235 | −1681 | 9 | 1.3 |
| 10 (0.58) | −1887 | −1336 | 30 | 5.2 |
| 20 (0.29) | −1794 | −1245 | 129 | 20.6 |

At dz = 1, n = 10 → 20 gains +96 (diffusion) and +94 (SP3), against +93 and
+91 at dz = 2.5: the radial and axial mesh errors add.

Quadrature, n = 10, dz = 2.5, SP3 (polar × azimuths over 2π):

| quadrature | 2 × 32 | 2 × 64 | 4 × 32 | **4 × 64 (MPACT)** | 8 × 128 |
|---|---|---|---|---|---|
| Δk (pcm) | −1350 | −1351 | −1336 | **−1336** | −1336 |
| t (s) | 23 | 25 | 24 | 30 | 62 |

Against MPACT (Stimpson Table I–II; region flux errors in %, group 1 / 2):

| Code, axial solver, mesh | Δk (pcm) | fuel | reflector | rod channel | outers | time |
|---|---|---|---|---|---|---|
| MPACT, NEM diffusion, 5 cm planes | −1238 | −1.52 / +0.03 | +4.71 / +4.65 | −0.02 / +1.44 | 17 | 5.5 s, 500 Titan processors |
| MPACT, NEM-SP3, 5 cm planes | −736 | −0.82 / −0.09 | +1.79 / +2.06 | −0.24 / +0.37 | 18 | 5.6 s, 500 Titan processors |
| GARNET, FD diffusion, n = 10, dz = 0.5 | −1416 | −1.57 / +0.04 | +4.92 / +1.93 | +0.36 / +5.44 | 7 | 113 s, 1 GH200 |
| GARNET, FD SP3, n = 10, dz = 0.5 | −908 | −0.87 / −0.08 | +1.98 / −0.67 | +0.12 / +4.21 | 6 | 151 s, 1 GH200 |
| GARNET, FD diffusion, n = 20, dz = 2.5 | −1794 | +0.37 / −0.30 | +3.47 / +5.60 | +1.16 / +4.15 | 7 | 128 s, 1 GH200 |
| GARNET, FD SP3, n = 20, dz = 2.5 | −1245 | +1.05 / −0.43 | +0.44 / +2.72 | +0.88 / +2.84 | 7 | 129 s, 1 GH200 |
| GARNET, FD diffusion, n = 10, dz = 0.25 | −1394 | −1.65 / +0.05 | +4.96 / +1.84 | +0.31 / +5.37 | 7 | 313 s, 1 GH200 |
| GARNET, FD SP3, n = 10, dz = 0.25 | −885 | −0.96 / −0.07 | +2.04 / −0.77 | +0.06 / +4.15 | 6 | 497 s, 1 GH200 |
| GARNET, FD diffusion, n = 20, dz = 1 | −1401 | −1.20 / −0.03 | +4.56 / +3.98 | +0.27 / +3.11 | 7 | 224 s, 1 GH200 |
| GARNET, FD SP3, n = 20, dz = 1 | −895 | −0.47 / −0.16 | +1.59 / +1.37 | +0.05 / +1.96 | 6 | 240 s, 1 GH200 |
| **GARNET, mesh-converged, diffusion / SP3** | **≈ −1258 / ≈ −749 (± 20)** | | | | | |

Mesh-converged k (Richardson): axially at n = 10 the increments 1 → 0.5 →
0.25 cm are +81 / +22 (diffusion) and +81 / +23 (SP3), order 1.9, ≈ +8
beyond 0.25 cm; radially at dz = 2.5 the increments n = 5 → 10 → 20 are
+348 / +93 and +345 / +91, order 1.9, ≈ +34 beyond n = 20. The two
corrections add (above), so from n = 20, dz = 1: −1401 + 111 + 34 ≈ −1256
(diffusion) and −895 + 112 + 34 ≈ −749 (SP3); from n = 10, dz = 0.25:
−1394 + 8 + 127 ≈ −1259 and −885 + 8 + 125 ≈ −752. The ± 20 pcm is the
spread of the two routes plus the uncertainty of the extrapolated tails.
(Computed exactly in the [Takeda report](../benchmark-results/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf):
the two routes' mean, −1258 / −749. Before these runs the estimate was
−1250 / −745 ± 30.) The two largest
runs (3.5 M prisms) first crashed in a CuPy reduction past 2³¹ values,
fixed in `tri_sn._corner_sum` ([fused sweep
document](fused_sweep.md#setup-and-current-folds-on-large-stacked-meshes-takeda)).

### Void channel (case 1)

| Mesh | diffusion Δk | SP3 Δk | outers | t diff. / SP3 (s) |
|---|---|---|---|---|
| n = 10, dz = 5 | −3539 | −2574 | 7 / 7 | 79 / 84 |
| n = 10, dz = 1 | −2803 | −1949 | 7 / 7 | 81 / 117 |
| n = 10, dz = 0.5 | −2724 | −1871 | 8 / 7 | 252 / 424 |
| n = 5 / 10 / 20, dz = 2.5 | −3413 / −3188 / −3151 | −2521 / −2293 / −2256 | 7 | 190 (n = 20) |

MPACT's 2D/1D did not converge on case 1 (Young et al. 2017; the void
channel's isotropic axial leakage drives the planar sources negative). GARNET
converges every case 1 run in 7–9 outers: the axial leakage is inside each
group's Krylov solve, not a lagged source (see
[Axial coupling](#axial-coupling-why-the-leakage-is-not-lagged)), and
negative planar sources need no splitting. The closure error is about twice
case 2's: SP3 − diffusion is +850 to +970 pcm, and SP3 is still ~1800 pcm
low at the finest mesh. MPACT's S_N with Fourier leakage moments is the
published remedy for this (case 2: −721 isotropic, −4 with two moments).

### Why the layers must be thin: the axial FD discretisation

The k gain per halving of dz in the 2D/1D runs (+346, +334 pcm from 5 to
1.25 cm) does not look second order. Quarter-core Takeda case 2 with GARNET's
Cartesian 3D FD solvers (h = 1.25 cm radially, CPU, seconds each) shows the
same sequence with only dz varied:

| dz (cm) | 5 | 2.5 | 1.25 | 0.625 | 0.3125 |
|---|---|---|---|---|---|
| 3D FD diffusion Δk | −4032 | −3673 (+359) | −3339 (+334) | −3218 (+121) | −3184 (+34) |
| 2D/1D, FD diffusion axially (n = 10) | −2233 | −1887 (+346) | −1553 (+334) | 0.5: −1416 | 0.25: −1394 (+22) |
| 3D FD SP3 Δk | −1048 | −778 (+270) | −487 (+291) | −372 (+115) | −337 (+35) |

So the dz dependence is the FD axial discretisation, not the 2D/1D coupling:
it is pre-asymptotic until dz ≲ 1 cm, because the reflector's thermal
diffusion length is ~3.2 cm (√(D₂/Σa₂) = √(0.203/0.0203)) and a 5 cm cell
cannot carry the thermal peak at the core–reflector interface or the
vacuum end. A nodal solver (polynomial or analytic expansion within each
node) carries it, which is why MPACT's and nTRACER's 5 cm planes suffice.

Higher axial closures, same Cartesian 3D FD check (Δk, pcm):

| dz | SP3 | SDP1 | SP5 | SDP2 | SP7 | SDP3 |
|---|---|---|---|---|---|---|
| 1.25 | −487 | −492 | −403 | −390 | −394 | −393 |
| 0.625 | −372 | −378 | −289 | −278 | −282 | −281 |

In full 3D, SDP2 is P_N-converged (within 4 pcm of SP7 and SDP3) and 90 pcm
above SP3. In 2D/1D only the axial closure changes, and diffusion → SP3
there is worth +510 pcm against +2850 in full 3D, so SP3 → SDP2 axially
should be worth ~15–30 pcm: inside the reference's ± 60 pcm, and not
MPACT's closure. Not implemented.

### Full 3D S_N on the same prisms (supporting)

`TriSNTransportSolver`, n = 5, SCB with second-order axial corners,
Wielandt CMFD:

| case | dz (cm) | quadrature | Δk | outers | t (s) | GPU GB |
|---|---|---|---|---|---|---|
| 2 | 2.5 / 1 / 0.5 | 4 × 64 / 4 × 64 / 2 × 32 | −1862 / −645 / −516 | 7 / 7 / 8 | 19 / 22 / 16 | 33 / 75 / 41 |
| 1 | 2.5 / 1 / 0.5 | 4 × 64 / 4 × 64 / 2 × 32 | −1896 / −614 / −466 | 7 / 8 / 8 | 19 / 26 / 18 | 33 / 75 / 41 |

3D S_N has no closure error, and its void-channel result is as good as the
rodded one. It has its own slow axial convergence (SCB, −1862 → −645 from
dz = 2.5 to 1). At n = 5 it is not radially converged (2D/1D gains
+350 pcm from n = 5 to 10), and the 512-direction n = 10 runs do not fit on
one GPU, so it is a cross-check, not a reference. At n = 5, dz = 0.5 it lies
~730 pcm above 2D/1D SP3 at the same mesh (−908 − 345 ≈ −1250, from the
n = 10 run and the n = 5 → 10 shift): the size of MPACT's isotropic-leakage
error on this case (S_N axially: −721 isotropic, −4 with Fourier moments).

### Findings

- **Accuracy on equal terms matches MPACT.** Mesh-converged, GARNET's
  2D/1D gives −749 (SP3) and −1258 (diffusion) pcm against MPACT's −736 and
  −1238: 13 and 20 pcm apart, inside the reference's ± 60 pcm and the
  ± 20 pcm of the extrapolation. The closure effect is MPACT's: SP3 −
  diffusion = +508 pcm against +502. On a finite mesh GARNET is lower: the
  finest single runs (n = 20, dz = 1) are −895 / −1401.
- **Region fluxes.** The fuel fluxes and the fast reflector flux match
  MPACT's errors to 0.1–0.4 % at n = 20, dz = 1 (diffusion: fuel g1 −1.20
  against −1.52, reflector g1 +4.56 against +4.71; SP3: −0.47 against
  −0.82, +1.59 against +1.79). The thermal fluxes converge only first order
  in the triangle size (blended cells at the x interfaces, zigzag outer
  faces): rod channel g2 (SP3) +10.4 / +5.3 / +2.8 % at n = 5 / 10 / 20
  (dz = 2.5), +4.4 / +2.0 % at n = 10 / 20 (dz = 1); reflector g2
  −3.0 / +1.0 / +2.7 % (dz = 2.5), −0.4 / +1.4 % (dz = 1). Extrapolated
  linearly in the side, the SP3 channel g2 error is ≈ −0.5 % and the
  reflector g2 ≈ +3 %, against MPACT's +0.4 and +2.1 %: comparable, but
  within ~1 %, not to the 0.1 % of the fuel. A converged thermal comparison
  needs n ≥ 40 or a mesh conforming to the x interfaces.
- **Quadrature is converged** at MPACT's 4 × 16 per octant: ≤ 15 pcm from
  2 × 32 to 8 × 128.
- **Robustness.** Case 1, which MPACT's 2D/1D did not converge, converges
  in 7–9 outers with either closure. Outers: 6–9 against MPACT's 17–18.
- **Cost.** The finest runs take 4 minutes (n = 20, dz = 1, 48.5 GB) to
  8 minutes (n = 10, dz = 0.25, SP3) on one GH200; 1–3 minutes at
  dz = 0.5–2.5. MPACT: 5.5 s on 500 Titan processors (≈ 46
  processor-minutes), with 5 cm planes. At dz = 0.5, 84 % of GARNET's time is
  the planar sweeps of 100 layers (90 % at dz = 0.25). Thick layers are not cheap
  either: at dz = 5 the planes take 5 s and the Wielandt CMFD eigensolve
  41–52 s, with retries (case 1).
- **What separates GARNET from MPACT is the axial discretisation, not the
  2D/1D machinery.** Converged, the two agree to 13–20 pcm; to get there,
  GARNET's FD axial solve needs ~10–20 × more layers than MPACT's nodal
  solve.

### Future work: a nodal axial solver

An SP3 nodal axial solver (NEM with quartic flux and quadratic transverse
leakage, or analytic/SENM as in nTRACER) per pin column, at 5 cm layers:

- coupling as for the current SP3 option: the nodal currents enter the CMFD
  through the axial drift bands (`_axial_drift`, MPACT's D-hat), and the
  planar Krylov solve takes the drift-corrected FD operator as its implicit
  axial term (exact at the fixed point);
- expected payoff on Takeda: dz = 0.5 accuracy at dz = 5, i.e. 10 × fewer
  planes (151 s → ~15 s, 25.6 → 2.6 GB), *if*
- the thick-layer CMFD is fixed first: at dz = 5 the Wielandt eigensolve
  (41–52 s) is 80 % of the run, and the drift from a nodal solve is likely larger
  than SP3's.

HP-MR would gain little in k (its axial closure is worth ~10 pcm), but the
same 10 × fewer layers. SDP2 is a later option on top of the nodal kernel.

## The CMFD eigensolve

On the GPU the transport sweeps are a small part of the solve; the 3D CMFD
eigenproblem dominates (in full 3D S_N too). Three versions, same fixed
point (k equal to the outer tolerance in every run below):

1. **Exact power CMFD** (`cmfd_eigen="power"`, the original): Anderson-
   accelerated power iteration (`_cmfd_power`) converged to 1e-9 at every
   outer, host assembly, `pyamg` hierarchy rebuilt per group per outer.
2. **Inexact power CMFD** (`"power"`, now): the CMFD stopping tolerance is
   tied to the outer residual, `min(1e-4, max(1e-10, 0.01 min(rel, residual)))`;
   early outers do not converge a CMFD built on unconverged drift
   coefficients, the last ones are tight.
3. **Wielandt CMFD on the device** (`cmfd_eigen="wielandt"`, module
   `garnet._cmfd_2d1d`): fixed-pattern assembly on the array backend (equal to
   `_cmfd_matrix` + axial bit for bit), shift k_s = k (1 + `cmfd_shift`),
   each shifted system solved by FGMRES over all groups from a zero start,
   right-preconditioned by group Gauss-Seidel sweeps with AMG group solves
   (hierarchy built once per group from the symmetric no-drift operator,
   coarsest level inverted densely on the device). Re-anchored when k_s/k
   leaves [1 + shift/2, 1 + 2 shift]. A warm start was a bug: the previous
   flux nearly solves the shifted system, so FGMRES returned it at once and
   faked a fixed point.

Pin-resolved HP-MR, refine 4, drums in, GH200, single runs:

| Case | CMFD | k | outers | CMFD (s) | start (s) | assembly (s) | total (s) |
|---|---|---|---|---|---|---|---|
| step, nz = 20 | exact power | 0.9394638 | 8 | 608 | 147 | 23 | 795 |
| step, nz = 20 | inexact power | 0.9394638 | 14 | 105 | 37 | 38 | 203 |
| step, nz = 20 | Wielandt 0.3 | 0.9394638 | 9 | 247 | 12 | 0 | 274 |
| step, nz = 20 | Wielandt 0.1 | 0.9394638 | 8 | 119 | 10 | 0 | 143 |
| SCB, nz = 40 | exact power | 0.9627048 | 7 | 277 | 142 | 47 | 570 |
| SCB, nz = 40 | inexact power | 0.9627048 | 8 | 67 | 31 | 44 | 218 |
| SCB, nz = 40 | Wielandt 0.3 | 0.9627048 | 7 | 177 | 13 | 0 | 263 |

The inexact CMFD gives 2.6–3.9 times. The device assembly removes the host
assembly and per-outer AMG setup (and the CMFD start drops to 5–13 s). The
Wielandt eigensolve then needed tuning. The first configuration (shift 0.3,
group solves by AMG-preconditioned BiCGStab to 10 %, two Gauss-Seidel sweeps)
was slower than the inexact power iteration: at shift 0.3 the shifted
iteration contracts only by ~0.9 per step on this loosely coupled core, and
each FGMRES step cost 22 group solves of ~3 BiCGStab iterations. Step,
nz = 20, all k = 0.9394638:

| Shift | group solve | sweeps | shifted / FGMRES / group solves | CMFD (s) | total (s) |
|---|---|---|---|---|---|
| 0.3 | BiCGStab | 2 | 176 / 3256 / 209,033 | 247 | 274 |
| 0.1 | BiCGStab | 2 | 89 / 1698 / 108,693 | 119 | 143 |
| 0.1 | BiCGStab | 1 | 94 / 2501 / 84,136 | 98 | 120 |
| 0.03 | BiCGStab | 2 | 54 / 1163 / 74,613 | 81 | 104 |
| 0.1 | 1 V-cycle | 2 | 96 / 3534 / 77,748 | 74 | 95 |
| 0.1 | 1 V-cycle | 1 | 100 / 4529 / 49,819 | 55 | 76 |
| **0.03** | **1 V-cycle** | **1** | 61 / 3355 / 36,905 | **38** | **57** |

A small shift contracts much faster and the cheapest preconditioner wins
although FGMRES needs more steps: **57 s, against 203 s for the inexact power
CMFD and 795 s for the original** (3.6 and 14 times). These are the
defaults (`cmfd_shift=0.03`, `cmfd_options=dict(group_solve="vcycle",
sweeps=1)`).

A small shift has one hazard: when the outer's k lags the CMFD eigenvalue by
more than the shift (early outers, the lagged coupling), k_s falls below the
eigenvalue, the shifted operator is indefinite and the flux goes negative.
A failed shifted solve is therefore retried once with a 10 times larger
shift (`result`: `solver.cmfd_retries`). Without the retry the lagged-
coupling dense-reference tests diverge (k = inf); with it they pass with 2
retries in 18 outers.

A second failure mode showed on Takeda (n = 10, dz = 5): with strong axial
drift and thick layers the one-V-cycle AMG, built from the no-drift
operator, stops preconditioning; the shifted FGMRES stalls (≈ 190 of 200
steps per solve) and returns a pair whose Rayleigh ratio differs from its k
by 4e-5 (0.945938 against 0.945896). The outers then stalled with a
transport–CMFD residual of 1.3e-3, 27 pcm below the power CMFD's
0.9461634. Three changes (`_cmfd_2d1d.py`, `sn_2d1d.py`):

- the consistency check is now `|k_ratio − k| ≤ max(1e-6, 10 tol) k`
  (was 100 tol), so a stalled solve is reported as a failure;
- after the 10 × shift retry fails, the group solve switches from
  `"vcycle"` to `"bicgstab"` for the rest of the solve
  (`solver.cmfd_group_solve_switches`);
- if that fails too, the outer falls back to the host power CMFD
  (`solver.cmfd_fallbacks`).

On that case: 6 outers, k = 0.9461634, 18 s (host LU: 337 s; the stalled
version did not converge). `test_wielandt_cmfd_failures_recover_to_the_same_solution`
forces the V-cycle (and then every Wielandt solve) to fail and checks the
recovered k and flux against the plain run; with the power fallback broken
too it fails.

With the defaults (jobs 324312/3, GH200, single runs):

| Case | k | outers | CMFD (s) | transport (s) | total (s) | GB | retries |
|---|---|---|---|---|---|---|---|
| refine 4, step, nz = 20 | 0.9394638 | 8 | 49 | 15 | 70 | 2.4 | 0 |
| refine 4, step, nz = 20, shift 0.01 | 0.9394638 | 8 | 80 | 13 | 101 | 2.4 | 0 |
| refine 4, SCB, nz = 40 | 0.9627048 | 7 | 46 | 70 | 127 | 11.3 | 0 |
| refine 4, SCB, nz = 160 | 0.9634688 | 7 | 42 | 305 | 380 | 45.1 | 0 |
| refine 8, step, nz = 20, drums in (0°) | 0.9575406 | 9 | 107 | 53 | 182 | 9.5 | 0 |
| refine 8, step, nz = 20, drums out (180°) | 1.0577774 | 9 | 94 | 54 | 167 | 9.5 | 1 |

(The same step nz = 20 configuration took 57 s in the tuning job with the
same iteration counts, 3355 against 3351 FGMRES steps: ±20 % between runs on
the shared GH200 nodes.) SCB nz = 40: 127 s against 218 s inexact power and
570 s originally. Transport is now as expensive as the CMFD. Shift 0.01 is
slower than 0.03 (5846 FGMRES steps). SCB nz = 160 (844,800 prisms): 380 s against 729 s
with the inexact power CMFD; the CMFD (42 s) no longer grows with nz, the
planar sweeps (305 s) dominate. Drum worth in 2D/1D at refine 8, step,
nz = 20: 9896 pcm (3D SCB at this mesh: 9474 pcm, [fused sweep
document](fused_sweep.md#full-3d-pin-resolved-hp-mr)).

### Against full 3D on the same prisms (refine 8, nz = 20)

With the [fused sweep](fused_sweep.md) and the step currents folded on the
device (`_step_currents_dev`: only J6 leaves the GPU, not the M x N angular
flux), GH200, jobs 342740 (2D/1D) and 335021 (3D):

| Method | Drums | k | outers | planes / 3D transport (s) | current sweeps (s) | CMFD (s) | total (s) | GB |
|---|---|---|---|---|---|---|---|---|
| 2D/1D step, levels sweep | in | 0.9575406 | 9 | 17.3 | 35.6 | 107 | 182 | 9.7 |
| 2D/1D step, **fused + device fold** | in | 0.9575406 | 9 | 9.4 | 7.7 | 98 | **137** | **8.6** |
| 2D/1D step, **fused + device fold** | out | 1.0577774 | 9 | 9.0 | 7.6 | 93 | **129** | **8.6** |
| 3D SCB six corners, P2, fused + Wielandt | in | 0.9148577 | 8 | 28 | 15 (+ 19 moment sources, folds) | 40 | **97** | 26.7 |
| same | out | 1.0016742 | 8 | 32 | — | 50 | **110** | 26.7 |

(2D/1D: 32 planar directions; 3D: 64. The 2D/1D total includes its
17–20 s diffusion start.) **At equal mesh 2D/1D is now 1.2–1.4 times slower
than 3D and uses a third of the memory**; its transport is 3–4 times cheaper
(17 s against ~60 s), its CMFD 2–2.4 times dearer. At equal *accuracy* the
comparison reverses: 3D at nz = 20 is thousands of pcm from its axial limit
(refine 4 above), 2D/1D ~250 pcm, and 3D at nz >= 160 does not fit one GPU at
refine 8.

**Why the 2D/1D CMFD needs more FGMRES steps** (5,600 against 1,700–2,300,
from 57 shifted solves of ~100 steps against 39 of ~44): not the stacked
layout, the AMG hierarchy (both 4 levels, operator complexity 1.52) or the
solver settings, but the operator. Same diffusion eigensolve on both no-drift
operators (r8 nz20, tol 1e-6, AMG rebuilt from each, jobs 342518-343326):

| Operator | k | shifted solves | FGMRES |
|---|---|---|---|
| 3D CMFD | 0.98677 | 8 | 336 |
| 3D CMFD minus its axial odCMFD damping | 1.01641 | 7 | 613 |
| 2D/1D, axial D = 1/(3 Sigma_t) | 1.01641 | 7 | 659 |
| 2D/1D, D = 1/(3 Sigma_t), plus the 3D axial damping | 0.98677 | 8 | 336 (equals the 3D operator to 3e-14) |
| 2D/1D, out-scatter D (default) | 1.01186 | 7 | 796–823 |
| same, plus the 3D axial damping | 0.98286 | 7 | 363 |
| same, AMG built from the damped operator only | 1.01186 | 7 | 786 |

The 3D CMFD adds the odCMFD thick-cell term 0.25 max(0, 1 - 1/tau),
tau = Sigma_t dz, to every axial face; at dz = 10 cm it exceeds D/dz, and the
drift fitted to the transport currents removes it at convergence. That makes
the 3D CMFD operator more diffusive axially and its shifted solves easier. In
2D/1D the axial diffusion *is* the model, and giving the CMFD the same damping
with a compensating drift (same fixed point, verified to 1e-10 in k)
cut each shifted solve to the 3D cost but tripled the outer iterations
(9 -> 27-28, 137 -> 252 s at refine 8): the axial shape then converges only
through the lagged drift, while in 3D the sweep refreshes the axial currents
every outer. Damping only the AMG hierarchy gains 4 %. Not adopted. Shift
0.1 instead of 0.03 saves 25 % of the FGMRES steps on this eigensolve, but
was slower over a full solve in the tuning above.

## Use

```python
from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins
from garnet.sn_2d1d import TriSN2D1DSolver

p, pins = build_hpmr3d_pins(refine=8, nz=20, drum_angle_deg=0.0)
solver = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                         mix_material=p.mix_material, mix_weight=p.mix_weight,
                         axial_bc="vacuum", n_polar=2, n_azi=16, scheme="step",
                         scattering_order=2, device="gpu", cmfd_solver="mg")
result = solver.solve(tol_k=1e-7, tol_source=1e-6)
assert result.converged
flux = result.flux                       # (G, nr, nc, 2, nz)
```

`tools/bench_2d1d_hpmr.py` runs the HP-MR comparison and
`tools/moc_vs_sn_sweep_bench.py` the sweep-cost comparison with MOC
([assessment](sn_2d1d_moc_assessment.md)).

## Limits

- Radial boundary vacuum only (the separator rows rely on it); constant
  active footprint in z; uniform layers.
- The axial closure is diffusion or SP3 with an isotropic leakage source.
  Axial refinement converges to the 2D/1D solution, not to 3D transport;
  near strong axial absorbers, void channels and in the axial reflectors the
  closure error has to be measured against 3D S_N (HP-MR and Takeda above).
- The axial solvers are finite-difference: on leaky cores they need layers
  ≲ 1 cm (Takeda: 1 cm is still ~80 pcm short), where nodal solvers use
  5 cm. A nodal axial solver is future work
  ([Takeda](#future-work-a-nodal-axial-solver)).
- A transport–CMFD residual floor of ~4e-6 appeared at n = 20, dz = 5 on
  Takeda (k converged to 1e-15, flux change 4e-8 per outer, 1372 cells with
  negative planar sources). Not diagnosed; those runs used
  `tol_source = 1e-5`.
- Steady state only, forward only. The transient (`t_*`) and adjoint paths of
  the planar solver are not wired through.
- With anisotropic scattering the within-group Krylov vector holds all flux
  moments of all layers: `(1 + J) N` per group, `J = 5` for P2 in 2D.
