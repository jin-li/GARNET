# 2D/1D transport with planar S_N: the CMFD solver

Date: 27 November 2026, updated 28 November (SP3 axial, Takeda model 1) and
1 December (nodal axial solver, SDP_N closures, thick-plane CMFD).
Status: **implemented and verified on CPU and GH200; CMFD tuned; HP-MR
comparison with full 3D S_N done at refine 4 (3D SCB to dz = 0.83 cm,
extrapolated); SP3 axial option; Takeda model 1 compared with MPACT on
equal terms, mesh-converged; nodal (NEM) axial solver converged at MPACT's
5 cm planes**.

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
| MPACT, NEM / SP3 / S_N isotropic / S_N 2 Fourier moments | C5G7 3D unrodded, rodded A, rodded B (het. pins) | −122/−122/−178; −60/−58/−71; −56/−57/−71; +8/+22/+26 | rodded B max 3.55 % (diffusion), 0.95 % (SP3) | Stimpson, Collins, Downar, NSE 185(2) (2017), Tables IV, VI, VII |
| MPACT, same | **Takeda model 1, rodded** (small, leaky; reference ±60 pcm) | **−1238 / −736 / −721 / −4** (explicit angular leakage: 0) | reflector flux 4.7 % (diffusion) | Stimpson et al. (2017), Table I |
| MPACT, NEM / P3, isotropic | Takeda model 1, rodded; void case not converged | −950 / −445 | — | Young, Collins, Martin, M&C 2017, Table III |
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
rebuild, is [vv/validation/takeda-2d1d-mpact](../vv/validation/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf).
This section keeps the working record.

The one benchmark on which MPACT's 2D/1D closures were compared head to head
is Takeda model 1. Sources: S. Stimpson, B. Collins and T. Downar, "A 2-D/1-D
transverse leakage approximation based on azimuthal, Fourier moments",
Nucl. Sci. Eng. 185(2) (2017), doi:10.1080/00295639.2016.1272360, accepted
manuscript [OSTI 1344985](https://www.osti.gov/servlets/purl/1344985),
Section III.A, Tables I–III; and M. T. H. Young, B. Collins and W. R. Martin,
"2-D/3-D reactor analysis using orthogonal-mesh S_N with embedded 2-D method
of characteristics", Proc. M&C 2017, Jeju, Table III
([PDF](https://www.kns.org/files/int_paper/paper/MC2017_2017_1/P058S01-11YoungM.pdf)).
(Earlier versions of this page and of the Takeda report gave the first paper
a wrong title, "Axial transport solvers for the 2D/1D scheme in MPACT".)
Takeda model 1 (NEACRP-L-330, 1991): a 30 cm two-group core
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

**Equal terms.** MPACT's settings (Stimpson Table I): planar MOC, 0.01 cm
rays, 16 Chebyshev azimuths and 4 Gauss polar angles per octant, isotropic
axial leakage, NEM diffusion or NEM-SP3 axially. The plane height of
Stimpson's Tables I–II is not stated (their Table III refines it to 2.5 and
1.0 cm: +9 / +11 pcm with explicit leakage); Young et al. run MPACT's 2D/1D
on the same problem with 5 cm planes and a 1/15 cm square MOC mesh and get
−950 / −445 pcm (NEM / P3, 28 / 20 iterations), about 290 pcm above
Stimpson's −1238 / −736 for the same nominal closures, a difference neither
paper explains. The comparison below is against Stimpson (region fluxes and
the full set of closures). GARNET: planar S_N with the same quadrature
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
| MPACT, NEM diffusion | −1238 | −1.52 / +0.03 | +4.71 / +4.65 | −0.02 / +1.44 | 17 | 5.5 s, 500 Titan processors |
| MPACT, NEM-SP3 | −736 | −0.82 / −0.09 | +1.79 / +2.06 | −0.24 / +0.37 | 18 | 5.6 s, 500 Titan processors |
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
(Computed exactly in the [Takeda report](../vv/validation/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf):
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

MPACT's 2D/1D (NEM and P3) did not converge on case 1 (Young et al. 2017,
who attribute it to the diffusion- and P_N-based axial solvers becoming
ill-conditioned where the total cross section is small; their 2-D/3-D method
gives −73 pcm on case 1 and +6 pcm on case 2). GARNET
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
node) carries it, which is why MPACT's nodal planes suffice (Stimpson Table
III: refining them to 2.5 / 1.0 cm moves the explicit-leakage k by +9 / +11
pcm).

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
  processor-minutes), on nodal planes. At dz = 0.5, 84 % of GARNET's time is
  the planar sweeps of 100 layers (90 % at dz = 0.25). Thick layers are not cheap
  either: at dz = 5 the planes take 5 s and the Wielandt CMFD eigensolve
  41–52 s, with retries (case 1).
- **What separated GARNET from MPACT was the axial discretisation, not the
  2D/1D machinery.** Converged, the two agree to 13–20 pcm; to get there,
  GARNET's FD axial solve needs ~10–20 × more layers than MPACT's nodal
  solve. The [nodal axial solver](#nodal-axial-solver-nem) (December 2026)
  removes that: 5 cm planes, 26–33 s at n = 10
  ([against MPACT](#garnet-against-mpact-on-equal-terms)).

### Nodal axial solver

Implemented (December 2026): `axial_discretization="nodal"`, see
[Nodal axial solver (NEM)](#nodal-axial-solver-nem) below. The FD results
above stay as the reference for what the nodal solver replaces.

## Nodal axial solver (NEM)

`axial_discretization="nodal"` (module `garnet.axial_nodal`) replaces the
finite-difference axial currents by those of the nodal expansion method:
MPACT's NEM and NEM-SP3, and beyond them SP5 and the simplified double-P_N
closures SDP1 and SDP2 (`axial_solver="sp5"`, `"sdp1"`, `"sdp2"`, nodal
only). The FD discretization stays the default.

**Kernel.** Every closure is written in the diffusive U-form of
`garnet.spn` (Carreño et al., Ann. Nucl. Energy 207 (2024) 110675): M = N + 1
pseudo-flux moments per group and pin column,
`-D_i U_i'' + sum_j A_ij U_j = u_i q`, `D_i = 1/((4i-1) Sigma_{2i-1})`,
`A = sum_m c^(m) Sigma_{2m-2}`, phi0 = v·U, with GARNET's coefficient tables
and Marshak vacuum matrices (diffusion = SP1; SP3 is the closure of
`axial_sp3` with U_2 = 3 phi2). In each node every U_i is a quartic Legendre
expansion and the source is quadratic; the 5 M unknowns of a node follow
from the weighted-residual P0, P1, P2 moments of the M equations and its 2 M
surface values. The node problem is linear: its response (surface currents,
average, first two phi0 moments as functions of its surface values and
source moments) is a batched small dense solve, and continuity of U and of
every moment current plus the boundary laws give one M × M block-tridiagonal
system per column. On the GPU the whole nodal solve runs in CuPy (0.5–1 s
per Takeda run at n = 10; 4–9 s on the host, where batched solves of tiny
matrices are overhead-bound).

**Fixed-source form.** The node averages are unknowns: the source comes
from the transport fluxes of all groups (fission with the outer's k,
in-scatter) minus the radial transverse leakage, with the within-group
scattering implicit. A first version that imposed the transport averages and
dropped the node balance (the "fixed-average" form) oscillated with period 2
and diverged on a 1D bare slab: averages inconsistent with the balance
produce exaggerated currents.

**Coupling.** The drift bands (MPACT's axial D-hat, `drift_bands`) make the
FD diffusion operator reproduce the nodal currents for the *nodal*
averages. The CMFD takes them on its axial faces, and the within-group
Krylov solve of the next outer takes the drift-corrected operator as its
implicit axial term (exact at the fixed point, where nodal averages,
transport and CMFD fluxes coincide). Fitting the drift to the transport
flux instead converged in 111 iterations against 12 on a 1D slab at 5 cm,
and not at all at 2.5 cm. On Takeda at 5 cm |D̂|/D̃ stays below 0.92 and no
axial off-diagonal turns positive; the positivity-preserving drift form
(`axial_drift_positive`) gives identical iterations and is off by default.

**Radial transverse leakage.** The node-average radial leakage comes from the
current sweep's face currents (`radial_leakage`, the radial terms of the CMFD
operator). It is split: a positive leakage is the implicit pseudo-absorption
TL/phi, a negative one (in-leakage, e.g. radial reflector columns) an
explicit source. Subtracting a large positive leakage explicitly (classic
NEM) produced negative node averages on radially leaky cores and stopped the
solve. Its shape in the node (`nodal_transverse`):

- `"quadratic"` (default; classic NEM, MPACT): an explicit lagged moment
  correction gives the total leakage the quadratic fitted to the node and
  its two neighbours;
- `"flux"`: the shape of the flux (exact for a separable flux in an axially
  uniform region).

Takeda case 2, n = 10, diffusion (Δk in pcm; FD thin-layer limit ≈ −1386):

| dz | quadratic | flux shape |
|---|---|---|
| 5 cm | −1384 | −1336 |
| 2.5 cm | −1389 | −1372 |

The quadratic shape makes 5 cm planes axially converged; the flux shape is
second order (+50 at 5 cm). The exception is the small, extremely leaky test
core of the tests (k = 0.30, one 5 cm reflector node per end), where the
quadratic fit across the core/reflector interfaces overshoots (+194e-5 at
5 cm against −13e-5, both ~1e-5 at 1.25 cm).

**Source moments** are lagged: each nodal call makes `nodal_sweeps = 3`
Gauss–Seidel passes over the groups (1 → 3 sweeps: 33 → 22 outers on the
small core at 5 cm, diffusion; 23 → 14 with SP3; same k to 10 digits).
`nodal_updates > 1` repeats CMFD → nodal → drift → CMFD within an outer (17
/ 13 outers with 3 passes): not the default, since each pass costs a CMFD
eigensolve.

**Memory.** The node responses of all groups are kept over the sweeps of a
call, and the batched solves that build them need several times their size in
temporaries: about 0.11 MB per pin column for 7 groups, 12 nodes and SP3
(`AxialNodalSolver.column_bytes`). The columns are independent, so a call
solves them in blocks whose working arrays stay within `block_bytes`
(default 1 GiB; `solver.axial_nodal.block_bytes`, None for one block). A
7-group quarter core of 1,696,512 cells (376 × 376 × 12, SP3) ran out of a
16 GB GPU while building the responses; in 15 blocks it peaks at 7.3 GB (RTX
5070 Ti, 181 s), with k equal to 1e-13 and fluxes to 1e-9 against the
unblocked solve, and on the AMD GPU, where the small solves run on the host,
the nodal time fell from 471 to 397 s and the host peak from 8.8 to 6.1 GiB.

### Verification

`tests/verification/test_axial_nodal.py` and the nodal tests of
`test_tri_sn_2d1d.py` (CPU: 51 passed; GH200: 60 passed, job 437363,
including GPU-against-CPU for both discretizations):

| Check | Reference | Result |
|---|---|---|
| Quartic U_1, quadratic U_2 on non-uniform nodes (Sigma0 = 0: exact NEM solutions) | polynomial | currents, averages, U_2 to 1e-11 (diffusion and SP3) |
| Transverse-leakage fit | quadratic, non-uniform nodes | moments to 1e-13 |
| 1-group bare slab, Marshak ends, 40 cm | analytic | 0.017 pcm (10 cm nodes), 3e-4 pcm (5 cm); FD +898 / +227 |
| 2-group Takeda column, reflector/core/rod/core/reflector | FD at 0.1 / 0.05 cm, Richardson | 5 cm: +2.6 (diffusion), +10.2 (SP3); FD +367 / +600; order ≈ 4 |
| Takeda column with fuel at the vacuum end, diffusion / SP3 / SDP1 / SDP2 | GARNET's Cartesian solver of the same closure (coupled Marshak), 0.25 / 0.125 cm, Richardson | 5 cm: +2.4 / +14.6 / +18.2 / +25.1; 1.25 cm: +0.01 / +0.01 / +0.04 / +0.49; Cartesian at 5 cm: +1142 to +1267 |
| 2D/1D small Takeda-data core, 6 / 12 / 24 layers | FD to 384 layers, Richardson | flux shape −12.5 / −3.7 / −1.4e-5 (diffusion), −13.4 / −3.6 / −1.2e-5 (SP3); quadratic +6.7 / −0.7 and +9.6 / −0.2 at 12 / 24; FD at 12 layers −178 / −141e-5 |
| Fixed point | itself | nodal averages = flux (1e-7), drift operator = nodal leakage (1e-6), positivity drift form: same k (1e-9) |
| z-invariant layers, reflective ends | 2D solver | k within 2e-9 |

Negative controls (scratch, recorded in the test docstrings): a dropped term
in the balance row (2e-2 in J); the 2 phi2 term of the SP3 surface rows
(2.3); per-moment Robin ends instead of the coupled Marshak matrix (−133 /
−196 / −147 pcm at 1.25 cm, tolerance 2); the SP_N family's Marshak matrix
with the SDP_N tables (−69 / −6.5); the SP_N tables with the SDP_N matrix
(−150 / −47); the TL fit (0.075); the radial leakage left out of the nodal
source (+261 / +191e-5, averages off the flux by 2.1); zero drift (the FD
answer).

### Takeda model 1 at 5 cm planes

Triangular prisms. GH200, SCB, 4 × 64 directions, Wielandt CMFD (V-cycle
group solves; restart 60 / 400 after the first stall, see [Thick planes:
stalled shifted solves](#thick-planes-stalled-shifted-solves)), quadratic
transverse leakage, `tol_k = 1e-7`, `tol_source = 1e-6`. Δk in pcm against
the benchmark reference.

| case | n | dz | axial | Δk | outers | solve (s) | CMFD (s) | planes (s) | GB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 10 | 5 | diffusion | −1383.6 | 9 | 30.6–33.1 | 18.5–19.1 | 6.3–6.5 | 2.9 |
| 2 | 10 | 5 | SP3 | −880.7 | 9 | 32.7–36.1 | 20.5–22.6 | 6.0–6.2 | 3.2 |
| 2 | 10 | 2.5 | diffusion / SP3 | −1389.2 / −879.4 | 10 | 49 / 60 | 20 | 14 | 5 |
| 2 | 20 | 5 | diffusion | −1287.7 | 10 | 142 (82 with BiCGStab group solves) | 96 | 26 | 11.7 |
| 2 | 20 | 5 | SP3 | −786.3 | 9 | 112–117 | 74 | 22–23 | 12.6 |
| 1 | 10 | 5 | diffusion | −2665.7 | 11 | 47.8 | 31 | 11 | 2.9 |
| 1 | 10 | 5 | SP3 | −1823.3 | 25 (before the automatic drift relaxation) | 125 | 96 | 20 | 3.2 |

(Ranges: repeated runs with the final code.) Region fluxes at
n = 10, dz = 5 (SP3): fuel −0.97 / −0.07 %, reflector +2.05 / −0.66 %,
rod channel +0.09 / +4.11 % (groups 1 / 2), as the thin-layer FD runs.

### GARNET against MPACT on equal terms

Takeda case 2; all with 5 cm planes, isotropic axial leakage, NEM axial
solves and MPACT's 4 × 16-per-octant quadrature. The Cartesian rows use the
[Cartesian planes](#cartesian-planes-cartsn2d1dsolver) (exact geometry), the
triangle rows the blended triangular mesh.

| Code, radial mesh | Δk diffusion / SP3 (pcm) | outers | solve time | hardware | memory |
|---|---|---|---|---|---|
| MPACT (Stimpson et al. 2017), MOC | −1238 / −736 | 17 / 18 | 5.5 / 5.6 s | 500 Titan processes (≈ 46 processor-min) | |
| **GARNET, Cartesian 1.25 cm** | **−1250.6 / −749.5** | 10 | **7.3 / 8.8 s** | 1 GH200 | 0.2 GB |
| GARNET, Cartesian 0.625 cm | −1234.3 / −733.2 | 10 / 9 | 15.8 / 16.9 s | 1 GH200 | 0.6 GB |
| GARNET, Cartesian 0.3125 cm | −1230.2 / −729.1 | 10 / 9 | 43 / 37 s | 1 GH200 | 2.1 GB |
| GARNET, Cartesian limit (order 2.0) | ≈ −1228.8 / ≈ −727.7 | | | | |
| GARNET, triangles n = 10 | −1384 / −881 | 9 | 31 / 33 s | 1 GH200 | 3 GB |
| GARNET, triangles n = 20 | −1288 / −786 | 10 / 9 | 142 / 117 s | 1 GH200 | 12 GB |
| GARNET before the nodal solver, triangles, finest | −1401 / −885 (FD, 1 / 0.25 cm planes) | 6–7 | 224–497 s | 1 GH200 | 48 GB |

Region-averaged flux errors (%, groups 1 / 2), SP3:

| | fuel | reflector | rod channel |
|---|---|---|---|
| MPACT | −0.82 / −0.09 | +1.79 / +2.06 | −0.24 / +0.37 |
| GARNET, Cartesian 0.625 cm | −0.84 / −0.09 | +1.88 / +2.26 | −0.18 / +0.39 |
| GARNET, Cartesian 1.25 cm | −0.85 / −0.09 | +2.04 / +2.39 | +0.03 / +0.65 |
| GARNET, triangles n = 20 | −0.89 / −0.08 | +1.88 / +1.05 | −0.16 / +1.66 |

- **Accuracy**: converged in the mesh, GARNET's Cartesian 2D/1D is 9 pcm
  (diffusion) and 8 pcm (SP3) above MPACT, and its region-flux errors match
  MPACT's to 0.1–0.2 %. The nodal solve is converged at 5 cm planes
  (triangles, n = 10: −1384 against the thin-layer FD limit ≈ −1386;
  Cartesian: *[pending: FD at 5 / 2.5 / 1.25 / 0.625 cm planes, jobs
  439055–8]*).
- **Time**: at 1.25 cm cells -- 13 pcm from the converged answer -- 7–9 s on
  one GH200, against MPACT's 5.5 s on 500 processes; 16–17 s at 0.625 cm.
  Outers: 9–10 against 17–18.
- **The triangular mesh was the bottleneck**: blended cells along the x
  interfaces and zigzag outer faces make its region fluxes converge to first
  order; at n = 20 (12 GB, 117 s) it is still 58 pcm from the Cartesian limit.
  Its Richardson estimate (−1258 / −749 ± 20) was 21–29 pcm low.
- **Void channel** (case 1): MPACT's 2D/1D did not converge; GARNET's
  converges with every closure *[pending: final values, jobs 439047–54,
  439059]* (Cartesian 1.25 cm: diffusion −2625 pcm, 10 outers, 8.9 s).

### Higher axial closures: SDP1, SP5, SDP2

Takeda, n = 10, dz = 5, Δk (pcm):

| case | SP3 | SDP1 | SP5 | SDP2 |
|---|---|---|---|---|
| 2 (rodded) | −880.7 | −862.6 (+18.1) | −875.9 (+4.8) | −879.1 (+1.6) |
| outers / solve (s) | 9 / 33 | 9 / 36 | 10 / 42 | 13 / 58 |
| 1 (void), before the automatic relaxation | −1823.3 (25 outers) | −1753.8 (147 outers, 891 s) | not converged | not converged |
| 1 (void), Cartesian 0.625 cm, automatic relaxation | *[pending: jobs 439051–4]* | | | |

On the rodded core the closure barely matters beyond SP3: the three-moment
closures (SP5, SDP2) are within 2–5 pcm of SP3, SDP1 15 pcm above them; region
fluxes change by ≤ 0.2 %. In 2D/1D only the axial angular closure changes,
the planes being transport radially; on a 1D rodded column with fuel at the
vacuum end the same closures differ by +218 (SDP1) and +265 (SDP2) pcm, and on
the small test core (24 layers) by +15 / +10 / +11e-5. On the void core the
higher closures lost the outer convergence: SDP1 contracted only ~0.97 per
outer; SP5 and SDP2 stalled at a flux change of ~3 % per outer with k
wandering in the fourth digit (and 40–160 pcm off).

**Diagnosis.** The outer k alternates in sign from outer to outer: a period-2
instability of the lagged nodal drift, with an iteration eigenvalue of about
−0.65 for SP3 and below −1 for SP5 (case 1, n = 5 on CPU: SP3's alternation
decays, SP5's grows ×1.4 per outer). Instrumented (case 1, n = 10, SP5, GPU,
job 438292), the mismatch between nodal averages and transport flux sits
only in the 640 void columns, in the thermal group, and grows (10 % → 40 % of
the maximum over 12 outers; < 1e-3 elsewhere); no axial drift exceeds 0.17
D̃ and no off-diagonal turns positive. In a void column the thermal removal is
1.3e-3 /cm: the fixed-source nodal problem is nearly singular, so a small
change of the transport's radial leakage moves the nodal flux a lot and the
lagged drift overshoots. Remedies tried on that case (40 outers): CMFD-nodal
passes (`nodal_updates=2`), the positivity drift form, the flux-shape
leakage, 10 source sweeps -- none converges; drift relaxation 0.5 does (18
outers, k 40 pcm from the unconverged values). Relaxation maps the
eigenvalue λ to 1 − w + wλ; Cartesian 1.25 cm scan (outers):

| case / closure | w = 1 | 0.8 | 0.65 | 0.5 | auto |
|---|---|---|---|---|---|
| 2, SP3 / SP5 | 10 / 10 | 12 / 12 | 14 / 14 | 18 / 18 | 10 / 10 |
| 1, SP3 | 19 | 12 | 14 | 18 | 12 |
| 1, SP5 | no convergence (−1757 at 60, converged −1594) | no conv. | 14 | 18 | 22 |

**Fix**: `axial_drift_relaxation="auto"` (default): unrelaxed until the
outer k change alternates in sign on two consecutive outers without
contracting by 3, then w = 0.65 for the rest of the solve
(`solver.drift_relaxation_switches`). The fixed point is unchanged; the
rodded core keeps its 10 outers. `test_auto_drift_relaxation_converges_the_void_channel`
(unrelaxed: no convergence in 40 outers).

## Cartesian planes (`CartSN2D1DSolver`)

`garnet.cart_2d1d.CartSN2D1DSolver` is the same 2D/1D solver on a Cartesian
`Grid` (nx, ny, nz): it inherits the whole outer iteration (implicit axial
coupling with the 3D-diffusion DSA, FD or nodal axial solvers with every
closure, Wielandt 3D CMFD, drift fits) and replaces only the geometry --
`TriSN2D1DSolver` now has five hooks for it (`_check_grid`, `_layer_height`,
`_plane_layout`, `_make_planar`, `_face_families`). The planes are swept by
`CartesianPlanes`: the diamond-difference wavefront of `garnet.sn`, batched
over all planes (one array update per anti-diagonal over 4 quadrants ×
M/4 directions × planes × diagonal cells, NumPy or CuPy); its currents
enter the CMFD as four face families (±x, ±y), the same `StackedCMFD`.
Implicit coupling.

**Anisotropic scattering** (`scattering_order` L > 0; materials with
`sigma_s_moments` and the true total, as for the triangular solver): the
harmonic basis, the per-cell Legendre tables (mixed cells blended linearly)
and the moment source are the triangular solver's. The vectorized sweep forms
the angular source of each direction from the J moment sources of the cell,
q_m = sum_j (2 l_j + 1) R_j(O_m) S_j, on the anti-diagonal it is sweeping,
and accumulates the flux moments there; nothing of size M × N is stored (in
2D, P1 has J = 2 moments). The within-group Krylov unknown stacks the
scalar flux, the moments and, with both sides of an axis reflective, the
entering flux at the cuts; the DSA uses D = 1/(3 (Σt − Σs1,gg)). The fused
GPU kernels take isotropic sources only, so an anisotropic solve runs the
vectorized sweep, also on the GPU (CuPy).

**Radial sides** (`radial_bc`, default `"vacuum"`): each of the four sides is
`"vacuum"` or `"reflective"`, given as one word or `((x0, x1), (y0, y1))`.
On a reflective side a quadrant enters with the leaving edge flux of its
mirror quadrant, direction by direction, so the quadrants are swept in order
of dependence (`reflection_plan`). With at most one reflective side per axis
(a quarter core, a half assembly) one sweep is exact and the solve is
unchanged. With both sides of an axis reflective (a pin cell, an assembly in
an infinite lattice) the dependence is circular: the entering flux at the
upper side becomes an unknown of the within-group Krylov solve, next to the
scalar flux (`CartesianPlanes.n_boundary` values a group). The CMFD keeps its
J/φ boundary form (the net current of a reflective side is zero), the
diffusion start and the DSA operator have no leakage through such a side.
The fused GPU sweep handles reflective sides with the quadrant kernel only
(`fused_blocks="quadrant"`, the default when any side reflects), launched
once per stage; this path has been run on ROCm, not yet on CUDA. On a 3-D
`Model`, `steady("sn-2d1d")` passes the model's x and y laws. Steady state
only: the 2D/1D transient (`TransientSN2D1DSolver`, `transient("sn-2d1d")`)
sweeps the Cartesian planes itself with vacuum sides, and refuses a
reflective radial side when it is built.

Rectangular cores are represented exactly: on Takeda every region boundary
lies on a cell face (`garnet.benchmarks.takeda.build_takeda1_cartesian`),
where the triangles need area-blended cells and zigzag faces.

Verification (`tests/verification/test_cart_2d1d.py`):

| Check | Reference | Result |
|---|---|---|
| Batched sweep, every plane, random sources, plane-dependent materials | `garnet.sn` single-plane wavefront sweep | flux and the four current families to 1e-13 |
| z-invariant layers, reflective ends, Wielandt and power CMFD, FD and nodal | `garnet.sn.SNTransportSolver` 2D k | 3e-11 |
| Nodal SP3 / diffusion at 2.5 cm layers, leaky small core | FD to 128 layers, Richardson | +9.1 / +7.1 pcm (FD at 2.5 cm −194 / −245) |
| Auto drift relaxation, Takeda void channel, SP5 | fixed relaxation 0.65 | same k; unrelaxed: no convergence |
| GPU against CPU | CPU | (GH200) |
| Reflective sides, one per axis: sweep of the quarter / half | the mirrored whole with vacuum sides | flux 6e-16, zero net current through the reflective sides |
| Both sides of an axis reflective: fixed point of the sweep with its boundary vector | `garnet.sn` sweep with `_reflect`, 400 passes | flux and currents to 1e-10 |
| Eigenvalue of a reflective quarter | the whole with vacuum sides, same solver | 2e-9 in k |
| Homogeneous block, all six sides reflective: diffusion start and transport | analytic k∞ | 1e-7 relative, fine and coarse CMFD |
| Fused quadrant kernel with reflective sides, 16 side combinations (ROCm) | CPU wavefront sweep | 8e-16 |
| P1, two groups with upscatter and group-to-group P1: slab along x or y, both sides of the other axis reflective, vacuum or reflective ends | 1D diamond-difference S_N over the same cosines with the source 3 μ Σs1 J written out | k to 1e-12 (P1 moves k by 5,000 to 13,000 pcm), flux 1e-11 |
| P1, 3D with SP3: reflective quarter; zero P1 moments | the whole with vacuum sides; the isotropic solve | 2e-14 in k; 5e-12 |
| P1 on the GPU (vectorized sweep, nodal SP3) | CPU | 2e-8 in k, flux 1e-6 |

Negative controls: the y streaming term replaced by the x one (sweep test
off by 0.65), the −x current sign flipped (2.7), group transfer dropped
(78,000 pcm), nodal drift zeroed (the FD answer, −194 pcm). Reflective
sides: directions of a quadrant not in mirror order (refused by the
constructor; with the guard off, flux off by up to 0.1 and k by 207 pcm), all
quadrants swept in one stage (flux off by up to 0.6, k by 0.245), the
entering current left out (net current 0.3 on a reflective side, no
convergence), the boundary vector taken from the wrong quadrant (flux off by
up to 0.2), Marshak leakage kept on a reflective side (start k 0.17 for
k∞ = 2.07), vacuum sides in the DSA operator (up to 21 times the removal on
the side cells).
P1 (2026-12-12): the angular source without the (2l+1) factor (slab k off
by 0.035 to 0.095), no angular source (0.05 to 0.13), flux moments not mapped
back from the swept order (0.053; the quarter 0.034), moments with |μ|, |η|
(up to 0.61), the angular source at the wrong cells in three quadrants or the
reflective-cut Krylov solve without the within-group P1 scattering (no
convergence). The DSA with 1/(3 Σt) changes the path, not the answer.

Takeda (above): at 1.25 cm cells the Cartesian solve is within 13 pcm of its
mesh limit in 7–9 s on one GH200 (20 s on 16 CPU threads of the login node),
with 16,000 cells against 173,000 triangular prisms at n = 10.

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

### Thick planes: stalled shifted solves

With the nodal solver on Takeda at 5 cm planes (n = 10) the Wielandt CMFD took
51 of 67 s. With `GARNET_CMFD_DEBUG` the cause showed: from the fifth outer
on, every shift-0.03 eigensolve converged to a wrong pair -- k 7 pcm low
(0.948975 against 0.949042), its own production/loss ratio 1e-5 off -- while
the source change was 7e-8. The shifted FGMRES solves ran into their cap
(~188 of 200 steps): a capped solve leaves the same error at every step, so
the iteration settles on a biased fixed point. The consistency check caught
the k error and the 10 × shift retry recovered, at twice the cost. When the
error stayed within the acceptance band it froze the transport–CMFD residual
instead: 7.9e-6 (SP3, n = 10) and 2e-5 (n = 20), the outer iteration running to
`max_outer` with k converged to 1e-15 -- also the cause of the "residual
floor" seen with FD at n = 20, dz = 5.

Two changes:

- `StackedCMFD.eigensolve` refuses a step whose FGMRES reached its cap and
  raises the shift ×4 (`iterations["stalls"]`).
  `test_wielandt_cmfd_escalates_the_shift_when_shifted_solves_stall` forces
  capped, biased solves (a fixed additive error) and requires the
  power-iteration eigenpair (1.6e-12); without the check no consistent pair
  comes back.
- The 2D/1D solver's default FGMRES restart and cap are 60 / 400 (were 20 /
  200; `cmfd_options` overrides). The 3D solver keeps its own.

n = 10, dz = 5, diffusion (the first rows with the flux-shape leakage, −1335.8
pcm; the others quadratic, −1383.6; identical k within each set):

| CMFD | total (s) | CMFD (s) | FGMRES | note |
|---|---|---|---|---|
| shift 0.03, restart 20 / 200, V-cycle (old) | 67 | 51 | 16107 | 6 inconsistent pairs |
| same, positivity drift form | 67 | 52 | 16107 | identical iterations |
| shift 0.1 / 0.3 | 48 / 45 | 32 / 30 | 9379 / 9340 | |
| stall escalation | 52 | 37 | 11741 | 14 stalls |
| restart 60 / 400 | 38 | 23 | 5582 | |
| restart 60 / 400, BiCGStab group solves | 34 | 19 | 518 | |
| escalation, restart 40 / 300 | 36 | 25 | 7373 | quadratic TL |
| escalation, restart 60 / 400 | 30 | 19 | 4682 | quadratic TL |
| escalation, 20 / 200 → 60 / 400 at the first stall (**default**) | 33 | 19 | 5077 | quadratic TL |
| escalation, restart 60 / 400, BiCGStab | 26 | 15 | 456 | quadratic TL |

BiCGStab group solves gain 3 s here but were slower on HP-MR in the tuning
above, so the default keeps the V-cycle. n = 20 diffusion with restart 60 /
400 and BiCGStab converges in 10 outers (82 s) with the transport–CMFD
residual falling ×3–4 per outer to 3.4e-7.

A fixed restart 60 / 400 does not pay on HP-MR (single runs; identical k):

| HP-MR | 20 / 200: solve / CMFD (s) | fixed 60 / 400 | adaptive (default) | GB 20/200 → 60/400 |
|---|---|---|---|---|
| refine 4, step, nz = 20 | 54.8 / 41.3 | 50.8 / 36.7 | | 2.5 → 4.0 |
| refine 4, SCB, nz = 40 | 101.4 / 36.9 | 96.7 / 32.6 | | 11.3 → 14.3 |
| refine 8, step, nz = 20, drums in | 132.0 / 95.5 | 150.4 / 114.0 | 133.0 / 96.1 | 7.3 → 13.1 |
| refine 8, step, nz = 20, drums out | 133.9 / 97.4 | 137.8 / 98.9 | 129.5 / 93.8 | 7.3 → 13.1 |

So the default keeps 20 / 200 and `StackedCMFD` upgrades to 60 / 400 for the
rest of the run at the first stalled shifted solve
(`iterations["krylov_upgrades"]`): Takeda triangles n = 10 33–36 s, n = 20
SP3 112 s; HP-MR back to its tuned times (one stall at refine 8, so its
memory is that of the larger space). The Cartesian Takeda runs never stall.

### Cells without a usable flux (`negative_flux="exclude"`)

The drift coefficient of a face, (J + β(φ_n − φ_s)) / (φ_s + φ_n), needs a
positive flux sum. Diamond differencing leaves small negative fluxes far from
the sources (a reflector that ends in a vacuum corner), a few coarse cells end
up with a non-positive average, and the default (`negative_flux="reject"`)
gives up the CMFD step: the outer iteration then runs unaccelerated, correct
but slow.

`cmfd_options=dict(negative_flux="exclude")` (coarse-mesh CMFD only,
`cmfd_coarsening > 1`) takes those cells out of the operator instead:

- A (cell, group) pair is excluded when its coarse flux is not positive or
  below `exclude_below` (default 1e-3) of the group's largest. Once excluded
  it stays so for the rest of the solve; a flux hovering at the level
  otherwise enters and leaves from outer to outer and the iteration cycles.
- An excluded row keeps its removal diagonal and gets no source, so its CMFD
  flux is zero, and its fine fluxes are left as the transport sweep gave them
  (prolongation factor 1). So is a cell where the CMFD flux itself comes
  back non-positive.
- A face between a cell that stays and an excluded one carries the transport
  current through the staying cell's own flux, J / φ, as a boundary face
  does, radially and axially. What an excluded group scatters into a group
  that stays in the same cell is carried the same way, as a reduction of the
  receiving row's removal.
- Every row that stays therefore still balances for the transport flux: the
  fixed point of the transport–CMFD iteration is unchanged
  (`test_excluded_cells_leave_the_rows_of_the_other_cells_in_balance`,
  1e-15).
- A step is rejected, as before, when the excluded cells hold more than
  `exclude_limit` (default 0.5 %) of a group's flux.
- The within-group solves are held to `exclude_below` × the outer residual
  instead of 0.05 ×. They stop on a residual relative to the whole group, so
  in a cell at 1e-3 of the peak their relative error is 1000 times larger,
  and the CMFD takes the flux and currents of such cells at face value.
- With the nodal axial solver the axial drift of a face is a nodal current
  over nodal fluxes, so it needs the same care. A cell whose nodal average
  is not positive, or below `exclude_below` of its group's largest, gets no
  drift on its faces (they keep the two-point current) and stays out for the
  rest of the solve. In a column with such cells the coarse mesh restricts
  the transport flux and the currents the planes' axial operator gives it,
  in place of the nodal pair: the two differ there also at the fixed point.
  Without the exclusion only the cells with a non-positive nodal average are
  left out, outer by outer; fitting a drift to them gave coefficients of
  order 1e290 and singular within-group operators
  (`test_nodal_drift_leaves_out_the_cells_without_a_usable_flux`).

Fuel block in the reflective corner of a thick reflector, vacuum beyond (two
groups, 2 × 2 blocks unless noted; `tol_k=1e-9`, `tol_source=1e-7`; the same
k within 4e-9 and the same normalized flux within 1e-7 of its peak in every
row):

| cells × planes, fuel, pitch | outers, reject | of them rejected | outers, exclude | excluded flux |
|---|---|---|---|---|
| 12² × 4, 4², 5 cm | 29 | 29 | 18 | 0.15 % |
| 16² × 4, 4², 5 cm | 29 | 29 | 18 | 0.16 % |
| 16² × 4, 8², 5 cm | 65 | 65 | 22 | 0.06 % |
| 20² × 6, 12², 5 cm | 27 | 1 | 21 | 0.05 % |
| 24² × 4, 12², 4 cm | 81 | 81 | 18 | 0.05 % |
| 24² × 4, 12², 4 cm, 3 × 3 blocks | 84 | 84 | 26 | 0.05 % |
| 32² × 4, 16², 2.5 cm | 40 | 0 | 12 | 0.07 % |

The last row has no non-positive coarse cell, and the CMFD is still better
without its low-flux cells.

The level matters in both directions (7-group quarter core with a thick
reflector, 424,128 cells, 2 × 2 blocks, one GPU, 2026-12-12; unaccelerated:
194 outers):

| `exclude_below` | excluded flux | result |
|---|---|---|
| 0 (non-positive cells only) | 10 cells | every coarse eigensolve stalls, steps rejected |
| 1e-4 | 0.008 % | 6 outers |
| 1e-3 | 0.12 % | 6 outers, residual down by 8 per outer |
| 1e-2 | 1.0 % | settles away from the solution, residual 4e-4, not converged |

Too low, and the cells whose flux is noise against the group's residual make
the coarse operator unsolvable. Too high, and the excluded region carries
real physics (half of the thermal-group cells of that core): the scattering
it feeds into the groups that stay is modelled as proportional to the
receiving flux, which is exact at the fixed point but a poor model away from
it. `exclude_limit` rejects such a step (the 1e-2 row needs a limit above
1 % to run at all). With the former within-group tolerance the 1e-3 row
stopped converging at 1e-5 and then doubled its residual every outer.

Excluded cells are not accelerated: they converge at the rate of the
unaccelerated iteration, driven by the accelerated cells around them (the
quarter core slows from 8 to 1.8 per outer below a residual of 1e-6).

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

Nodal axial solve on thick planes (MPACT's 2D/1D setup), here on Takeda
model 1 with 5 cm layers:

```python
from garnet.benchmarks.takeda import build_takeda1

p = build_takeda1(case=2, n_per_5cm=10, dz=5.0)
solver = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                         axial_bc="vacuum", n_polar=4, n_azi=64, scheme="scb",
                         device="gpu", cmfd_solver="mg", sweep="fused",
                         axial_solver="sp3", axial_discretization="nodal")
result = solver.solve(tol_k=1e-7, tol_source=1e-6)
```

`tools/bench_takeda.py` (`disc=nodal`, `axial=sp3|sdp1|...`) runs the Takeda
cases.

`tools/bench_2d1d_hpmr.py` runs the HP-MR comparison and
`tools/moc_vs_sn_sweep_bench.py` the sweep-cost comparison with MOC
([assessment](sn_2d1d_moc_assessment.md)).

## Limits

- Radial boundary vacuum only (the separator rows rely on it); constant
  active footprint in z; uniform layers.
- The axial closure is diffusion, SP3 (FD or nodal), or SP5, SDP1, SDP2
  (nodal), with an isotropic leakage source. On the void-channel Takeda
  core the three-moment closures do not converge yet, and SDP1 needs ~150
  outers ([Higher axial closures](#higher-axial-closures-sdp1-sp5-sdp2)).
  Axial refinement converges to the 2D/1D solution, not to 3D transport;
  near strong axial absorbers, void channels and in the axial reflectors the
  closure error has to be measured against 3D S_N (HP-MR and Takeda above).
- The FD axial solvers need layers ≲ 1 cm on leaky cores (Takeda: 1 cm is
  still ~80 pcm short); the nodal one (`axial_discretization="nodal"`) is
  converged at 5 cm there. In 2D/1D its order is set by the intra-node
  shape of the radial leakage: ~4 with the quadratic shape on Takeda, ~2 with
  the flux shape.
- The transport–CMFD residual floor seen at n = 20, dz = 5 on Takeda (FD,
  ~4e-6) was the CMFD's shifted solves stalling at their iteration cap
  ([Thick planes](#thick-planes-stalled-shifted-solves)); fixed.
- `negative_flux="exclude"` removes cells from the CMFD, not negative
  fluxes from the solution: the diamond-difference fluxes stay as they are
  ([Cells without a usable flux](#cells-without-a-usable-flux-negative_fluxexclude)).
- Steady state only, forward only. The transient (`t_*`) and adjoint paths of
  the planar solver are not wired through.
- With anisotropic scattering the within-group Krylov vector holds all flux
  moments of all layers: `(1 + J) N` per group, `J = 5` for P2 in 2D.
