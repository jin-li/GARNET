# Cartesian ADF development and the Bernal benchmark

This is the first implementation of Cartesian, steady-state diffusion with
assembly discontinuity factors (ADFs). It uses a two-point face-current
approximation, not Bernal et al.'s polynomial FVM. The model below uses their
Table 1 group constants and their reactor as read from the paper's figures
(checked 2026-12-07). The published comparisons are nodal diffusion
calculations, not heterogeneous transport truth.

## Using ADFs

`DiffusionEigenSolver(..., adf=faces, linear_solver="gmres")` accepts three
pairs of arrays `(low_side, high_side)`, in x, y, z order. Each array has a
leading energy-group dimension followed by the grid shape with one fewer cell
along the face axis. For example, x faces have shape `(G, nx-1, ny, nz)`.
Low/high refers to the coordinate of the cell, not the cell's face normal.
The factors are heterogeneous divided by homogeneous surface flux. They must be
real, finite and strictly positive; complex input arrays are rejected before
conversion. Arrays on axes of length one are empty. All
interior faces must be specified, including unity on faces where no ADF is
applied. Factors are ignored at exterior and active/inactive mask faces, where
the existing boundary laws apply to homogeneous flux.

`garnet.assembly_face_factors(regions, side_factors)` helps construct these
arrays. `regions` is a 3-D integer array identifying homogenized regions, not
materials. `side_factors` has shape `(G, 6, nx, ny, nz)`, with sides ordered
x-, x+, y-, y+, z-, z+. The helper uses the adjacent cells' factors on a region
boundary and unity within a region. Thus two assemblies can have the same
material but still have distinct regions and oriented factors; artificial
refinement faces never receive an ADF. The helper runs on the CPU and the
solver transfers the arrays to its backend.

For a face normal from L to R, the current is
`J = (f_L phi_L - f_R phi_R) / (f_L d_L / D_L + f_R d_R / D_R)`.
The same current enters the two cell balances with opposite signs. The
resulting matrix is generally nonsymmetric; the solver rejects CG whenever
`adf` is supplied, including equal-factor cases, and transposes the nonsymmetric stencil for adjoint solves.
The projected adjoint-residual diagnostic uses the same operator selection.
Each face-factor pair is normalized before resistance evaluation, preserving
the current under common scaling and avoiding factor-scale overflow. Factor
ratios and face coefficients that cannot be represented as finite positive
values in the operator dtype raise an error.
GMRES and BiCGStab are available. Cartesian ADFs are not wired into the model
API, transient, SPN, triangular/hexagonal, unstructured, or cylindrical solvers. The existing no-ADF stencil and fused kernel remain in use
when `adf` is omitted. A separate fused GPU kernel is provided for directed
face weights. It has not yet run on a GPU; the GH200 verification and
benchmark jobs are prepared in
[vv/studies/adf-gh200](https://github.com/jin-li/GARNET/blob/main/vv/studies/adf-gh200/README.md).

## Reconstructing the example

[Paper](https://doi.org/10.1016/j.anucene.2016.06.023), [open author manuscript](https://riunet.upv.es/bitstreams/2b913a56-bea8-4c47-8d0d-4bd409d79458/download)
(A. Bernal-García, J.E. Román, R. Miró, G. Verdú, "Assembly discontinuity
factors for the neutron diffusion equation discretized with the finite volume
method. Application to BWR", Ann. Nucl. Energy 97 (2016) 76–85; record
riunet.upv.es/handle/10251/81249; local copy, not committed:
`dev-refs/Bernal-Garcia_2016_ANE97_ADF.pdf`).
The example uses the six materials in Table 1, 20 cm base cells, 10 axial
levels, 1,170 active nodes, zero-flux exterior faces, and the two-group
production/scattering equations of Eq. 3. The default lateral ADFs are the
Table 1 values and axial ADFs are unity. Each original node is a region, so
subdivisions do not introduce spurious factors.

**Material map (`paper_map()`, checked against the paper 2026-12-07).** An
11-by-11 radial footprint without its four outer corners (117 nodes per level,
1170 in all, as section 3.1 states). With `a=|x-5|`, `b=|y-5|` (0-based), the
interior eight levels hold material 6 where `max(a,b)=5` **and at the four
inner corners `(a,b)=(4,4)`**, material 2 on the rest of `max(a,b)=4`, and
material 3 elsewhere, except material 1 at the centre on axial levels 4–9, at
`(a,b)=(2,2)` on levels 4–9 and at `(a,b)=(3,0),(0,3)` on levels 6–9. The
bottom and top levels are materials 4 and 5. Sources: Fig. 8 (assembly power
errors) shows the fuel region as 9 x 9 nodes without its corners; the top face
of Fig. 5 shows the inner corners as material 6; the front corner of Fig. 5
shows the centre column with two material-3 nodes under it (levels 2–3), so 6
levels; the axis columns are 4 levels in Figs. 5 and 6; (2,2) is hidden in
Fig. 5 and read from the perspective of Fig. 6 only (5.8 to 6.5 levels by
pixel height, taken as 6). Until 2026-12-07 the example used a figure
interpretation made without the paper (`provisional_map()`, kept for the
record), which had fuel material 2 at the inner corners (32 nodes) and a
7-level centre column;
`tests/verification/test_cartesian_adf.py::test_bernal_map_matches_the_paper`
now fails on that map and on wrong column heights. Still assumed: zero flux on
the stepped mask faces (the paper states zero-flux boundaries), and unity
axial factors (the paper uses Table 1's ADF on the north, east, south and west
faces and does not state the axial convention).

Run, for example:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 examples/bernal_adf_benchmark.py \
  --refinements 1 2 3 4 --output bernal-results.json
```

`--axial-factors` repeats the tabulated factors on axial faces as a sensitivity
study. `--device gpu` requests CuPy. `--map path.npy` supplies a corrected
integer map of shape `(11,11,10)` using 0 for inactive and 1–6 for materials.
The result includes eigenvalues, physical algebraic residuals, iterations,
timings, and normalized assembly **fission neutron production**. The paper's
power definition uses Σ_f, whereas its table provides νΣ_f, so this production
is not a substitute for physical assembly power or the paper's power errors.

## Results on the paper map (2026-12-07, CPU, refine 1-6)

pcm = 1e5 (k − k_ref), absolute.

| subdivisions per axis | k, ADF off | k, ADF on | ADF on vs VALKIN | vs PARCS |
|---:|---:|---:|---:|---:|
| 1 | 1.04684027 | 1.04667801 | +630.4 | +549.2 |
| 2 | 1.03986666 | 1.03882503 | −154.9 | −236.1 |
| 3 | 1.03917846 | 1.03774167 | −263.2 | −344.4 |
| 4 | 1.03930535 | 1.03764271 | −273.1 | −354.3 |
| 5 | 1.03952806 | 1.03772702 | −264.7 | −345.9 |
| 6 | 1.03972213 | 1.03783198 | −254.2 | −335.4 |

The trend past r = 4 still moves 10–20 pcm per step; the ladder to r = 16
runs on merlin7 (`slurm/stage_and_submit_bernal_ladder.sh`).

## Consistency with the published eigenvalues (open)

Every k the paper reports for this reactor (section 3.1 and Table 2; its EE is
relative, Eq. 35, and the VALKIN- and PARCS-based values agree to 0.02 pcm):

| source | k |
|---|---:|
| VALKIN (modal FEM, Mesh 1 = 20 cm nodes) | 1.040374 |
| PARCS (nodal, Mesh 1) | 1.041186 (+81.2 pcm) |
| paper's FVM with ADFs, Mesh 1 / 2 / 3 / 4 (r = 1–4) | 1.0411881 / 1.0398449 / 1.0402224 / 1.0404903 |
| paper's FVM, Mesh 5 (tetrahedra), Sets 1–4 | 1.0409102 / 1.0409108 / 1.0406152 / 1.0408854 |
| VALKIN modes 2–5 | 1.010489, 1.010489, 0.990549, 0.979611 |

The paper's FVM is a polynomial (higher-order) scheme, so its k at a given
mesh is not comparable with GARNET's two-point scheme at the same mesh; the
converged limits are. The published values put the converged k of the
paper's problem at about 1.0404–1.0412 (VALKIN to PARCS; the paper's own FVM
rising to 1.0405–1.0409). GARNET's converged k is estimated here as k(r = 6)
plus the r = 6 → ∞ shift measured on the old-map ladder (+49 pcm with ADFs,
+76 without), until the corrected ladder runs:

| reading (ADF on unless stated) | estimated k∞ | vs VALKIN | vs PARCS |
|---|---:|---:|---:|
| **paper map** (centre 6, (2,2) 6, axis 4) | 1.038322 | −205 | −286 |
| same, ADF off | 1.040482 | **+11** | **−70** |
| same, ADFs on fuel–fuel faces only | 1.039122 | −125 | −206 |
| same, ADFs on fuel–reflector faces only | 1.039429 | −95 | −176 |
| same, axial ADFs too (centre 7 map) | 1.037556 | −282 | −363 |
| same, inverted ADFs (1/ADF) | 1.041899 | +153 | — |
| centre 7 (reading before 2026-12-07) | 1.037713 | −266 | −347 |
| centre 8 | 1.037538 | −284 | −365 |
| (2,2) 5 levels | 1.040611 | **+24** | **−58** |
| (2,2) 7 levels (centre 7) | 1.036396 | −398 | −479 |
| axis 3 levels (centre 7) | 1.039746 | −63 | −144 |
| axis 3 levels (centre 6) | 1.040310 | **−6** | **−88** |
| axis 5 levels (centre 7) | 1.035409 | −497 | −578 |
| old map (fuel at the inner corners, centre 7) | 1.039472 | −90 | −171 |

Only three readings land in the published range: (a) the paper map with ADFs
switched off (or with a much smaller ADF effect than Table 1 gives in this
interface model); (b) the paper map with the (2,2) column one level shorter (5
levels); (c) axis columns of 3 levels — ruled out, both figures show 4. (a)
and (b) both fit every published k; the figures favour (2,2) = 6, so (b)
would mean the figure and the computed case differ by one node, and (a) would
mean the codes' ADF treatment differs from Eqs. 9–10 as GARNET implements
them (same definition, ADF = φ_het/φ_hom, continuity of ADF·φ). The interface
current (two-point, `J = (f_L φ_L − f_R φ_R)/(f_L d_L/D_L + f_R d_R/D_R)`) is
the standard discretization of Eq. 9 and is verified against reference factors
in `docs/adf_slab_reference.md`. A discriminating check not yet made: the
spacing of the higher modes (VALKIN 1.010489 / 0.990549 / 0.979611; the
paper's FVM errors for them in Table 3) under readings (a) and (b), which
needs a multi-eigenvalue solve GARNET does not provide.

Sensitivities to keep in mind: one level of a material-1 column moves k by
about 60 pcm (centre) and 200–230 pcm ((2,2), or the two axis columns
together); ADFs on versus off by about 215 pcm; axial ADFs by −16 pcm (r = 6). PARCS and VALKIN themselves
differ by 81 pcm on one 20 cm node per assembly, and the paper's FVM moves by
134 pcm between Meshes 1 and 2, so the published values carry tens of pcm of
discretization error of their own.

## Initial CPU results (OLD map, superseded)

On the old provisional map (fuel at the inner corners), with lateral ADFs and unit axial factors, relative pcm
is `1e5 * (k - 1.040374) / 1.040374`, using the paper's VALKIN eigenvalue:

| subdivisions per axis | k, ADF off | k, ADF on | ADF-on pcm vs VALKIN |
|---:|---:|---:|---:|
| 1 | 1.04893699 | 1.04889264 | +818.8 |
| 2 | 1.04117984 | 1.04015728 | −20.8 |
| 3 | 1.04038881 | 1.03894315 | −137.5 |
| 4 | 1.04049314 | 1.03881018 | −150.3 |

Mesh ladder to r = 16 (2026-12-05, on the OLD map, superseded): k is monotone past r = 4 and converges at an observed order
rising towards 2; Richardson limits ADF off +128 to +130 pcm, ADF on −90 to
−88 pcm, ADF worth about −218 pcm, with Δ = 1e5 (k − 1.040374) absolute.
Details: `vv/verification/code-to-code/adf-equivalence` (README, PDF, `run_bernal_ladder.py`).

All eight relative algebraic residuals were below 8e-9. With the alternative
axial-factor assumption, ADF-on k was 1.04902609, 1.04016349, 1.03887937,
and 1.03870288 respectively. The prior four-level interpretation of the
interior column gave k = 1.04361364 for the refined ADF-on case. This
sensitivity rules out using agreement with the published k to confirm a map. These are useful sensitivity and code-exercise
results only: the material layout and boundary conventions are unverified and
the paper's polynomial method has a different discretization error. Their
change with mesh size does not establish a benefit against the actual reactor.

Next steps: rerun the ladder on the corrected map; compare normalized assembly powers using compatible Σ_f; run GPU
fused/unfused equivalence and end-to-end timing, including host transfers; and
validate against a heterogeneous transport reference. A separate, fully
specified [heterogeneous slab verification](adf_slab_reference.md) exercises
reference factors and interface currents. Supported model APIs remain future
work.

`GroupOperator.face_currents(phi)` returns oriented interior current densities
for Cartesian grids, with zero on masked faces. Multiply by face area for
integrated current. Physical and mask-boundary currents are not included.

`GroupOperator.face_traces(phi)` returns, for each interior face, the two
homogeneous surface-flux reconstructions `phi_L - J h/(2 D_L)` and
`phi_R + J h/(2 D_R)`; with factors, `f_L * low == f_R * high`.
`garnet.region_side_traces(ops, flux, regions)` averages traces and integrates
net currents per region side. `garnet.expand_region_side_factors(regions,
factors)` turns a (G, R, 6) per-region library into the cell array taken by
`assembly_face_factors`.

`make_problem` and `run` in the example accept `linear_solver`,
`precond_degree`, `factor_exponent` (0 gives explicit unity factors) and
`node_factors`. `tools/assess_adf_gpu.py` uses these for its solver-separated
and factor-contrast GPU studies.
