# Dall'Osso 2014 two-group slab

Dall'Osso, [Spatial rehomogenization of cross sections and discontinuity
factors for nodal calculations](https://www.researchgate.net/publication/264475099_Spatial_rehomogenization_of_cross_sections_and_discontinuity_factors_for_nodal_calculations),
PHYSOR 2014, section 4.1, describes a two-group, one-dimensional
heterogeneous diffusion problem. The user supplied the full paper when this
example was first written (October 2026). Its Table 1 gives the materials,
its Fig. 2 gives the geometry, and its Table 2 reports the heterogeneous
fine-difference reference: k = **1.04125** and the normalized powers of the
five 10.5 cm fuel nodes, 1.333, 1.232, 0.979, 0.905, 0.551. The paper is not
committed (copyright); a local copy was re-read on 2026-12-07
(`dev-refs/DallOsso_2014_Rehom_XS_DF_PHYSOR2014_rev_2.pdf`, untracked).

## Geometry and inputs

The [example](../examples/dallosso_1d_reference.py) uses this layout. The
material names and cross sections are the paper's, and lengths are in cm.

| Region left to right | Length | Material |
|---|---:|---|
| UO₂, including the 10.5 cm half assembly | 31.5 | U |
| MOX periphery | 3.15 | M2 (low Pu, νΣf₂ = 0.266) |
| MOX interior | 14.7 | M1 (high Pu, νΣf₂ = 0.420) |
| MOX periphery | 3.15 | M2 |
| gap | 0.525 | W |
| baffle | 3.15 | B |
| reflector | 17.325 | W |

The left boundary is reflective and the right boundary is zero-flux. All
fission neutrons go to group 1 (χ = (1, 0)). The table's scattering value is
1→2 downscatter only, and D and νΣf are used as tabulated. There is no
transverse leakage. The paper defines pcm as `1e5*(k-k_ref)`, without
dividing by k.

**Zoning fix (2026-12-04).** Until 2026-12-04 the example put M1 at the MOX
periphery and M2 inside. That gave k = 1.03263376, −861.6 pcm from the paper
at every mesh, with node powers off by up to 0.18. The two MOX compositions
are now swapped: the lower-Pu row (M2) is at the periphery, as in graded MOX
assemblies. With this zoning the converged k is +6.9 pcm from the paper, and
the five node productions match Table 2 to 0.0006.

**The paper is internally inconsistent (re-read 2026-12-07).** Fig. 2 labels
the two 3.15 cm peripheral strips **M1** (arrows to both) and the 14.7 cm
interior **M2**, i.e. the old zoning, while Table 1's M1 row is the high-Pu
composition (νΣf₂ = 0.420). Taken literally, figure plus table give
k = 1.03263, −862 pcm from the paper's own Table 2, with node powers off by
0.18, and none of the boundary, gap, reflector or χ variants below closes
that. The published Table 2 results are reproduced (+6.9 pcm, 0.0006) only
with Table 1's M1 composition in the interior. So either the Fig. 2 labels or
the Table 1 row labels are swapped in the paper; the example follows the
published results, which is also the usual grading (lower Pu at the
periphery). Everything else agrees with the paper: the lengths of Fig. 2
(10.5 + 21 cm UO₂, 21 cm MOX = 3.15 + 14.7 + 3.15, 21 cm reflector =
0.525 gap + 3.15 baffle + 17.325), Table 1, and the boundary conditions
stated in section 4.1 (zero current left, zero flux right).

### Variant study (independent shooting solve)

| Variant | k | k − 1.04125 (pcm) | max node-power diff |
|---|---:|---:|---:|
| old zoning (M1 periphery), zero-flux right | 1.032634 | −861.6 | 0.18 |
| old zoning, Marshak vacuum right | 1.032660 | −859.0 | 0.18 |
| old zoning, reflective right | 1.032717 | −853.3 | 0.18 |
| old zoning, gap as baffle / no gap / 2.1 cm baffle | 1.0322–1.0326 | −864 to −903 | 0.18–0.20 |
| old zoning, reflector 21 or 34.65 cm | 1.03266–1.03268 | −859 to −858 | 0.18 |
| old zoning, χ = (0.98, 0.02) | 1.038311 | −293.9 | 0.18 |
| old zoning, D column read as Σtr | 1.061877 | +2062.7 | 0.32 |
| old zoning, M1 periphery 6.3 cm | 1.042407 | +115.7 | 0.08 |
| old zoning, UO₂ 42 cm | 1.046581 | +533.1 | 0.13 |
| all MOX = M1 / all MOX = M2 | 1.0588 / 1.0209 | +1754 / −2036 | 0.18 / 0.29 |
| **M2 periphery, M1 interior (adopted)** | **1.041319** | **+6.9** | **0.004** |
| adopted, Marshak vacuum right | 1.041365 | +11.5 | 0.004 |
| adopted, reflective right | 1.041465 | +21.5 | 0.005 |
| adopted, gap as baffle | 1.041517 | +26.7 | 0.012 |
| adopted, no gap | 1.041071 | −17.9 | 0.017 |
| adopted, χ = (0.98, 0.02) | 1.047308 | +605.8 | 0.016 |

The shooting script's node powers use a coarse quadrature, so they are
accurate to about 0.003. The FV values below are exact for the mesh. Only the
adopted zoning reproduces both k and the node powers. Boundary and gap
variants of it move k by 5–20 pcm.

### Mesh convergence (adopted zoning, FV)

| dx (cm) | GARNET heterogeneous k | Difference from reported k (pcm) |
|---:|---:|---:|
| 1.05 (70 cells, gap smeared) | 1.04112730 | −12.3 |
| 0.525 | 1.04132729 | +7.7 |
| 0.2625 | 1.04132111 | +7.1 |
| 0.13125 | 1.04131957 | +7.0 |
| 0.065625 | 1.04131918 | +6.9 |
| shooting (exact) | 1.04131905 | +6.9 |

The paper uses 20 mesh points per assembly (about 1.05 cm), which cannot
resolve the 0.525 cm gap exactly. Our FV k on such meshes lies between −19.2
and +0.8 pcm of the converged value, so the +6.9 pcm residual is consistent
with the paper's discretisation. The test pins the paper's k to 10 pcm and
the node powers to 0.002. The paper's power uses Σf, but only νΣf is
tabulated. The example reports νΣf production, and the two agree with the
paper to 0.0006.

The test fails, as it should, on these broken inputs (FV, dx = 0.13125 cm):

| Broken input | k − paper | max power diff |
|---|---:|---:|
| old zoning | −861.9 pcm | 0.18 |
| one periphery swapped | +256 pcm | 0.076 |
| gap as baffle | +26.8 pcm | 0.012 |
| reflective right edge | +21.6 pcm | 0.0021 |

## Reference-factor exercise

The example can use its own *same-grid heterogeneous solution* as a reference.
It flux-weights the reaction constants in each of the five 10.5 cm fuel nodes,
uses flux-weighted D, and imposes the reference net currents in independent
local two-group homogeneous FV solves. Their reconstructed traces give
mesh-specific reference factors. The reflector stays heterogeneous on the
same grid, so its physical boundary treatment is unchanged. This setup does
not reduce the number of mesh unknowns. It tests spatial homogenization and
the ADF interface formulation. Both the factors and the cross sections use
the reference answer, so this is an equivalence test, not evidence that
assembly-library ADFs transfer.

| dx (cm) | heterogeneous k | homogenized k, no factors | homogenized k, reference factors | max group/node flux error, no factors | max group/node flux error, reference factors |
|---:|---:|---:|---:|---:|---:|
| 0.525 | 1.04132729 | 1.04215626 | 1.04132729 | 3.32% | <1e-8 |
| 0.2625 | 1.04132111 | 1.04215741 | 1.04132111 | 3.32% | <1e-8 |

The corrected interface currents agree within 2e-9 in the solver's chosen
flux normalization. To reproduce the tables:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 examples/dallosso_1d_reference.py \
  --refinements 1 2 --reference-factors
```

The automatic checks are in
[test_dallosso_adf_reference.py](../tests/verification/test_dallosso_adf_reference.py).
