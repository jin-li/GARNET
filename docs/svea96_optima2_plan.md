PARKED (user, 2026-12-04): strongly deprioritised; no SVEA cross-section data exist and building a Monte Carlo model to generate them is not worth the time. Kept for reference only.

DRAFT, staged on main because the 2D-1D-transport-v2 worktree is not mounted locally; to be moved to docs/svea96_optima2_plan.md on 2D-1D-transport-v2 (cluster request after 2026-12-07).

# SVEA-96 Optima2 BWR assembly in GARNET: plan

Date: 4 December 2026. Branch: `2D-1D-transport-v2` (tip `abf10d0`, 2 December 2026).
Status: **plan only.** No geometry, input, code or run exists yet. This plan follows the
literature search of 2 December 2026; its status and source list are in
`vv/common/SVEA_OPTIMA2_STATUS.md` on `main`.

## 0. Source key

Each number below cites one of these keys. Files are in `dev-refs/svea/` (untracked).
Three paths were confirmed by request 0042; the others should be checked against
`dev-refs/svea/README` (marked "path ?"). The values were checked on 4 December against
the text copies made on 2 December.

| Key | Document | `dev-refs/svea/` path |
|---|---|---|
| SSM | SKB doc 1193244 v4.0 (Agrenius 2010), *Criticality safety calculations of disposal canisters*, App. 2 p. 63. Tabulated from Westinghouse data sheet BTK 00-144. | path ? (text copy only; the PDF is not in `dev-refs` yet) |
| WCAP-O2 | WCAP-15942-NP-A Supp. 1 Rev. 1 (2012), SVEA-96 Optima2 | `wcap/WCAP-15942-NP-A_Supp1_Rev1_SVEA-96_Optima2_materials.pdf` |
| WCAP-O3 | WCAP-17769-NP Rev. 0 (2013), SVEA-96 Optima3; Fig. 7-1 (p. 7-10) is unredacted | `wcap/WCAP-17769-NP_Rev0_SVEA-96_Optima3.pdf` |
| F3F6 | Zwicky 2008, ZC-08/001, Forsmark-3 rod 14595/F6 isotopics (SVEA-100) | `forsmark3/F3F6_Forsmark3_isotopics_Zwicky2008.pdf` |
| SKI | SKI Report 2007:05 (MELCOR model of Forsmark-3 with an Optima2 core), §5.2.2 | path ? |
| GRS | GRS-814 (2025), TORT-TD/CTF SVEA-96 Optima2 project report, Ch. 7 | path ? |
| N7284 | NUREG/CR-7284 (SCALE 6.3 Polaris validation), App. B | path ? |
| MDPI | J. Nucl. Eng. 7(2) 29, Table 1 (one Optima2 design instance) | path ? (cited in STATUS; not re-checked) |

Not relevant: arXiv 1507.05474 (safeguards gamma counting, not SVEA geometry).

## 1. Goal and scope

**Goal.** Model a SVEA-96 Optima2 assembly with GARNET's Cartesian 2D/1D transport, from a pin
cell up to a small core. Each step is verified against Monte Carlo on the same geometry and the
same data. This is the first BWR test in GARNET with a water cross, part-length rods and axial
void.

| Level | Content | Out of scope for now |
|---|---|---|
| L0 pin cell | one Optima2 rod, 0/40/70/90% void | depletion |
| L1 2D lattice | full 96-rod cross section with channel, wings, diamond and water gap; three radial lattices (96/92/84 rods) | spacer grids (smeared or omitted) |
| L2 3D assembly | 2D/1D with part-length rods and a prescribed axial void profile | thermal-hydraulic feedback |
| L3 colorset / mini-core | 2×2 colorset, then 4×4 like GRS, homogenized with SPH/ADF and pin-power reconstruction | control blades, unless their geometry is supplied |

**"Optima2-like".** The exact water-cross and part-length dimensions are proprietary (WCAP-O2
and WCAP-O3 redact them). Until a source gives them, the reference geometry is a **documented,
self-consistent stand-in**:

- open values from SSM wherever they exist;
- SVEA-100 values from F3F6 for the wing structure;
- derived or assumed values elsewhere, each flagged in §2.

The verification (GARNET vs Monte Carlo on the *same* stand-in) is unaffected by this choice.
Only comparisons with plant or PROTEUS data need the true geometry.

## 2. Geometry specification

Confidence levels:

- **H**: stated in a source for Optima2.
- **M**: stated for Optima2, but the table's column mapping is not fully verified, or two sources disagree.
- **L**: taken from another SVEA variant, or derived.
- **A**: assumption.

### 2.1 Rods and lattice

| Quantity | Value | Source | Conf. | Note |
|---|---|---|---|---|
| Layout | 4 sub-bundles of 5×5−1 rods = 96 rods; the missing rod in each sub-bundle is the corner next to the assembly centre | WCAP-O3 Fig. 7-1; WCAP-O2 | H | |
| Rod pitch | 12.78 mm | SSM | M | Optima3 12.77; SVEA-96 12.7 |
| Clad OD / ID | 9.84 / 8.63 mm | SSM | M | |
| Clad thickness / material | 0.605 mm, Zr-2 | SSM | M | |
| Pellet diameter | 8.48 mm | SSM | M | The gap is filled with He *(A)* |
| UO2 density | 10.6 g/cm³ | SSM | M | |
| 2/3-length rods | 8: in each sub-bundle, the two neighbours of the missing corner rod (local (0,1) and (1,0), counted from the assembly centre) | WCAP-O3 Fig. 7-1; SKI §5.2.2 ("8 of 2/3") | H | |
| 1/3-length rods | 4: the outermost corner of each sub-bundle (local (4,4)) | WCAP-O3 Fig. 7-1; SKI | H | |
| Rod count by axial zone | 96 / 92 / 84 | SKI §5.2.2 | H | |
| Gd and enrichment map | not public | (MDPI: one design, 3.87% average, 14 Gd rods, 5 zones) | — | Placeholder: a synthetic map (§3) *(A)* |

### 2.2 Channel, water cross and gap

| Quantity | Value | Source | Conf. | Note |
|---|---|---|---|---|
| Channel outer / inner / wall | 140.2 / 137.4 / 1.4 mm | SSM | H | SVEA-96/100/Optima: 139.6 / 137.4 / 1.1 |
| Channel corner radii | R9 inner, R10.1 outer | F3F6 Fig. 3 (SVEA-100) | L | |
| Water wings | double-walled, total 4.0 mm, walls 0.8 mm (2.4 mm water) | F3F6 Fig. 3 (SVEA-100); SSM "central cross wall 0.8 mm" for Optima2 | L | |
| Sub-channel width | 66.7 mm = (137.4 − 4.0)/2 | derived | L | SVEA-100 drawing: □65.9. That drawing does not close (2·65.9 + 4 = 135.8 vs 137.4), so it is not used here. |
| Rod centre to channel or wing wall | 7.79 mm = (66.7 − 4·12.78)/2, leaving 2.87 mm of water at the rod surface | derived | L | SVEA-100 equivalent: 3.34 mm |
| Central water channel | square turned 45° (the "diamond"), double-walled | WCAP-O2 §2 text; WCAP-O3 Fig. 7-1 | H (shape) | |
| Diamond outer side / wall | **35 × 35 mm / 0.725 mm (or 0.8)** | SSM "central channel outer measures" row: 37.05×37.05, 35×35, 35×35 and walls 0.725, 0.725, 0.8, assigned to the last three columns (Optima, Optima2, Optima3) | M | The assignment is inferred. Fit check: 35 mm leaves 0.46 mm between the diamond and the nearest 2/3-length rods; 37.05 mm would overlap them. That supports 35 mm for Optima2. |
| "Central cross inner width" | 29.6 mm | SSM | M | Meaning unclear; SVEA-100, which has no diamond, also lists 29.7. Not used. |
| Corner radius where the wings meet | R8 | F3F6 Fig. 3 (SVEA-100) | L | |
| Assembly pitch | **152.4 mm** | NUREG/CR-7251 Table 16 (Leibstadt SVEA-96; search snippet only) and LWR-PROTEUS nominal 152.4 mm (snippet) | L | This is the GE 6-inch lattice, consistent with Leibstadt being a GE BWR/6 *(general knowledge, not from dev-refs)*. Forsmark-3 is smaller: channel + (wide + narrow)/2 ≈ 147.2–147.5 mm from F3F6 Table 2, depending on the column mapping *(derived)*. STATUS's ≈154.75 mm could not be reproduced. |
| Water gap | symmetric, 6.1 mm per side = (152.4 − 140.2)/2 | derived | A | Real BWR lattices have wide and narrow gaps (F3F6 Table 2; N7284 App. B models them). |
| Material in the cross and gaps | non-boiling bypass water | WCAP-O2 §2 ("channels for non-boiling water"); SKI §5.2.2 | H | SKI: 12% of the flow is bypass, including the water crosses (MELCOR table) |

### 2.3 Axial

| Quantity | Value | Source | Conf. | Note |
|---|---|---|---|---|
| Active length | **3680 mm** (SKI "full heated length 3.68 m") vs **3710 mm** (SSM) | SKI §5.2.2; SSM | M | Disagreement. Proposed: 3680 mm *(A)*, because SKI describes the operating Optima2 core and SSM is a canister data set. |
| Part-length rod ends | 1/3 and 2/3 of the full length | SKI; WCAP-O3 §2 ("about 1/3rd"; ends "above the 7th / 4th spacer", elevations redacted) | M | Placeholder: 1227 and 2453 mm, exact thirds of 3680 *(A)* |
| Natural-U blankets | 150 mm top and bottom (SVEA-100) | F3F6 §3.1 | L | Placeholder for Optima2 *(A)* |
| Spacers | Optima2: at least 7 (WCAP-O3 text). SVEA-100: 6 Inconel X-750 per sub-bundle, 568 mm pitch, 65.1 × 65.1 × 26 mm, 24 g | WCAP-O3; F3F6 §3.1 | L | Omitted in L1–L2; smeared later *(A)* |

**Geometry risk.** The diamond is only 0.46 mm from the nearest rods and its walls are 0.7–0.8 mm
thick. Those 45° walls are the hard part of the mesh. In 2D/1D the 3D meshing problem the user
mentioned becomes three 2D rasters (96/92/84 rods) stacked in layers. Part-length rod ends must
fall on layer boundaries, because `Grid` has uniform dz.

### Decision D1 (user)

- **(a)** Freeze the Optima2-like geometry of §2 now (bold values) and start L0–L1.
- **(b)** Wait for the manual downloads (§6) before writing any geometry.

**Recommendation: (a).** Make every dimension a named constant in the geometry builder, with its
source key, so that correcting it later is a one-line change plus a rerun. Neither the verification
nor the code changes depend on the outcome.

## 3. Materials and cross sections

GARNET has no lattice physics: no resonance self-shielding and no depletion. Its `Material`
(`garnet/materials.py`) holds macroscopic multigroup data, optionally with P_L moments. Readers
exist for Griffin ISOXML (`griffin_xs.py`), GeN-Foam (`genfoam.py`) and FEMFFUSION
(`femffusion.py`). None exists for OpenMC or Serpent.

| Item | Available | Must be produced | How |
|---|---|---|---|
| Fuel and clad geometry and density | §2.1 (SSM) | — | |
| Enrichment / Gd map | MDPI: one instance (3.87% average, 14 Gd rods, 5 zones). F3F6 Fig. 4: SVEA-100 rod-type map, Table 2 enrichments ≈3.0–3.1% | synthetic Optima2-like map (zones + Gd), symmetric to start with | *(A)*; documented in the builder |
| Isotopics after irradiation | F3F6: rod 14595/F6, about 58 MWd/kgU, SVEA-100 | — | Depletion validation only; GARNET has no depletion (out of scope) |
| Multigroup XS (per material, per state) | none | fuel by zone, clad, Zr channel and cross, coolant by density, bypass water | **OpenMC** (open, CE Monte Carlo, `openmc.mgxs`) on the exact CSG geometry. Serpent 2 if a licence is available (the HP-MR data path already used Serpent). SCALE Polaris has `cross`/`box` cards for SVEA (N7284 §2) but needs RSICC. |
| Group structure | — | 7–11 groups; transport-corrected for the isotropic Cartesian 2D/1D solver (`materials.transport_corrected`) | Same structure for all rungs |
| State branches | GRS used 13 moderator-density nodes (7 in production) and 156 branch points per library (GRS Ch. 7.2) | coolant void 0/40/70/90%, fuel 500/950/1500 K, coolant 560 K (the N7284 Table B-2 case matrix) | Water densities from IAPWS-IF97 at 7.0 MPa *(to compute; not taken from a source)* |
| Operating conditions (Forsmark-3) | 70.0 bar, inlet ≈278 °C, outlet ≈286 °C, 3300 MWth (F3F6 Table 1); dome 7.0 MPa (SKI) | — | Nominal for L2–L3 |

The bypass water (in the cross and the gaps) stays at single-phase density in every branch.
Only the in-channel coolant is voided.

### Verification trick

OpenMC in **multigroup mode** with GARNET's own library, on the same CSG geometry, isolates
GARNET's spatial and angular discretization error from cross-section error. The **continuous-energy**
run measures the multigroup and homogenization error on top of it. N7284 App. B Tables B-3 to B-5
give the expected scale: on SVEA-96, deterministic multigroup codes differ from CE KENO by
−199 pcm on average (NEWT) and +98 pcm (Polaris).

## 4. Modelling ladder

GARNET names are as on `2D-1D-transport-v2` at `abf10d0`. **Gx** marks a gap that needs new code.

| Rung | Model | GARNET features used | V&V check (reference) | Proposed pass criterion *(A)* | Gaps |
|---|---|---|---|---|---|
| R0 | 2D pin cell, reflective, four void states | `sn.SNTransportSolver` (Cartesian, `bc="reflective"`, `quadrature_2d`, `ldfe`) | k∞ vs OpenMC-MG (discretization) and OpenMC-CE (data); h and quadrature refinement (benchmark skill) | ≤ 20 pcm vs MG after refinement | G1 |
| R1 | 2D quarter lattice: one sub-bundle, a quarter of the diamond, half-wings, the channel and half the gap, reflective | as R0, with cut cells | k∞ and pin powers vs OpenMC-MG/CE; area check of every material vs analytic areas | MG: ≤ 50 pcm, pin RMS ≤ 0.5%; CE: report only | G1, G3 |
| R2 | 2D full lattice ×3 (96/92/84) × void states | as R1; `pin_power.pin_footprints`, `cell_footprints`, `footprint_flux` for pin powers | as R1; void reactivity per zone (Δk 0→40→70%) vs CE | Void coefficient within 5% of CE | G1, G3 |
| R3 | 3D single assembly, 2D/1D: per-layer material maps (96/92/84 lattices; void and density by layer) | `cart_2d1d.CartSN2D1DSolver` (implicit axial coupling, `axial_solver="sp3"` or `axial_discretization="nodal"`, `AggregatedCMFD` from `_coarse_cmfd`) | k, axial power and 3D pin powers vs OpenMC-MG and CE 3D; dz refinement near the part-length rod ends (Jarrett's "transport boundary layer"); MPACT-style Takeda comparison as the precedent (`vv/validation/takeda-2d1d-mpact`) | MG: ≤ 100 pcm, pin max ≤ 2% | G2, G5, G6 |
| R4 | Homogenized assembly and 2×2 colorset | `sph.flux_weighted_homogenize`, `sph_correct` / `sph_df_correct` [2026-12-16: removed; for SPH-DF use `sph_bcf_correct`]; `adf.assembly_face_factors`; `pin_power.group_form_functions` and `reconstruct_group_form_functions` (Kumar 2026 Eq. 4); diffusion / SP_N / SDP_N on the node mesh; colorset pattern as in `docs/c5g7_colorset_adf.md` | node-level k and assembly powers vs the heterogeneous 2D/1D colorset (R3 solver) and OpenMC | Assembly power ≤ 1%, reconstructed pin max ≤ 2% | G7 for controlled cases |
| R5 | 4×4 mini-core (as GRS), prescribed void map first, feedback later | R3 or R4; `feedback.TabulatedFeedback` (temperature tables); `coupling.CouplingContext` | vs OpenMC 3D (prescribed void); later vs GRS-814 trends | — | G8 |

### Gaps that need new code

| ID | Gap | Why | Proposed approach | Size |
|---|---|---|---|---|
| G1 | `SNTransportSolver` (2D Cartesian) takes only a `material_map`, with no mixed cells | Cut cells at the clad, walls and diamond. A pure staircase needs h ≲ 0.1 mm. | Pass the `MaterialBlend` mix arrays through (the 2D/1D path already does), or give each cut cell its own volume-weighted material (`blend.per_cell_blended_materials`). Exact cut areas from a circle/polygon clip (generalize `c5g7.pin_coverage`; `mesh._clip_convex` for the 45° walls). | S–M |
| G2 | `CartSN2D1DSolver` / `CartesianPlanes`: radial boundaries are vacuum only | A single assembly needs reflective sides (infinite lattice). | Reflective (mirror) incoming fluxes in the batched sweep, plus the matching DSA and CMFD boundary terms (`sn.diffusion_matrix` already handles reflective faces). | M |
| G3 | No SVEA geometry builder | | New `garnet/benchmarks/svea96.py` (proposed name): dimensions from §2 as named constants with source keys; outputs a Cartesian raster (material map + blends) for the 96/92/84 lattices and the axial layer stack; area self-checks. | M |
| G4 | No OpenMC/Serpent MGXS reader | | Read an OpenMC `mgxs` HDF5 library or statepoint tallies into `Material` (with P_L moments) and into branch tables; also the OpenMC model generator that uses the same constants as G3. | M |
| G5 | `Grid` has uniform dx and dz | Thin walls force a fine uniform mesh; part-length ends and blankets must sit on layer boundaries. | First: choose dz to divide 1227/2453/150 mm (*A*: exact thirds). Later, non-uniform axial layers in the 2D/1D stack if needed. | S (workaround) / M |
| G6 | `CartSN2D1DSolver` is isotropic (P0) only | Strong anisotropy near the water cross and the channel | Transport-corrected data first; anisotropic scattering only if R1/R2 show a bias against the MG reference with P_L data | M (deferred) |
| G7 | No cruciform control blade | Controlled colorsets | Blocked on blade geometry (not in dev-refs) | — |
| G8 | No BWR thermal hydraulics (two-phase, void) | `feedback` / `thermal` cover temperature only | Later: 1D channel drift-flux per assembly, or an external TH code (CTF, as GRS) through `coupling` | L (deferred) |

**Rejected routes.** None of these resolves the 45° diamond at an acceptable cost:

- triangular S_N (`tri_sn`, `TriSN2D1DSolver`): a structured equilateral lattice that only blends area at square interfaces;
- MOC (not implemented; `docs/moc_2d1d_feasibility_2026-10-26.md`);
- unstructured-mesh S_N (not available; `mesh.UnstructuredDiffusionSolver` is diffusion only).

`mesh.UnstructuredDiffusionSolver` on a gmsh mesh is still useful as an independent
body-fitted **diffusion** cross-check of R4.

## 5. References and risks

| Source | What it provides | Status |
|---|---|---|
| SSM | Best open Optima2 numbers (§2) | Text copy only; the column mapping of App. 2 p. 63 is only partly verified (the `pos.py` check was never finished) |
| WCAP-O2 / WCAP-O3 | Layout, part-length rod positions, water-cross description (Fig. 7-1); all dimensions redacted | In dev-refs |
| F3F6 | Only fully dimensioned SVEA drawing (SVEA-100); spacers, blankets; isotopics | In dev-refs |
| SKI | Optima2 zones (3.68 m; 4 × 1/3 and 8 × 2/3 rods), bypass fraction, Forsmark-3 plant data | path ? |
| GRS | A reference workflow: HELIOS pin-cell-homogenized XS → TORT-TD/CTF pin-by-pin, 4×4 Optima2 mini-core; library structure | Text in hand; mesh counts may be in figures (Ch. 6–9) |
| N7284 | SVEA-96 Δk statistics of SCALE vs CE KENO; the BWR case matrix; Polaris `cross` card | Input proprietary (App. E) |
| GRS PHYSOR-2020 (EPJ WoC 247 06035) | TORT-TD/CTF Optima2 model vs Serpent | **not obtained** (403) |
| Giust et al. NSE 175 (2013); EPFL thesis 5257 | LWR-PROTEUS Phase III Optima2 measurements (96/92/84-rod zones), with HELIOS, CASMO-5 and MCNPX models: the only public **experimental** benchmark | **not obtained** (paywall / 405) |
| NUREG/CR-7251 | Leibstadt SVEA-96 data (assembly pitch 152.4 mm, Table 16) | **not obtained** (403) |
| WCAP-16081-NP appendix (NRC ML031400797) | Optima2 geometry, scanned | **not obtained**; needs OCR |
| Uppsala UPTEC F10 042 | Optima2 pin data (inner radius 4.920 mm in a snippet) | truncated download |

| Risk | Impact | Mitigation |
|---|---|---|
| The Optima2-like geometry differs from the real one (diamond size, wing gap, pitch) | No comparison with plant or PROTEUS data | Keep it as a GARNET-vs-MC exercise until the downloads arrive; parametrize the builder |
| SSM column mapping is wrong for some rows | A wrong reference value | Finish the column check before freezing D1 |
| Cut-cell blending with volume weights in 0.7 mm walls and 0.46 mm gaps | Bias that converges slowly with h (cf. the C5G7 pin-area noise in `docs/c5g7_pin_resolved_plan.md`) | Exact areas; refinement study; OpenMC-MG as the ground truth |
| Isotropic scattering in Cartesian 2D/1D | Bias near water | Transport correction; measure the effect at R1 |
| Part-length rod ends in 2D/1D (axial boundary layer; N7284 and Jarrett) | Local pin-power errors | dz refinement around the ends at R3 |
| Run cost: fine raster × 3 lattices × void states × groups | GPU time | Quarter symmetry at R1; GH200 for R2/R3 |
| Redistribution of third-party PDFs | Cannot commit `dev-refs/svea` | Check the terms first; otherwise commit only `README` and citations |

## 6. Next steps (prioritized)

1. **User:** decide D1, the assembly pitch (152.4 mm Leibstadt vs about 147 mm Forsmark-3) and
   the active length (3680 vs 3710 mm).
2. **Manual downloads into `dev-refs/svea/`** (local only, never via the cluster):

   | Document | Where | Unblocks |
   |---|---|---|
   | GRS PHYSOR-2020 TORT-TD/CTF paper | EPJ Web Conf. 247, 06035 (2021) | water-cross treatment, Serpent comparison |
   | Giust EPFL thesis no. 5257 (and NSE 175, 2013) | EPFL Infoscience | PROTEUS Optima2 benchmark, geometry |
   | NUREG/CR-7251 | NRC ADAMS | assembly pitch, Leibstadt data |
   | WCAP-16081-NP appendix | NRC ADAMS ML031400797 (scanned; needs OCR) | Optima2 geometry |
   | Uppsala UPTEC F10 042 | `https://www.diva-portal.org/smash/get/diva2:328179/FULLTEXT01.pdf` | pin data |
   | SKB 1193244 PDF | from the 2 December session's tool-results folder (`webfetch-1796215637833-6gavnc.pdf`) | the source PDF next to its text copy |

3. Finish the SSM App. 2 column mapping (`pos.py`, light CPU, local) and confirm the diamond row
   (35 × 35 / 0.725 mm).
4. Write G3 (geometry builder) with an area self-test. Build an OpenMC model from the same
   constants (G4) and generate R0 data.
5. Write G1 (mixed cells in `SNTransportSolver`), then R0 and R1 against OpenMC-MG.
6. Write G2 (reflective radial boundaries in `CartSN2D1DSolver`), then R2 and R3.
7. R4 (SPH/ADF/pin-power colorset) and R5 (mini-core, prescribed void); TH feedback (G8) last.
