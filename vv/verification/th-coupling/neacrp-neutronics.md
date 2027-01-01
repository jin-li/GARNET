# TH coupling: NEACRP PWR rod ejection, neutronics side

Record of what was built and run on 2026-12-25 for `garnet/benchmarks/neacrp.py`,
`garnet/benchmarks/data/neacrp_pwr.json`, `tools/neacrp_from_komodo.py` and
`tests/benchmarks/test_neacrp.py`: the data of the NEACRP 3-D PWR rod-ejection benchmark
(H. Finnemann and A. Galati, NEACRP-L-335 Revision 1, 1992; cases A1, A2, B1, B2, C1, C2), the
core model on GARNET's uniform grid, its verification without thermal feedback, and the hooks
the coupling of `docs/th_coupling.md` uses. No thermal solver takes part in anything below.
Experimental feature. CPU only, one thread per solve; Python 3.12.16, numpy 2.5.5, scipy 1.18.1,
pytest 9.2.0 (iapws 1.5.5 only in the water check of section 1.4).

```bash
python -m pytest -q tests/benchmarks/test_neacrp.py              # fast
python -m pytest -q -m slow tests/benchmarks/test_neacrp.py      # reference comparisons
```

| Run | Result |
|---|---|
| fast selection | 24 passed, 5 deselected, 19 s (2026-12-25, the Python container, one thread) |
| slow selection | 5 passed, 24 deselected, 152 s (the same; C1 61 s, A1 24 s, B1 21 s, time-step study 25 s, mesh convergence 20 s) |

A number is asserted by a test only where the test is named next to it, or where it is one of
the values listed in section 10. Every other number was measured with one-off scripts that are
not part of the tree (they are kept with their JSON records in the workspace folder
`work/neacrp/`, which is not tracked); some of them are marked (script), not all. Six of those
records were re-run by a second worker and reproduced to 1e-14 (section 10); the rest were not
re-run. Wall times were taken on a machine that other jobs shared; those of section 7 on a nearly
idle one except where said.

Status in one paragraph. The data are KOMODO's transcription of the benchmark, not the
benchmark report, which could not be obtained. Extrapolated to the limit of the mesh refinement
(script, not a test), the model's critical boron of the zero-power cases is close to KOMODO's
(A1: 560.0 to 560.2 ppm against 560.53 ppm; B1 and C1: KOMODO's value lies inside a band of
about 6 ppm). The benchmark's reference solution (as tabulated in [N], section 3.1) is 7 to
8 ppm higher. Section 3.4 compares with a high-order diffusion eigenvalue attributed to a
preprint [K] of which no copy was available to check it; the conclusion drawn from it there is
not established. The finite-volume solution
converges slowly in the radial mesh: the affordable mesh (4 cells per 10.8 cm) is 12 ppm high in
critical boron and 3 % low in the worth of the ejected rod of A1, the fine one (8 cells) 3.5 ppm
and 1 %. No published assembly-wise power map of the reference solution was found, so the power
distribution is compared with GARNET's own nodal solver only.

## 1. Data

### 1.1 Source

`garnet/benchmarks/data/neacrp_pwr.json` (27 kB) is written by `tools/neacrp_from_komodo.py`
(standard library only) from the sample inputs of the nodal code KOMODO
(<https://github.com/imronuke/KOMODO>, MIT licence, Copyright (c) 2017 imronuke, tree
`dec8c463e0c3c337db796e9569b044416868d083`): `smpl/static/NEACRP/{A1,...,C2}` and
`smpl/transient/NEACRP/{A1t,...,C2t,A1t_coarse}` with the files they include. The file records
the SHA-256 of the 19 input files and of the three KOMODO source files that were read
(`mod_xsec.f90`, `mod_th.f90`, `mod_io.f90`). Regenerating it gives the identical file:

```bash
python3 -I tools/neacrp_from_komodo.py <folder with static/ and transient/> \
    --komodo-src <folder with the three .f90 files> --output garnet/benchmarks/data/neacrp_pwr.json
```

The inputs are read as text; nothing of KOMODO is executed.

### 1.2 What each quantity is

Units and rules were taken from KOMODO's source and its documentation pages (`docs/*.md` of the
same tree), not assumed.

| Quantity | Data | Confirmed in |
|---|---|---|
| Groups, compositions | 2 groups, 11 compositions (1 to 3 reflector, 4 to 11 fuel); one fission spectrum (1, 0) | inputs |
| Base table per composition and group | transport cross section, absorption, nu-fission, kappa-fission, scattering matrix (from, to); 1/cm, kappa-fission in J/cm | `mod_xsec.f90` (`D = 1/(3 sigtr)`), `xsec.md` |
| Boron | `+ c (B - 1200.2 ppm)`, c per ppm | `mod_xsec.f90`, card `%BCON` |
| Fuel temperature | `+ f (sqrt(Tf) - sqrt(891.45 K))`, f per sqrt(K) | `mod_xsec.f90`, card `%FTEM` |
| Moderator temperature | `+ m (Tm - 579.75 K)`, m per K | `mod_xsec.f90`, card `%MTEM` |
| Coolant density | `+ l (rho - 0.7125 g/cm^3)`, l per g/cm^3 | `mod_xsec.f90`, card `%CDEN` |
| Control rod | increment of a fully rodded node, per composition; a partly rodded node gets the rodded volume fraction times the increment; afterwards negative absorption, fission and scattering values are set to zero, in rodded columns only | `mod_xsec.f90` (`crod_updt`) |
| Rod position | tip at `37.7 + 1.5942237 * steps` cm above the model bottom, 228 steps at most; every node of the column above the tip is rodded, the top reflector included | `mod_xsec.f90`, card `%CROD` |
| Geometry | assembly pitch 21.606 cm; 18 layers of 30, 7.7, 11, 15, ten of 30, 12.8, 12.8, 8 and 30 cm (427.3 cm); three planar maps (axial reflector; lowest fuel layer; the other fuel layers); quarter core (series A, B) and half core (series C) | card `%GEOM` |
| Boundary codes | 0 zero flux, 1 zero incoming current, 2 reflective | `geom.md` |
| Kinetics | six families, beta = 2.584e-4, 1.52e-3, 1.3908e-3, 3.0704e-3, 1.102e-3, 2.584e-4 (sum 0.0076); decay 0.0128, 0.0318, 0.119, 0.3181, 1.4027, 3.9286 1/s; velocities 2.8e7 and 4.4e5 | card `%EJCT`; the unit of the velocities is not stated in KOMODO's pages, cm/s by magnitude |
| Ejection | final position 228 steps, start 0 s, speed 2280 (A1, B1, C1), 1280 (A2, C2), 780 (B2) steps/s: 0.1 s in every case | card `%EJCT` |
| Time steps of KOMODO | 5 s in total; 5 ms, after 1 s 50 ms (zero power); 10 ms, after 1 s 100 ms (full power) | card `%EJCT` |
| Thermal card | power level 1e-4 % or 100 %; 693.75 MW for the quarter core; inlet 559.15 K; 82.12102 kg/s per assembly; pellet radius 4.1195 mm, gap 0.068 mm, cladding 0.571 mm, pin pitch 12.655 mm; 264 fuel pins and 25 guide tubes; 1.9 % of the power released in the coolant | card `%THER`, `ther.md` |
| Thermal constants that are not on the card | gap conductance 1e4 W/(m^2 K); Doppler temperature `0.3 T_centre + 0.7 T_surface`; fuel and cladding conductivity and specific-heat laws; densities 10412 and 6600 kg/m^3; flow area per fuel pin `pitch^2 - pi d^2/4`; water table of nine rows | `mod_th.f90`, `mod_io.f90` |
| Pressure | 15.5 MPa | only the name and comment of KOMODO's water table; confirmed by the comparison of section 1.4 |

### 1.3 Cross-check of the inputs

The parser compares each static input with its transient input (cross sections, geometry,
feedback derivatives, rod card, thermal card), every case with case A1 inside each set, the
half-core maps with the quarter-core maps, and `A1t_coarse` with `A1t`: 160 comparisons agree,
8 differ, and none of the 8 is a conflict:

- six: the static input of each case searches the critical boron (`%CBCS`), the transient input
  fixes it (`%BCON`) at 560.53 (A1), 1156.08 (A2), 1247.38 (B1), 1184.55 (B2), 1127.69 (C1) and
  1156.06 ppm (C2). These are KOMODO's own critical borons and are kept as `komodo_boron`;
- one: in the half-core bank map one position of bank 3 is bank 8, the single rod that series C
  ejects;
- one: `A1t_coarse` divides the radial nodes in 2, `A1t` in 1 (a mesh setting of KOMODO).

### 1.4 Comparison with what is public about the specification

Note of 2026-12-31: the report has since been read; section 1.5 compares it with the data file
and settles the disagreement and the unconfirmed list below. The text of 2026-12-25 follows
unchanged.

The report NEACRP-L-335 was not obtained (the NEA site refuses automated requests). The
following statements of it, found in public documents, agree with the data file:

| Statement | Data file | Public source |
|---|---|---|
| 2775 MW, 157 fuel assemblies, 64 reflector positions, width 21.606 cm, 49 control assemblies | the same (test `test_core_layout_matches_published_counts`) | Sembiring, Pinem and Liem, J. Tek. Reaktor Nukl. Tri Dasa Mega 17(3), 2015, <https://ejournal.brin.go.id/tridam/article/view/2331> |
| Rod positions 0, 100, 200, 228 steps are 37.7, 197.122, 356.545 and 401.183 cm | the same to 1e-3 cm (test `test_rod_positions_match_published_heights`) | the same paper, Table 1 |
| C1: 17 control assemblies at 0 steps, 32 at 228 steps | the same | the same paper, Table 1 |
| A2: 100 and 200 steps; B2: 150 and 200 steps | the same | Judd and Weaver, "A three-dimensional nodal neutron kinetics capability for RELAP5" (INEL), Figure 1, <https://digital.library.unt.edu/ark:/67531/metadc669151/> |
| The benchmark gives partial derivatives of the transport cross section | the same form | the same report ("partial transport cross section data specified in the benchmark problem") |
| Zero-power fuel temperature 286.0 C | 559.15 K | the same report, Table 2 |

One public statement disagrees with the data: Table 1 of Sembiring et al. gives for C2 17
control assemblies at 100 steps and 32 at 200 steps; KOMODO's inputs put banks 1 and 3 (5
assemblies; bank 8 of the half core is one of them) at 100 steps and 44 at 200 steps. Moving
banks 2, 5 and 7 to 100 steps changes k by -406.4 pcm (A2 and C2 alike, r = 2, nz = 28, script),
about 41 ppm of boron, while KOMODO's own critical boron of these cases is within 4.5 ppm of the
reference solution. KOMODO's positions are kept.

From KOMODO only, not confirmed by any public document that was found: the cross sections and
their derivatives, the composition maps, the ejection time, the delayed-neutron data and
velocities, the zero-power level (1e-4 %), the mass flow, the pressure, the gap conductance and
the material laws, the flow-area definition, the heat-transfer correlation, the water table.

Water. KOMODO's built-in table agrees with IAPWS-IF97 at 15.5 MPa in density and enthalpy
within 4e-5 from 543.15 to 603.15 K and within 1.1e-4 at 613.15 K (script, with `iapws`), which
confirms the pressure. Its last row, 617.91 K, has 598.96 kg/m^3 where IF97 gives 594.52. Its
transport properties leave IF97 from 603.15 K on (rows 603.15, 613.15, 617.91 K): kinematic
viscosity 0.1436, 0.1959, 0.2208e-6 m^2/s against 0.1167, 0.1154, 0.1148e-6; Prandtl number
1.167, 1.516, 1.682 against 1.011, 1.157, 1.295. The inlet density of the zero-power state is
753.4308 kg/m^3 by linear interpolation in KOMODO's table (the model's default) and
753.6069 kg/m^3 by IF97; the difference is worth +3.6 pcm or +0.37 ppm of critical boron (A1;
B1 +3.5 pcm, C1 +3.7 pcm).

### 1.5 Comparison with the specification itself (2026-12-31)

The report was read on 2026-12-31: NEACRP-L-335 Revision 1 with the addendum letter of
18 February 1992, a scan of 75 pages without a text layer (SHA-256 of the file
`1d95cce6519fa66f765cb5f3290eb2a95c0b03459410223fb7a87557c03521c3`). Neither the scan nor the
transcription made from it is in the repository. Section 1.4 stays as written on 2026-12-25.

**How the pages were read.** By a script from the page bitmaps: each character of the numeric
tables was cut out, the characters were grouped by shape, and the groups were labelled by eye.
Every digit of Tables 2.6.1 to 2.6.11 (4666 digits) was checked a second time by the number of
closed loops of its shape and classified once more with the specks of the scan removed;
characters on which the passes disagreed, or whose margin was small, were looked at one by one,
which corrected three digits. The reader had seen parts of the data file beforehand (its
structure, the first values of each table, the kinetics data, the maps): the reading is
independent in procedure, not blind. Read a second time by eye on enlarged page images, all as
transcribed: Tables 2.5.1 and 2.5.2 (all numbers), Tables 2.6.1, 2.6.4 and 2.6.10 (all numbers,
among them the three corrected digits) and the fuel-density sentence of Section 2.7. One map
cell is uncertain: Figure 2.5, third row from the top, tenth column, where the scan is damaged.
It reads 11, as its three mirror cells do, and lies in the half of the core that the data file
does not store.

**What was compared.** 2251 pairs of numbers, by a script. A changed digit, a changed map cell
and a changed rod mark were each planted once and found.

| Quantity | Place in the specification | Pairs |
|---|---|---|
| Cross sections of the 11 compositions | Tables 2.6.1 to 2.6.11 | 99 |
| Their derivatives (boron, moderator temperature, density, root of the fuel temperature) | the same | 396 |
| Reference values of the derivatives (1200.2 ppm, 306.6 C, 0.7125 g/cm^3, 618.3 C) | the same | 44 |
| Composition maps, half core and quarter core | Figures 2.3 to 2.5 | 702 |
| Control-assembly positions | Figure 2.2 | 153 |
| Steps at each position, six cases | Figures 3.1 to 3.6 | 630 |
| Rod increments in the core | Table 2.5.1 | 18 |
| Rod increments in the upper reflector | Table 2.5.2 | 27 |
| Layers, cell widths, boundary condition, rod tip heights | Sections 2.1 and 2.2 | 128 |
| Ejected rod, ejection time, power | addendum letter, pages 15 and 38 of the scan | 30 |
| Kinetics data | Tables 2.1 and 2.2 | 14 |
| Inlet temperature, mass flow, pressure, rod-cell dimensions, heat split | Tables 2.7 and 2.8 | 10 |

**Agreement.** Every number in the first seven rows and in the last four agrees in every printed
digit. The specification tabulates the fission cross section and the energy per fission
(0.3213e-10 and 0.3206e-10 J); the data file holds their product, and 23 of the products (6
cross sections, 17 derivatives) are one unit off in the sixth digit, at most 9e-6 relative.
They scale the power and do not enter k. A handwritten remark in the scan asks for kelvin
under the root of the fuel temperature; the data file and the model use kelvin.

**Two differences, both in the upper axial reflector** (the layer from 397.3 to 427.3 cm), ten
numbers of Table 2.5.2:

1. *Driver section.* The absorber is 362.159 cm long. Above it the specification puts a driver
   section with increments of its own. The data file has neither the length nor these
   increments, and the model treats everything above the rod tip as absorber (section 5,
   item 2). Only a rod below 17.2 steps has its driver section inside the model: the fully
   inserted rods of A1 (41 assemblies), B1 (9) and C1 (17). In A2, B2 and C2 the absorber ends
   at 559 cm or higher.
2. *Absorber type 2.* The data file stores the increments per composition, and the reflector
   composition carries those of type 1. The specification uses type 2 above the 8 assemblies
   that have type 2 in the core. All six cases.

| Increment (1/cm) | Data file, whole reflector (type 1) | Specification, type 2 | Specification, driver section |
|---|---|---|---|
| transport, group 1 | 0.0037322 | 0.00374092 | 0.00697102 |
| scattering 1 to 2 | -0.00319253 | -0.00314239 | -0.00119034 |
| absorption, group 1 | 0.0024777 | 0.00242926 | 0.0000879034 |
| transport, group 2 | -0.0219926 | -0.0167503 | -0.0113498 |
| absorption, group 2 | 0.0255875 | 0.0256478 | 0.00170043 |

**What the two differences are worth.** Computed with the core model on 2026-12-31: a script
replaces, in memory, the cross sections of the cells that touch the layer; the package is not
changed. Uniform state at 286 C, nz = 57, the boron fixed at the critical boron of the
unchanged data on the same mesh, `tol_k` 1e-11 and `tol_source` 1e-9, one thread. The table
gives specification minus data file, both differences together; the boron column uses the
model's own boron worth (-9.35 to -9.70 pcm/ppm, one more solve at +10 ppm).

| Case | r | Worth of the ejected rod, data file (pcm) | k, rods at their start (pcm) | Critical boron (ppm) | Worth of the ejected rod (pcm) |
|---|---|---|---|---|---|
| A1 | 2 | 750.06 | +0.376 | +0.039 | -0.065 |
| A1 | 4 | 796.67 | +0.397 | +0.041 | -0.071 |
| B1 | 2 | 846.94 | +0.037 | +0.004 | -0.023 |
| B1 | 4 | 837.26 | +0.039 | +0.004 | -0.024 |
| C1 | 2 | 981.67 | +0.070 | +0.008 | -0.049 |
| C1 | 4 | 967.15 | +0.074 | +0.008 | -0.051 |

- The driver section makes all of it. Type 2 alone changes k by 0.0002 pcm or less in every
  case, A2, B2 and C2 included (0.00002 pcm there, at 286 C with KOMODO's boron).
- Numerical noise is 0.0001 pcm: the difference of two k values and the exact perturbation
  formula (adjoint flux of the unchanged data, flux of the changed data) agree within
  0.00004 pcm wherever both were made (every row but C1 on r = 4). A tenfold tightening of
  the tolerances changes the A1 value by 1e-5 of itself (0.375897 and 0.375893 pcm).
- Replacing the layer by the model's own values, as a test of the script, returns the cross
  sections to 3e-15 and k to 4e-11 pcm. Removing every rod increment of the layer, as a test
  that the layer acts at all, moves k by +0.65, +0.29 and +0.33 pcm (A1, B1, C1, r = 2).
- The mesh dominates the uncertainty. A1, k: +0.315, +0.376, +0.397 pcm for r = 1, 2, 4 at
  nz = 57, and +0.315, +0.321, +0.327, +0.329 pcm for nz = 57, 114, 228, 456 at r = 1. Read off
  these series without a formal extrapolation, the fine-mesh values of A1 are about +0.43 pcm
  in k and -0.08 pcm in the rod worth.
- The package's adjoint solve did not converge for C1 (r = 2), A1 (r = 2, nz = 114) and A1
  (r = 4, "nonphysical fixed-source iterate"); the script iterates the adjoint itself, and its
  k equals the forward k within 1e-8. Not examined further.

The model and the data file are left as they are: the largest effect is 0.04 ppm of critical
boron and 0.08 pcm of rod worth, against the 7 ppm of section 3.4 and the 6 to 25 pcm by which
the rod worth on r = 4 differs from the reference there.

**What this settles.**

- The list "from KOMODO only" of section 1.4: the cross sections and derivatives, the
  composition maps, the ejection time of 0.1 s, the delayed-neutron data, the velocities and
  their unit (cm/s; section 5, item 11), the zero-power level (2775 W, which is 1e-4 %), the
  mass flow (12893 kg/s), the pressure (155 bar; section 5, item 6), the gap conductance, the
  material laws and the zero-flux boundary on the outer reflector surface are as the
  specification has them. The flow-area definition, the heat-transfer correlation and the
  water table of that list are not in the specification at all ("Thermal part" below).
- A2 and C2 have 5 control assemblies at 100 steps and 44 at 200 steps (Figures 3.2 and 3.6),
  as KOMODO and the data file have it, not 17 and 32 (section 1.4; section 5, item 8).
- A withdrawn rod stands in the upper reflector, and the control-assembly increments hold
  there with the fission increments set to zero (addendum letter), as the model does it
  (section 5, item 2). What the specification does not have is absorber up to the top of the
  model above a fully inserted rod: that is difference 1.
- The 7 ppm between the reference solution and both KOMODO and this model (section 3.4) do not
  come from KOMODO's transcription of the nuclear data. Everything that sets the critical
  boron of A1 at 286 C agrees in every printed digit except the reflector layer, and that
  layer is worth +0.04 ppm. The offset is also nearly the same in the three cases (7.2, 7.2,
  7.6 ppm) while the number of inserted rods is 41, 9 and 17. What remains is the reference
  solution itself (method, mesh) or something outside the tables, such as the water density
  at the inlet state (+0.37 ppm for one such choice, section 1.4). Which of them was not
  examined.

**Thermal part.** Read on 2026-12-31 by eye on images of pages 1, 2, 9 to 16 and 38 of the
scan, not by the character script. The reader read the pages before opening the data file and
knew of it only the fuel density. Read a second time by eye: the four relations, the gap
conductance, the Doppler temperature, the heat split with the flow distribution, and the
passage on channels and the power profile.

- Agree with the data file and with `thermal_problem` in `garnet/benchmarks/neacrp.py`, every
  coefficient: the conductivity of the fuel 1.05 + 2150/(T - 73.15) and of the cladding
  7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3 in W/(m K); the heat capacity of the fuel
  162.3 + 0.3038 T - 2.391e-4 T^2 + 6.404e-8 T^3 and of the cladding 252.54 + 0.11474 T in
  J/(kg K), T in kelvin; the cladding density 6.6 g/cm^3; the gap conductance, constant at
  1e4 W/(m^2 K); the weight 0.7 in the Doppler temperature; 98.1 % of the power released in
  the fuel and 1.9 % in the coolant; the mass flow distributed uniformly among the channels
  (12893 kg/s over 157 assemblies is the 82.12102 kg/s of the data file); a homogeneous
  pressure of 155 bar; the pellet, cladding and pitch dimensions, 264 fuel pins and 25 guide
  tubes. The gap width of the data file, 0.068 mm, follows from the three diameters.
- Prescribed, and the internal solver does it (`garnet/th/channel.py`): a flat radial profile
  of the power density in the fuel; no expansion of fuel and cladding (the rod's dimensions
  are fixed). Recommended, and the model's default: one channel region for each fuel assembly.
- Wording to note. The Doppler temperature is formed "from the fuel temperature at the fuel
  rod center" and "on the fuel rod surface"; the model takes the pellet surface, as KOMODO
  does. The specification also says that no delayed energy release is considered; this was
  not compared with the model here.
- Not prescribed on the pages read: a correlation for the heat transfer between cladding and
  coolant (the section "Heat Exchange Correlations" holds the gap conductance only), the
  properties of water, and a flow area or the cells that carry the flow. The Dittus-Boelter
  correlation, the water table and the flow area per fuel pin without the guide-tube cells
  are therefore KOMODO's choices and not the benchmark's (section 5, items 5 and 7). The
  specification gives the guide-tube diameters (12.259 mm outside, 11.448 mm inside), which
  the data file does not have: counting the water around the 25 guide tubes would add 4.5 %
  to the flow area, counting also the water inside them 15.4 %. The other pages of the report
  were not read for this, so a statement elsewhere is not excluded.
- Fuel density, open. Section 2.7 of the specification: "The UO2 density without dishing is
  10.412 g/cm3 (95 % of the theoretical density) at a temperature of 20 °C. The pellet dishing
  amounts to 1.248 %." The data file has 10412 kg/m^3 (KOMODO's `th_trans`), the value without
  dishing. With the dishing taken off, the density is 10282 kg/m^3 and the heat capacity of the
  fuel 1.25 % smaller. Which of the two the reference solution used is not known. Nothing was
  changed, and the effect on a transient was not computed.
  Note of 2027-01-01: the effect has since been computed for case B1 on r = 4 (criteria TP7,
  `neacrp-fuel-density.md`). With 10282 kg/m^3 the maximum is 1.00 % of its value lower and
  the power at 5 s 0.26 % of its value lower. Which value the reference solution used is
  still not known, and the data file is unchanged.

**Not compared.** The BWR part of the report, and the pages not named above. The fission
spectrum (1, 0) of the data file was not found in the specification.

## 2. Core model

`NEACRPProblem(case, refine, nz)` or `build_neacrp(...)`.

### 2.1 Mesh

- Radial: `refine` cells per 10.803 cm (half an assembly). Quarter core 17 x 17 half-assembly
  nodes, half core 34 x 17. Positions outside the reflector staircase are excised (`active`).
  Cells: 201,552 for `refine=4, nz=57` and 806,208 for `refine=8, nz=57` in the quarter core,
  twice that in the half core.
- Axial: `nz` equal cells over 427.3 cm. The planes at 30, 37.7 and 397.3 cm and the rod tips
  fall inside cells. A cell that holds several parts gets the volume average of their cross
  sections (each part with its own composition, rod increment and zero clipping; the transport
  cross section is averaged and D formed from the average), which is KOMODO's rule for the node
  that holds a rod tip. With nz = 57 (7.4965 cm) the planes at 30 and 397.3 cm are 0.014 cm from
  a face and the plane at 37.7 cm 0.22 cm.
- One material per (assembly, axial cell): a field given on the grid is averaged over the radial
  cells of each assembly. At a uniform state the quarter core has 40 distinct materials.
- Series A and B use the quarter core (the ejected rods keep the symmetry), series C the half
  core (one peripheral rod on a symmetry axis). The half-core model of A1 reproduces the
  quarter-core k within 2e-8 and its power map within 1e-5 (test
  `test_half_core_reproduces_the_quarter_core`).
- Orientation: KOMODO lists the y sizes from south to north but prints the maps from the north
  row down. Grid y follows the map rows; the model is KOMODO's mirrored in y.

### 2.2 Cross sections

KOMODO's formula in its order: base, boron, fuel temperature, moderator temperature, coolant
density, rod; zero clipping in rodded columns; `D = 1/(3 Sigma_tr)`. The test
`test_cross_sections_follow_the_formula` evaluates the formula with plain loops over the parts
of a cell for four cases and meshes with random fields and compares to 1e-12.

The top reflector above an inserted rod is rodded, as in KOMODO: the rod increment makes the
nu-fission of the reflector composition negative, the clipping sets it to zero. A rod at 228
steps has its tip at 401.183 cm, 3.9 cm above the fuel, so the "withdrawn" rod still occupies
26.1 cm of the top reflector.

### 2.3 Boundary conditions

| Face | KOMODO code | GARNET condition | Why |
|---|---|---|---|
| Symmetry planes (quarter core: x = 0 and y = 0; half core: y = 0) | 2 | `"reflective"` | zero net current |
| Outer faces of the radial reflector, on the bounding box and on the staircase of the excised positions (`mask_bc`) | 0 | `"zero-flux"` | KOMODO's zero flux at the node surface; GARNET puts the zero on the cell face, the same place |
| Bottom and top of the axial reflectors | 0 | `"zero-flux"` | the same |

`outer_bc="vacuum"` replaces the zero flux by zero incoming current, to compare with solutions
computed that way: +1.5 pcm in k for A1 (script).

### 2.4 Thermal state when no field is given

Zero-power cases: fuel and moderator at the inlet temperature 559.15 K, coolant at the inlet
density (KOMODO's table, 753.43 kg/m^3). Full-power cases: the reference values of the formula
(891.45 K, 579.75 K, 712.5 kg/m^3), a uniform state that only serves as a starting point. With
`%THER` active the first numbers on KOMODO's feedback cards (891.19 K, 559.19 K, 0.7464 g/cm^3)
are only initial guesses (KOMODO's `ftem.md`) and are not used here.

### 2.5 One assembly alone

`build_neacrp_assembly(case, position)` is one fuel assembly of the core map with its axial
reflectors and its rod, reflective on its four sides, at 2775 MW / 157 = 17.675 MW: the small
problem of `docs/th_coupling.md` (TP1). Its k equals the eigenvalue of the axial two-group
finite-volume matrix, built in the test with dense linear algebra and no solver of the package,
within 1.3e-10 (four assemblies tried by script, two in the test
`test_one_assembly_alone_against_a_dense_axial_solution`), and does not depend on the radial
mesh (6e-15). The assembly next to the centre of A2, alone, has k = 0.94398 at KOMODO's boron
and is critical at 446.46 ppm.

## 3. Verification without thermal feedback

At zero power the benchmark's initial state has no feedback, so critical boron, rod worth and
power distribution of A1, B1 and C1 can be compared with published values directly. The
full-power cases cannot (section 3.7).

### 3.1 Published values

| Quantity | A1 | B1 | C1 | A2 | B2 | C2 | Source |
|---|---|---|---|---|---|---|---|
| Critical boron (ppm), reference solution | 567.7 | 1254.6 | 1135.3 | 1160.6 | 1189.4 | 1160.6 | [N] |
| Reactivity release (pcm), reference solution | 822 | 831 | 958 | 90 | 99 | 78 | [N] |
| Critical boron (ppm), KOMODO | 560.53 | 1247.38 | 1127.69 | 1156.08 | 1184.55 | 1156.06 | KOMODO's transient inputs |
| Power peaking factor, reference solution | | | 2.187 | | | 2.221 | [S] |
| Peaking factor, reference solution, back-computed | about 2.856 | about 1.930 | | about 2.221 | about 2.109 | | [J] |
| k at 567.7 ppm, vacuum boundary, hybrid finite-element diffusion (unconfirmed) | 0.999291 | | | | | | [K] |

- [N] NuScale Power, response to NRC RAI 9936 on TR-0716-50350 "Rod Ejection Accident
  Methodology", 2022, Table A-1, column "NEACRP" (the benchmark's reference solution, computed
  with PANTHER): <https://www.nrc.gov/docs/ML2225/ML22257A188.pdf>. The same table gives the
  transient results that `REFERENCES` in `neacrp.py` holds for the coupled runs (maximum power,
  its time, final power and temperatures).
- [S] Sembiring, Pinem and Liem, Table 2, reference column (from NEA/NSC/DOC(93)25):
  <https://ejournal.brin.go.id/tridam/article/view/2331>. The paper does not define the factor.
- [J] Judd and Weaver, Table 2: RELAP5 with NESTLE gives 2.865 (0.3 %), 1.926 (-0.2 %), 2.203
  (-0.8 %), 2.101 (-0.4 %) for A1, B1, A2, B2, the percentages being its deviation from the
  reference. The reference values above are these numbers divided back; the table was read from
  a scanned page, so they are not solid (the value for A2 equals the 2.221 that [S] gives for
  C2, the same core). <https://digital.library.unt.edu/ark:/67531/metadc669151/>
- [K] K. M. Kim and Y. S. Jung, arXiv:2610.36716, Table 5 (the thermal state is not stated; a
  lower expansion order differs by -4.5 pcm): <https://arxiv.org/abs/2610.36716>. Not
  verified: unlike [N], [S] and [J], of which text copies are kept in the workspace
  (`work/downloads/refs/`, where the values of the table above were found again by a second
  worker), no copy of [K] exists there, and the citation, the value and the remarks in
  parentheses could not be checked. Treat 0.999291 as unconfirmed.

Where the copies were checked: every value of `REFERENCES` in `neacrp.py` except
`k_at_567.7_ppm_vacuum` occurs in the text copy of [N] (Table A-1, column "NEACRP"; the document
says that reference solution was computed with PANTHER) or of [S] (Table 2, 2.187 and 2.221);
the [J] numbers 2.865, 1.926, 2.203, 2.101 and their percentages occur in the text copy of [J].

Note of 2026-12-31: the results report itself (H. Finnemann, H. Bauer, A. Galati and
R. Martinelli, "Results of LWR Core Transient Benchmarks", NEA/NSC/DOC(93)25, October 1993,
<https://www.oecd-nea.org/science/docs/1993/nsc-doc93-25.pdf>) has since been read on a scan,
by two readers independently, the second without knowledge of the first reading or of the
stored values: Tables 3.1 and 3.2 and the reference rows of Tables 5.1 to 5.11. The two
readings agree in all 90 values of Tables 3.1 and 3.2 that were compared, and every value of
`REFERENCES` except `k_at_567.7_ppm_vacuum` is printed in the report with the same digits (82
comparisons; most values are printed in two tables). `REFERENCES` keeps its values; its source
strings now name the report. What the report adds to the table above:

- The reference solution is PANTHER with 4 radial nodes per assembly and 16 axial layers.
- Reactivity release, Table 3.1: 821.8 (A1), 831.0 (B1), 958.0 (C1), 89.5 (A2), 99.1 (B2) and
  78.1 pcm (C2). The row above is the report's own rounding of these in its Table 5.4.
- Nodal power peaking factor F_Q, Table 3.1 and the reference row of Table 5.2: 2.874 (A1),
  1.932 (B1), 2.187 (C1), 2.221 (A2), 2.109 (B2) and 2.221 (C2). This confirms the two values
  of [S] and, of the values computed back from [J], those of A2 and B2; for A1 and B1 the
  report has 2.874 and 1.932 where the table above has "about 2.856" and "about 1.930".
- F_xy, Table 3.1: 1.909 (A1), 1.276 (B1), 1.445 (C1), 1.198 (A2), 1.170 (B2) and 1.198 (C2).
- Table 5.3, "homogeneous power peaking factor", has no reference row.
- Of its reference the report says (page 5): "No attempt has been made up to now to obtain
  spatially and temporally converged reference solutions. However, results of nodal
  calculations with 2x2 neutronic and thermal hydraulic meshes per assembly are used as
  references for the purpose of evaluation of the individual solutions." The values are the
  revised PANTHER results of a letter of 3 September 1993 (its reference 2). Its Tables 4.1 to
  4.3 give the sensitivity of A2, A1 and C1 to the mesh and to the time step: for A1, PANTHER
  has a maximum of 0.899 at 0.647 s with one node per assembly and 1.179 at 0.560 s with four;
  for C1 see `neacrp-time-step.md`, section 6; for A2 the maximum stays between 1.077 and
  1.080.

Note of 2027-01-01: since this date `REFERENCES` holds the report's digits of Table 3.1 for the rod
worth (821.8, 89.5, 831.0, 99.1, 958.0, 78.1 pcm) and of Table 3.2 for the time of the maximum
of B1 and C1 (0.517 and 0.268 s). The table above and the differences in this record were
written with the rounded values; no verdict changes.

Not found in any public document that could be read: the assembly-wise power map and the axial
power shape of the reference solution; the refined reference solution of 1997 (a search-engine
summary of <https://www.sciencedirect.com/science/article/pii/S1738573323000955> says 561.2 ppm
for A1; the page refuses automated requests and the number was not read by us); KOMODO's rod
worths.

### 3.2 Mesh study

Critical boron by the model's search on each mesh; worth of the ejected rod
`1e5 (k_out - k_in) / (k_out k_in)` at that boron; peaking factors of the initial state:
assembly, axial (on the benchmark's 16 fuel layers) and nodal (largest assembly-and-layer power
density over the core mean). Tolerances 1e-9 and 1e-7. All by script.

| Case | r | nz | Cells | k at KOMODO's boron | Critical boron (ppm) | Rod worth (pcm) | Peaking: assembly / axial / nodal |
|---|---|---|---|---|---|---|---|
| A1 | 1 | 57 | 12,597 | 1.0101776 | 665.707 | 588.92 | 1.712 / 1.507 / 2.583 |
| A1 | 2 | 57 | 50,388 | 1.0033832 | 595.360 | 750.06 | 1.856 / 1.506 / 2.798 |
| A1 | 4 | 28 | 99,008 | 1.0011436 | 572.296 | 796.29 | 1.889 / 1.501 / 2.839 |
| A1 | 4 | 57 | 201,552 | 1.0011023 | 571.872 | 796.67 | 1.890 / 1.506 / 2.849 |
| A1 | 4 | 114 | 403,104 | 1.0011060 | 571.909 | 796.67 | 1.890 / 1.505 / 2.848 |
| A1 | 8 | 57 | 806,208 | 1.0002981 | 563.594 | 813.57 | 1.905 / 1.506 / 2.871 |
| B1 | 1 | 57 | 12,597 | 1.0086286 | 1339.456 | 860.85 | 1.338 / 1.514 / 2.027 |
| B1 | 2 | 57 | 50,388 | 1.0035502 | 1285.119 | 846.93 | 1.278 / 1.514 / 1.936 |
| B1 | 4 | 28 | 99,008 | 1.0015413 | 1263.745 | 837.03 | 1.267 / 1.512 / 1.916 |
| B1 | 4 | 57 | 201,552 | 1.0015191 | 1263.510 | 837.26 | 1.267 / 1.514 / 1.919 |
| B1 | 4 | 114 | 403,104 | 1.0015213 | 1263.532 | 837.26 | 1.267 / 1.514 / 1.919 |
| B1 | 8 | 57 | 806,208 | 1.0005433 | 1253.136 | 829.27 | 1.273 / 1.514 / 1.927 |
| C1 | 1 | 57 | 25,194 | 1.0099535 | 1234.167 | 998.48 | 1.560 / 1.514 / 2.363 |
| C1 | 2 | 57 | 100,776 | 1.0039235 | 1169.467 | 981.67 | 1.436 / 1.513 / 2.175 |
| C1 | 4 | 28 | 198,016 | 1.0016274 | 1144.989 | 966.72 | 1.440 / 1.511 / 2.177 |
| C1 | 4 | 57 | 403,104 | 1.0016033 | 1144.733 | 967.15 | 1.440 / 1.513 / 2.180 |
| C1 | 4 | 114 | 806,208 | 1.0016055 | 1144.756 | 967.12 | 1.440 / 1.513 / 2.180 |
| C1 | 8 | 57 | 1,612,416 | 1.0005493 | 1133.516 | 954.46 | 1.442 / 1.513 / 2.184 |

Case A1 at fixed boron 560.53 ppm, nz = 28, one more radial level (script):

| r | Cells | k, rod in | k, rod out | Worth (pcm) | Nodal peaking, rod in / out |
|---|---|---|---|---|---|
| 2 | 24,752 | 1.0034233 | 1.0110672 | 753.44 | 2.800 / 5.182 |
| 4 | 99,008 | 1.0011436 | 1.0091989 | 797.28 | 2.843 / 5.290 |
| 8 | 396,032 | 1.0003398 | 1.0085466 | 813.45 | 2.862 / 5.331 |
| 16 | 1,584,128 | 1.0000916 | 1.0083509 | 819.02 | 2.871 / 5.348 |

Axial mesh, case A1, r = 2 (script):

| nz | dz (cm) | k minus k(nz = 228) (pcm) | Critical boron (ppm) | Rod worth (pcm) | Relative power of the lowest / highest fuel layer |
|---|---|---|---|---|---|
| 14 | 30.52 | +21.83 | 597.663 | 748.27 | 0.391 / 0.241 |
| 28 | 15.26 | +3.45 | 595.772 | 749.71 | 0.239 / 0.162 |
| 40 | 10.68 | +2.02 | 595.617 | 749.78 | 0.237 / 0.155 |
| 57 | 7.50 | -0.56 | 595.360 | 750.06 | 0.185 / 0.124 |
| 80 | 5.34 | +1.08 | 595.523 | 749.98 | 0.214 / 0.139 |
| 114 | 3.75 | -0.19 | 595.397 | 750.07 | 0.190 / 0.128 |
| 160 | 2.67 | +0.30 | 595.447 | 750.03 | 0.198 / 0.132 |
| 228 | 1.87 | 0 | 595.416 | 750.05 | 0.194 / 0.130 |

### 3.3 Observed convergence and Richardson estimate

Radial. The differences of k between successive meshes (A1, 560.53 ppm, nz = 28) are 227.97,
80.38 and 24.82 pcm: ratios 2.84 and 3.24, observed orders 1.50 and 1.70. The scheme is of
second order, but the cells (5.4, 2.7, 1.35, 0.68 cm) are only now becoming small against the
thermal diffusion length of the fuel (2.2 to 2.5 cm), so the ratio is still rising towards 4.
The extrapolated value is therefore given as a band, between the observed order and order 2,
from the three finest meshes:

| Quantity (A1) | From r = 2, 4, 8 | From r = 4, 8, 16 |
|---|---|---|
| k at 560.53 ppm, rod in, nz = 28 | 0.99990 to 1.00007 | 0.99998 to 1.00001 |
| Rod worth at 560.53 ppm (pcm) | 818.8 to 822.9 | 820.9 to 821.9 |
| Nodal peaking, rod in, nz = 28 | | 2.873 to 2.877 |

The second band lies inside the first. For B1 and C1 only r = 2, 4, 8 were run (nz = 57), with
ratios 2.08 and 2.20 for k, and the bands are wider:

| Case | Critical boron: band of the limit (ppm) | KOMODO | 1993 reference |
|---|---|---|---|
| A1 | 560.0 to 560.2 (from r = 16, with the axial correction below) | 560.53 | 567.7 |
| B1 | 1243.6 to 1249.7 | 1247.38 | 1254.6 |
| C1 | 1124.2 to 1129.8 | 1127.69 | 1135.3 |

The rod worth of B1 and C1 falls by 8.0 and 12.7 pcm from r = 4 to r = 8, hardly less than from
r = 2 to r = 4 (9.7 and 14.5 pcm): for these two the limit is not established. If the next
differences shrink by a factor between 2 and 4, it lies between 821 and 827 pcm (B1) and between
942 and 950 pcm (C1).

Axial. Meshes that are nearly conforming (nz = 57, 114, 228) differ by 0.4 and 0.2 pcm. The
others carry the error of the mixed cells at 30, 37.7 and 397.3 cm, about first order: +3.5,
+2.0, +1.1, +0.3 pcm for nz = 28, 40, 80, 160. The radial and axial errors add: k(nz = 28) minus
k(nz = 57) is 4.01, 4.13 and 4.17 pcm for r = 2, 4 and 8. The axial limit is taken 0.2 pcm
above nz = 228 (the last conforming difference once more), that is 3.65 pcm below nz = 28 and
0.75 pcm above nz = 57. The two thin end layers of the fuel are the weak point
of the axial mesh: against nz = 228 their power is 23 to 25 % too high with nz = 28, 4.5 % too
low with nz = 57 and 1.5 % too low with nz = 114.

Error of each mesh against the limit, case A1, nz = 57:

| r | Critical boron | k | Rod worth | Largest / rms assembly power (nz = 28, against the order-2 limit of r = 8 and 16) |
|---|---|---|---|---|
| 2 | +35 ppm | +340 pcm | -8.7 % | 24 % / 10 % |
| 4 | +12 ppm | +114 pcm | -3.0 % | 8.7 % / 3.7 % |
| 8 | +3.5 ppm | +34 pcm | -1.0 % | 2.8 % / 1.2 % |
| 16 (nz = 28 only) | +1 ppm | +10 pcm | -0.3 % | 0.7 % |

### 3.4 Against the references

| Case | Quantity | r = 4, nz = 57 | r = 8, nz = 57 | Limit | KOMODO | 1993 reference |
|---|---|---|---|---|---|---|
| A1 | critical boron (ppm) | 571.87 | 563.59 | 560.0 to 560.2 | 560.53 | 567.7 |
| A1 | rod worth (pcm) | 796.7 | 813.6 | 821 to 822 | | 822 |
| A1 | nodal peaking | 2.849 | 2.871 | 2.88 to 2.89 (the nz = 28 band plus the 0.009 between nz = 57 and nz = 28) | | about 2.856 |
| B1 | critical boron (ppm) | 1263.51 | 1253.14 | 1243.6 to 1249.7 | 1247.38 | 1254.6 |
| B1 | rod worth (pcm) | 837.3 | 829.3 | not established | | 831 |
| B1 | nodal peaking | 1.919 | 1.927 | | | about 1.930 |
| C1 | critical boron (ppm) | 1144.73 | 1133.52 | 1124.2 to 1129.8 | 1127.69 | 1135.3 |
| C1 | rod worth (pcm) | 967.2 | 954.5 | not established | | 958 |
| C1 | nodal peaking | 2.180 | 2.184 | | | 2.187 |

- The limit of the critical boron agrees with KOMODO's nodal solution: 0.3 to 0.6 ppm below it
  for A1, and KOMODO's value lies inside the band for B1 and C1.
- The 1993 reference solution is 7.2 to 7.6 ppm above KOMODO in all three cases and 7.5 to
  7.7 ppm above the limit found here for A1. The series computed here at 567.7 ppm with a
  vacuum boundary (1.0027014, 1.0004205, 0.9996157 for r = 2, 4, 8, nz = 57, script), reduced
  by the error of r = 8 estimated from r = 16 (33.1 to 35.9 pcm) and raised by the axial
  0.75 pcm, gives 0.99926 to 0.99929, 71 to 74 pcm subcritical. [K] is quoted as 0.999291; that
  value could not be checked (section 3.1). What is established is only that this model,
  extrapolated, and KOMODO agree with each other; both use KOMODO's transcription of the data.
  Whether the 7 ppm belong to the reference solution or to a difference between KOMODO's data
  and the specification cannot be decided without the specification. Note of 2026-12-31: with
  the specification read, KOMODO's nuclear data are excluded as the cause; the one difference
  that acts on these cases is worth +0.04 ppm (section 1.5).
- At r = 8 the rod worth is within 1.0 % of the reference (A1 -1.0 %, B1 -0.2 %, C1 -0.4 %) and
  the nodal peaking within 0.5 % (A1 +0.5 %, B1 -0.2 %, C1 -0.1 %). At r = 4: worth -3.1 %,
  +0.8 %, +1.0 %; peaking -0.2 %, -0.6 %, -0.3 %.
- The slow test `test_zero_power_cases_against_published_results` holds the r = 4, nz = 28
  values (572.296, 1263.745, 1144.989 ppm; 796.29, 837.03, 966.72 pcm; 2.839, 1.916, 2.177) and
  their distance to the references.

### 3.5 Power distribution

Relative assembly power of the critical initial state, r = 8, nz = 57; rows from the symmetry
row (KOMODO's north) southward, columns from the symmetry column outward (script).

A1 (quarter core):

```
 0.984  1.509  1.062  1.793  1.809  1.006  0.399  0.553
 1.509  1.838  1.650  1.905  1.417  0.557  0.565  0.440
 1.062  1.650  1.007  1.442  0.727  0.728  0.386
 1.793  1.905  1.442  1.436  1.018  0.953  0.553
 1.809  1.417  0.727  1.018  0.545  0.685
 1.006  0.557  0.728  0.953  0.685
 0.399  0.565  0.386  0.553
 0.553  0.440
```

B1 (quarter core):

```
 0.400  0.711  0.962  1.069  1.251  1.120  0.490  0.571
 0.711  0.812  0.871  1.110  1.237  1.182  0.912  0.518
 0.962  0.871  0.541  1.049  1.273  1.198  1.087
 1.069  1.110  1.049  1.201  1.228  1.240  0.812
 1.251  1.237  1.273  1.228  1.150  0.918
 1.120  1.182  1.198  1.240  0.918
 0.490  0.912  1.087  0.812
 0.571  0.518
```

C1 (east half of the half core, which is symmetric before the ejection; first column is the
core centre line):

```
 0.244  0.408  0.392  0.970  1.434  1.385  0.634  0.768
 0.408  0.525  0.641  1.086  1.400  1.442  1.155  0.684
 0.392  0.641  0.493  1.056  1.363  1.359  1.298
 0.970  1.086  1.056  1.130  1.060  1.192  0.882
 1.434  1.400  1.363  1.060  0.495  0.659
 1.385  1.442  1.359  1.192  0.659
 0.634  1.155  1.298  0.882
 0.768  0.684
```

Axial power on the benchmark's 16 fuel layers, bottom to top:

| Case | Relative power density |
|---|---|
| A1 | 0.188 0.271 0.420 0.681 0.993 1.243 1.418 1.506 1.501 1.404 1.222 0.964 0.647 0.399 0.243 0.124 |
| B1 | 0.141 0.246 0.400 0.666 0.984 1.242 1.422 1.514 1.512 1.416 1.232 0.972 0.652 0.400 0.242 0.118 |
| C1 | 0.146 0.249 0.401 0.667 0.985 1.242 1.422 1.513 1.511 1.415 1.231 0.971 0.651 0.400 0.242 0.119 |

With the rod out at the same boron the largest assembly power is 3.54 (A1, the central
assembly), 1.44 (B1) and 5.24 (C1, the assembly of the ejected rod), the nodal peaking 5.35,
2.19 and 7.95; the axial shape changes by 0.004 at most.

Mesh sensitivity of the map: r = 4 against r = 8 differs by 5.9 % at most (rms 2.6 %) for A1,
4.9 % (2.4 %) for B1 and 4.7 % (2.3 %) for C1; r = 8 against r = 16 (A1, nz = 28) by 2.1 % (rms
0.9 %). The largest differences are in the assemblies next to the reflector and in the rodded
centre, where the coarse mesh gives too much (periphery) or too little (centre) power.

No published map of the reference solution was found, so these maps have no outside
comparison. Section 3.6 is the independent one that could be made.

### 3.6 Comparison with GARNET's nodal solver

Case A1 at 567.7 ppm, vacuum boundary (the nodal grid offers only vacuum and reflective), with
the nodal expansion solver of `garnet/nem*.py` on 2 x 2 nodes per assembly and the benchmark's
18 layers (3978 nodes), cross sections from `layer_cross_sections()` (script):

| Solution | k | Peaking: assembly / axial / nodal |
|---|---|---|
| Nodal, 2 x 2 per assembly, 18 layers | 0.9993883 | 1.902 / 1.502 / 2.860 |
| Finite volumes, r = 2, 4, 8 (nz = 57), minus nodal | +331.3, +103.2, +22.7 pcm | nodal 2.803, 2.846, 2.866 |
| Assembly power, finite volumes minus nodal, largest / rms | 22.3 / 9.1 %, 7.0 / 2.9 %, 1.2 / 0.5 % | |
| Hybrid finite elements [K] (unconfirmed, section 3.1) | 0.999291 | |

The nodal solution is 9.7 pcm above the unconfirmed value of [K] and 10 to 12 pcm above the finite-volume limit of
section 3.4, and corresponds to a critical boron of about 561.2 ppm with the zero-flux boundary
(from k and the boron worth; not a separate run). Its axial shape agrees with the finite
volumes within 0.2 % except in the two end layers (0.207 and 0.134 against 0.194 and 0.126).
The finite-volume maps approach the nodal one as the mesh is refined, but from r = 8 to r = 16
(run at 560.53 ppm, nz = 28) they move by up to 2.1 %, beyond it: in the outermost assembly on
the axis 0.658, 0.581, 0.552, 0.543 for r = 2, 4, 8, 16 against 0.548 nodal, in the central one
0.905, 0.962, 0.985, 0.992 against 0.988. Either the nodal solution on 2 x 2 nodes has an error
of 1 to 2 % of its own there, or the finite volumes overshoot; this was not resolved. The nodal
run took 226 s to set up and 272 s to solve (388 iterations); it is not connected to the hooks
of section 4.

### 3.7 Full-power cases without feedback

At the uniform reference state (891.45 K, 579.75 K, 712.5 kg/m^3) the cases A2, B2 and C2 give
(script; r, nz: critical boron in ppm, worth of the ejected rod in pcm):

| Case | 2, 28 | 4, 28 | 4, 57 | 8, 28 | Reference with feedback |
|---|---|---|---|---|---|
| A2 | 1209.97, 72.98 | 1195.40, 80.08 | 1194.93, 81.31 | 1188.44, 83.69 | 1160.6, 90 |
| B2 | 1234.90, 69.37 | 1220.05, 66.19 | | 1212.89, 64.48 | 1189.4, 99 |
| C2 | 1209.97, 78.70 | 1195.40, 74.13 | | | 1160.6, 78 |

These are not comparable with the published values: the real state has an axial profile of
fuel temperature and coolant density. They are recorded so that a coupled run can be told from
its starting point. C2 has the critical boron of A2 to 1e-8 ppm, as it must (same core, half
against quarter model).

### 3.8 Feedback coefficients

Change of reactivity for a uniform change of one field at the critical state of each case
(r = 2, nz = 28; script). No published value of these coefficients was found; they are given
for the coupling tests.

| Case | Boron (pcm/ppm) | Fuel temperature (pcm/K; pcm/sqrt(K)) | Coolant density (pcm per kg/m^3) | Moderator temperature at constant density (pcm/K) | Moderator temperature along KOMODO's table at 15.5 MPa (pcm/K) |
|---|---|---|---|---|---|
| A1 | -9.68 | -3.23; -152.5 | +20.6 | -2.18 | -39.8 |
| B1 | -9.38 | -3.19; -150.8 | +19.9 | -3.07 | -39.3 |
| C1 | -9.36 | -3.19; -150.7 | +21.0 | -2.81 | -41.1 |
| A2, C2 | -9.80 | -2.67; -159.1 | +21.2 | -2.64 | -49.8 |
| B2 | -9.78 | -2.66; -159.0 | +21.2 | -2.68 | -49.8 |

On r = 4 the A2 values are -9.82, -2.67, +21.1 and -2.68: the coefficients hardly depend on
the mesh. The fast test `test_feedback_coefficients_have_the_expected_sign_and_size` holds them
within 15 to 20 % on the coarsest mesh and checks that the fuel-temperature effect follows the
square-root law.

## 4. Coupling hooks

| Hook | What it is |
|---|---|
| `FIELDS` | `fuel_temperature` (K, the Doppler temperature), `coolant_temperature` (K), `coolant_density` (kg/m^3), cell fields on the grid |
| `problem_at(inputs)` | `(materials, material_map)` for `EigenStepper`, at the model's `boron` and `bank_steps` |
| `eigen_stepper()` | the fixed-boron problem as an `EigenStepper` normalised to the case's power |
| `critical_boron_stepper()`, `critical_boron(inputs)` | `CriticalBoronStepper`, an `EigenStepper` whose `advance` searches the boron |
| `power_density(flux)` | W/cm^3 from `kappa Sigma_f . flux`, integrating to `power`: 693.75 MW for the quarter core at 100 %, twice that for the half core, 1e-6 of it at zero power |
| `layer_power`, `assembly_power`, `axial_power`, `peaking` | edits on the benchmark's 16 fuel layers or on given faces; the power of a mixed cell is placed in its heated part |
| `channel`, `channel_fraction`, `heated_bottom`, `heated_top` | channel number of each radial cell (-1 outside the fuel), part of each assembly inside the model (1, 1/2, 1/4), 30 cm and 397.3 cm |
| `thermal_problem()` | `garnet.th.ThermalProblem` of the 47 (quarter) or 86 (half) channels |
| `transient_stepper()` | `DiffusionTransientStepper` with the ejection and six delayed families |
| `build_neacrp_assembly()` | one assembly alone (section 2.5) |

### 4.1 Fields

A field is averaged over the radial cells of each assembly. A cell without a value (not finite,
or not positive) takes the value of the nearest cell of its column that has one, else the
reference value. With `ChannelMap.to_cells(..., fill=nan)` this gives the bottom reflector the
value of the lowest fuel cell, the top reflector that of the highest, and the radial reflector
the reference state. KOMODO's own rule (its thermal loop runs over all nodes: bottom reflector at
the inlet state, top reflector at the outlet state of its channel, radial reflector at the inlet
state) differs from this by 0.02 pcm for a full-power-like density profile (A2, r = 2, nz = 57,
script); filling everything outside the fuel with the inlet density by 0.006 pcm; filling with
the formula's reference density by 1.0 pcm. Giving the uniform reference fields explicitly
leaves k unchanged (test `test_reference_fields_leave_k_unchanged`).

### 4.2 Power edit and the channel map

`power_density` integrates to the case's power to 1e-12 and is zero outside the fuel columns
(test). Checked with the coupling's own map (script):
`ChannelMap.from_grid(model.grid, model.channel, problem.z_faces, z_offset=model.heated_bottom)`
has shape (47, 16). A plain overlap map hands a mixed cell's power to the thermal mesh by
length, the part below 30 cm or above 397.3 cm being left unmapped:

| nz | Mapped part of the power | Power of the lowest / highest thermal layer against `layer_power` |
|---|---|---|
| 57 | 0.99999 | 0.998 / 0.998 |
| 28 | 0.99963 | 0.947 / 0.955 |
| 40 | 0.99862 | 0.792 / 0.818 |

This is the second reason for nz = 57.

### 4.3 Thermal problem

`thermal_problem()` returns one channel per fuel assembly position, numbered as `channel`, on
the benchmark's 16 fuel layers (or `n_cells` equal cells, or given faces), z = 0 at the bottom
of the fuel. Number of rods, flow area and mass flow are scaled by `channel_fraction`.

| Number | Value | Origin |
|---|---|---|
| Pellet radius, gap, cladding, pin pitch | 4.1195, 0.068, 0.571, 12.655 mm | KOMODO `%THER` |
| Fuel rods per assembly | 264 | `%THER` |
| Mass flow per assembly, inlet temperature | 82.12102 kg/s, 559.15 K | `%THER` |
| Part of the power released in the coolant | 0.019 | `%THER` |
| Flow area | 264 (pitch^2 - pi d^2/4), d = 9.517 mm: 0.023499 m^2 per assembly | `mod_io.f90`; the 25 guide-tube cells carry no flow and no perimeter in this definition |
| Hydraulic diameter | d ((4/pi)(pitch/d)^2 - 1) | `mod_io.f90` |
| Gap conductance, Doppler weight | 1e4 W/(m^2 K), 0.7 | `mod_th.f90` |
| Fuel conductivity | 1.05 + 2150/(T - 73.15) W/(m K) | `mod_th.f90` |
| Cladding conductivity | 7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3 W/(m K) | `mod_th.f90` |
| Fuel heat capacity | 10412 kg/m^3 x (162.3 + 0.3038 T - 2.391e-4 T^2 + 6.404e-8 T^3) J/(kg K) | `mod_th.f90` |
| Cladding heat capacity | 6600 kg/m^3 x (252.54 + 0.11474 T) J/(kg K) | `mod_th.f90` |
| Pressure | 15.5 MPa | name of KOMODO's water table; section 1.4 |

The laws that `garnet/th/conformance.py` uses for its reference problem are the same. The test
`test_channel_layout_and_thermal_problem` asserts these values when `garnet.th` can be imported.

### 4.4 Critical-boron stepper

Secant search in boron, every eigenvalue solve started from the previous flux, the slope kept
from one search to the next; `boron`, its history and the slope are part of the checkpoint
(`StateCheckpointMixin`). The test compares the result with a bracketing root finder (`brentq`)
on the same model, checks the round trip through bytes and that a restored stepper repeats the
search. Three solves from KOMODO's boron on every mesh of section 3.2; four at full power.

### 4.5 Transient

`transient_stepper()` returns a `DiffusionTransientStepper` (subclass with the power edit) whose
problem function is `transient_problem_at(t, inputs)`: the rod of the ejected bank moves at the
card's speed from its start time, the fields come through `set_input`. `power` is the stepper's
fission-source power relative to t = 0; `power_density()` and `total_power` are the kappa-fission
edit in W/cm^3 and W, scaled so that t = 0 is the case's power. The two differ by 1e-5 at the
end of the runs below. Defaults: `step_solver="monolithic"`, `tol_step=1e-8`, initial steady
state at `tol_k=1e-10`, `tol_source=1e-8`.

Checks, all with frozen feedback (no thermal solver):

| Check | Expected | Measured |
|---|---|---|
| No rod motion, 0.2 s (test) | power stays 1 | drift 1.5e-7 with the default steady tolerances, 2.2e-8 with 1e-11 and 1e-9; 1.2e-6 with `tol_source=1e-6`, which is why the default is tighter |
| All nu-fission times (1 + eps) at t = 0+, 0.3 dollars (test) | the shape does not change, so the amplitude follows point kinetics with the adjoint-weighted generation time (2.54e-5 s) | 8e-6 at 0.05 s, 1e-6 later (BDF2, 2.5 ms); with 0.9 dollars 5e-5 to 1e-4 (script) |
| Ejection of A1 against point kinetics with the static reactivity of each rod position (test on r = 1, nz = 14; script on finer meshes) | the point model runs ahead: the static worth belongs to the flux shape of the ejected state, while the delayed neutrons are still born in the initial shape; near prompt criticality a few percent of reactivity are several times that in power | see the table below |
| Time step (slow test) | first order for backward Euler, second for BDF2 | r = 1, nz = 14, P(0.2 s): backward Euler 4.70511, 4.69739, 4.69359, 4.69170 for 5, 2.5, 1.25, 0.625 ms (ratios 2.03, 2.01); BDF2 4.68989, 4.68977, 4.68978, 4.68979 |
| Rollback (test) | save, two steps with the fuel 300 K hotter, restore, two steps: equal to the run without the detour | flux, power and power edit bit-equal; the detour's power is below 0.9 of the plain one |

Ejection of A1, frozen feedback, BDF2, 5 ms, each mesh at its own critical boron:

| Mesh | Static worth | Spatial power at 0.05, 0.1, 0.2, 0.3 s | Point kinetics / spatial | Part of the static reactivity with which the point model matches at 0.1 s; 0.3 s |
|---|---|---|---|---|
| r = 1, nz = 14 | 587.7 pcm, 0.773 dollars | 1.496, 3.650, 4.690, 5.394 | 1.084, 1.116, 1.118, 1.118 | 0.957; 0.974 |
| r = 2, nz = 28 | 749.7 pcm, 0.987 dollars | 1.761, 9.353, 40.34, 108.4 | 1.116, 1.147, 1.155, 1.159 | 0.975; 0.995 |
| r = 4, nz = 28 | 796.3 pcm, 1.048 dollars | 1.871, 13.68, 161.7, 1294 | 1.126, 1.153, 1.170, 1.185 | 0.979; 0.997 |

So the spatial solution behaves as a point reactor with 96 to 98 % of the static reactivity at
the end of the ejection, rising towards the static value afterwards, as expected; the time
integration itself is checked to 1e-5 by the second row of the checks.

Time step during the rod motion. On r = 2, nz = 28, P(0.1 s) is 9.766, 9.558, 9.458 with
backward Euler (5, 2.5, 1.25 ms; 4.3 % high at 5 ms, 1.0 % at 1.25 ms) and 9.3432, 9.3525,
9.3572 with BDF2 (0.2 % low at 5 ms). On nz = 14 the convergence during the motion is irregular:
the volume-weighted tip cell makes the reactivity a broken line in the rod position (rod
cusping), with kinks at the cell faces; the differential worth is jagged by about 30 % on
nz = 14 and nearly smooth on nz = 28.

## 5. Where the sources disagree, and the choices made

Note of 2026-12-31: the specification confirms the choices of items 6, 8, 11 and 13 and of
item 2 for a withdrawn rod; above a fully inserted rod it has a driver section that the model
does not have (section 1.5). For items 5 and 7 the specification prescribes nothing: neither
water properties nor a flow area.

1. Map rows against y sizes. KOMODO lists y sizes south to north and prints maps north row
   first; the model follows the map rows (mirrored in y). No effect on results.
2. Rodded top reflector. A rod at 228 steps ends 3.9 cm above the fuel and KOMODO rods every
   node above the tip; the model does the same, with the clipping of negative values in rodded
   columns only. From KOMODO's source; not confirmed by a public document.
3. Feedback cards. Their first values are unused when the thermal card is active (section 2.4).
4. Zero-power coolant density. KOMODO's table by linear interpolation (753.43 kg/m^3), not
   IF97 (753.61): +0.37 ppm. `inlet_density` overrides it.
5. Water properties above 600 K. KOMODO's table departs from IF97 in viscosity and Prandtl
   number, and in density in its last row (section 1.4). The model does not use these; a
   thermal solver that wants to reproduce KOMODO has to decide.
6. Pressure. Not on any card; 15.5 MPa from the table's name, confirmed by the IF97 comparison.
7. Flow area. KOMODO's definition per fuel pin excludes the guide-tube cells; the benchmark's
   own definition was not found.
8. Full-power bank positions. 5 assemblies at 100 steps and 44 at 200 (KOMODO) against 17 and
   32 (one published table); 406 pcm; KOMODO kept (section 1.4).
9. Reflector thermal state. Nearest valid cell of the column; equal to KOMODO's rule within
   0.02 pcm (section 4.1).
10. Half core and bank 8. Series C ejects bank 8, one position of bank 3; a half-core model of
    series A or B lets bank 8 follow bank 3.
11. Velocities. Unit not stated by KOMODO; cm/s assumed from the magnitude (2.8e7 and 4.4e5),
    which gives a generation time of 2.5e-5 s.
12. Mixed cells. Volume weighting of cross sections (transport cross section, not D), KOMODO's
    rule for the tip node, applied to every cell that a material plane or a rod tip cuts.
13. Boundary. Zero flux on the outer reflector surface as in KOMODO's inputs; a vacuum
    condition changes k by +1.5 pcm.
14. Power edit of a transient. Kappa-fission power scaled at t = 0, against the stepper's own
    fission-source power; they differ by 1e-5.
15. Peaking factors. The published ones are not defined in the documents read; `peaking()`
    gives three and the comparison uses the nodal one on the benchmark's layers.
16. KOMODO's critical borons of A2 and C2 differ by 0.02 ppm (1156.08, 1156.06) although the
    two are the same core; this model gives the same value for both.

## 6. Not found, not done, and observations on existing modules

- The benchmark report was not obtained; everything rests on KOMODO's transcription and the
  public statements of section 1.4. Note of 2026-12-31: obtained and compared, section 1.5.
  The thermal relations agree; a heat-transfer correlation, water properties and a flow area
  are not prescribed on the pages read.
- No published power map, axial shape or feedback coefficient was found. The refined reference
  solution of 1997 was not read.
- The coupled runs of section 9 are smoke runs of the hooks with the internal thermal solver,
  not results of the benchmark; no coupled result is asserted by a test.
- r = 16 was run for A1 at nz = 28 only (45 minutes per solve); the limits of B1 and C1 rest on
  r = 2, 4, 8, and the limit of their rod worth is not established.
- Transients were run for A1 only, to 0.3 s, on r = 1, 2 and 4. Series B and C and the half-core
  transient were not run.
- The nodal comparison is one case (A1). The nodal solver is not offered through the hooks.
- GPU: not run.
- The power edit of the transient stepper evaluates `transient_problem_at`; a problem function
  put in afterwards with `set_problem` changes the solution but not the cross sections of the
  edit. Note of 2026-12-28: corrected in the final sources of 2026-12-25; the edit now uses the
  function given to `set_problem` (see `four-solvers.md`, "Found on the way").
- Observation, `DiffusionEigenSolver.solve(adjoint=True)` (not changed): the adjoint needs 570
  to 790 outer iterations where the forward solve needs 45 to 70 (r = 2 and 4, nz = 28). On
  r = 4, nz = 28 it stops after 2 outer iterations with
  `failure_reason = "nonphysical fixed-source iterate"` (k = 0.643) at the default
  `tol_fixed_source`, also with `anderson_depth=0`; with `tol_fixed_source=1e-13` it converges
  (572 outers, 184,294 inner iterations, 248 s) to k = 1.0011435830 against the forward
  1.0011435813. The adjoint is used here only for the generation time of the point-kinetics
  checks.
  Note of 2026-12-28: the check that stops this solve (the reason "nonphysical fixed-source
  iterate", the test of the scalar flux behind it, and the option `tol_fixed_source`) belongs to
  this fork's solver; the upstream solver has none of them, so the stop is not a finding about
  upstream. Measured again on A1, r = 4, nz = 28: the solve stops after 2 outer iterations at
  k = 0.6434429841; the most negative scalar flux is -1.081e-13, in the thermal group, where
  -4.839e-14 is allowed (64 machine epsilons times the largest flux), in a column without
  fissile material. A reading of the cause, not a measurement: outside the fuel the thermal
  adjoint has no source and falls by many decades, and the inner solves' relative tolerance of
  1e-12 leaves errors larger than its true values there. The solver is not changed here. The
  forward k of that mesh is 1.0011435830 at `tol_k=1e-10`, `tol_source=1e-8` and 1.0011435069
  at the solver's default tolerances. The adjoint value above equals the first to every digit
  given, which suggests that the two values compared above differ by the tolerance of that
  forward solve (not recorded) and not by forward against adjoint. The many outer iterations
  are those of a power iteration without acceleration: Anderson acceleration is off for the
  adjoint.
- Observation, transient step solver (not changed): `step_solver="fixed-point"`, the default of
  `DiffusionTransientStepper`, does not converge within its 200 sweeps for A1 once the worth
  approaches the delayed fraction (5 ms, `tol_step` 1e-6 and 1e-7: stopped at 0.075 s and
  0.06 s). `transient_stepper()` therefore selects `"monolithic"`.

## 7. What the coupled runs should use

Mesh. nz = 57 (or a multiple): nearly conforming, 4 pcm better than nz = 28, and the power of
the end layers survives a plain overlap map. Radially r = 4 where cost decides and r = 8 where
the result depends on the rod worth:

| Mesh | Critical boron (A1) | Rod worth (A1 / B1 / C1 against the reference) | Worth minus beta (A1; reference 62 pcm) | Assembly power, largest error |
|---|---|---|---|---|
| r = 4, nz = 57 | +12 ppm | -3.1 % / +0.8 % / +1.0 % | 37 pcm | 9 % |
| r = 8, nz = 57 | +3.5 ppm | -1.0 % / -0.2 % / -0.4 % | 54 pcm | 3 % |

Case A1 is the delicate one: its worth (822 pcm) exceeds the delayed fraction (760 pcm) by
62 pcm only, so 1 % of worth is 13 % of that margin, and the power pulse grows roughly with the
square of the margin. On r = 4 the pulse of A1 must be expected far below the published one, on
r = 8 some 25 % below (estimate, not a run). B1 (margin 71 pcm; 77 on r = 4, 69 on r = 8) and C1
(198; 207, 195) are less sensitive. Every run has to start from the critical boron of its own
mesh, searched with the thermal solver in the loop; the published boron is not critical on any
of these meshes.

Tolerances. Eigenvalue solves inside the coupling iteration: `tol_k=1e-8`, `tol_source=1e-6`
(`EIGEN_KWARGS`), the last one at 1e-9 and 1e-7. Boron search: `tol_k=1e-7` on k (0.001 ppm).
Initial state of a transient: 1e-10 and 1e-8 (the default of `transient_stepper`). Transient:
BDF2, 5 ms while the power changes fast, `step_solver="monolithic"`, `tol_step=1e-8`
(`tol_step=1e-6` changes the power by 7e-8 and saves a quarter of the time). Backward Euler is
not worth its lower cost per step: section 4.5.

Cost, one thread, nearly idle machine (script; A1 unless noted):

| Mesh | Cells | Cold eigenvalue solve | Solve after a field change of 30 / 3 / 0.3 K, started from the last flux | Boron search | Transient: initial state; one 5 ms step, rod moving / at rest |
|---|---|---|---|---|---|
| r = 4, nz = 28 | 99,008 | 7.1 s (42 outers) | 4.6 / 5.2 / 2.8 s | 9.9 s (3 solves) | 9.7 s; 4.1 / 3.7 s |
| r = 4, nz = 28, A2 | 99,008 | 8.6 s (53) | 4.7 / 4.1 / 3.6 s | 12.8 s (4 solves) | 9.8 s; 3.3 / 2.0 s |
| r = 4, nz = 57 | 201,552 | 16.7 s (48) | 8.0 / 10.0 / 3.5 s | 24.0 s (3 solves) | 21.6 s; 8.9 / 7.8 s |
| r = 8, nz = 28 | 396,032 | 68.6 s (44) | - / 25.0 / 25.7 s | 106 s (3 solves) | 92 s; 34 s / - |
| r = 8, nz = 57, shared machine | 806,208 | 204 s (48) | - / 68 / 41 s | 262 s (3 solves) | 278 s; 95 s / not measured |

A 50 ms step costs 1.4 times a 5 ms step with the rod at rest (r = 2, nz = 28: 0.77 s against
0.55 s). The benchmark's 5 s with KOMODO's steps for the zero-power cases (5 ms to 1 s, then
50 ms: 280 steps) therefore costs about 20 minutes on r = 4, nz = 28, 40 minutes on r = 4,
nz = 57 and about 3 hours on r = 8, nz = 28, for one pass of the neutronics alone; a coupling
that repeats each window multiplies this. Parallel jobs on one machine slow each other by a
factor of up to 4 (memory bandwidth), which is how the mesh study saw 260 to 310 s for the
r = 8, nz = 28 solve that takes 69 s alone.

## 8. How the numbers were made

- Tests: the two commands at the top.
- Scripts (workspace folder `work/neacrp/scripts/`, records in `work/neacrp/results/`):
  `mesh_study.py CASE R NZ` (section 3.2), `fixed_boron.py` (fixed-boron and 567.7 ppm series),
  `nem_compare.py` (3.6), `feedback.py` (3.8), `water_check.py` and `water_check2.py` (1.4),
  `hfp_banks.py` (1.4), `reflector_rule.py` (4.1), `map_check.py` (4.2),
  `transient_check.py CASE R NZ` (4.5), `timing.py`, `step_cost.py`, `step_cost2.py` (7),
  `tables.py` (prints the tables from the records).
- Runs longer than 20 minutes: A1 on r = 16, nz = 28 (45 and 46 minutes, rod in and rod out),
  C1 on r = 8, nz = 57 (23 minutes for the first solve, 10 for the boron search, 22 for the
  rod-out solve), the adjoint of the r = 4 transient check together with its march (15 minutes
  in all).

## 9. Coupled smoke runs with the internal thermal solver

Run on 2026-12-25 by a second worker to find interface problems and costs, on the coarsest mesh
section 7 recommends (r = 4, nz = 57, 201,552 cells), four threads, with another job of four
threads beside it on the 16 cores. Scripts `work/neacrp/smoke_a2_steady.py REFINE NZ
[RELAXATION ANDERSON]` and `smoke_a1_transient.py REFINE NZ T_END`, records in
`work/neacrp/run/`. No test asserts any of these numbers.

Set-up, the same in both: `problem = model.thermal_problem()` (the 16 fuel layers),
`ChannelMap.from_grid(model.grid, model.channel, problem.z_faces, z_offset=model.heated_bottom)`
(47 channels x 16 cells), `InternalParticipant(problem)`, `fill = nan` for the three fields
(the model then fills every cell without a value as section 4.1 says), default host tolerances
(0.01 K, 0.001 K, 0.01 kg/m^3).

Case A2, `coupled_steady(model.critical_boron_stepper(), ...)`, constant relaxation 1:

| Quantity | Value |
|---|---|
| Converged, iterations | yes, 14 (residual of the fuel temperature 548, 221, 130, ... 0.05, 0.003 K: a factor of about 0.45 per iteration) |
| Critical boron | 1174.10 ppm (reference solution 1160.6 ppm: +13.5 ppm, the size of the r = 4 mesh error of section 3.3) |
| k at the accepted state | 1 + 7e-9 |
| Peak Doppler fuel temperature | 1145.5 K; power-weighted mean 921.4 K |
| Core outlet temperature | 597.13 K mixed (323.98 C), hottest channel 603.11 K |
| Energy balance | mapped power 693.740 MW of 693.750 MW (10.2 kW of mixed-cell slivers outside the heated length is unmapped); carried by the coolant: the mapped power to 3e-16 |
| Wall time | 253 s; neutronics 18.1 s per iteration on average (0.9 to 39 s; 40 eigenvalue solves in 14 boron searches, 6.3 s per solve), thermal 1.0 ms per solve |
| Wall superheat | none (largest cladding surface 0.5 K below saturation) |

On the coarse mesh r = 1, nz = 14 the same iteration takes 15 iterations, 11 with relaxation
0.7 and 9 with `anderson_depth=3`; the three results agree within 0.002 ppm.

Case A1: `coupled_steady` with the boron search converges in one iteration (zero power: every
field within 6e-4 K of the inlet state) at 572.24 ppm. That is 0.37 ppm above the 571.87 ppm of
section 3.2 because the thermal solver gives the IF97 inlet density, not KOMODO's table (section
1.4). Then `transient_stepper(time_scheme="bdf2")`, its inputs set to `channel_map.to_cells(
steady.response[name], nan)` before `initialize(0.005)`, the participant restored to the steady
state and `start_transient(time=0.0)`, and `coupled_transient(..., window=0.01,
scheme="implicit", neutronics_max_step=0.005)`:

- Null transient (ejection speed set to 0), 0.1 s: the mapped power stays at 693.742 W within
  1.8e-8 (fission-source power 1 - 1.8e-8). One pass per window, 1.6 s per window.
- Ejection, 0.3 s: P/P0 = 1.0077, 1.4110, 3.9812, 13.759 (end of the rod motion), 54.27, 163.9,
  469.1, 1324.1 at 0.01, 0.04, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3 s. At 0.3 s the power is
  0.92 MW, 0.13 % of the rated quarter-core power; the fuel has warmed by 0.04 K, so the feedback
  plays no part yet and every implicit window was accepted after its first pass. Frozen
  feedback on r = 4, nz = 28 gave 1294 at 0.3 s (section 4.5). Wall time 491 s for 30 windows:
  21 s per window while the rod moves, 13.5 s afterwards (two 5 ms steps), thermal 2 ms per
  window; the initial steady state of the transient stepper 29 s.

What a coupled test needs to know, learned from these runs:

1. The host hands the neutronics `fill` for the cells without a channel; with this model `nan`
   is the right value for all three fields (the model's nearest-cell rule and reference state
   take over). A number would give the radial and axial reflector that value instead.
2. The transient stepper must receive the coupled steady fields through `set_input` before
   `initialize()`, which makes the critical initial state from them; the host does not do this.
   The thermal participant needs `start_transient(time=0.0)` to share the neutronics clock.
3. A null transient is made by setting `model.ejection["speed"] = 0.0` before
   `transient_stepper()`; the model has no argument for it.
4. The window test of the implicit scheme does not engage before the power reaches a few percent:
   the first 0.3 s of A1 say nothing about the implicit iteration. The pulse of A1 (0.56 s in the
   reference solution) is where it will.

## 10. What supports each headline number

Checked by a second worker on 2026-12-25. "Test": asserted by the named test, which passes.
"Re-run": the script was run again and gave the recorded value (to 1e-14). "Record": a JSON
record of a script exists in `work/neacrp/results/`, not re-run. "Nothing": no record found.

| Number | Support |
|---|---|
| Data file | Re-run: the parser regenerates it byte for byte; the 19 downloads match their SHA256SUMS (written at download time: this shows only that the files did not change since, not that they are KOMODO's) |
| Critical boron, worth and nodal peaking of A1, B1, C1 on r = 4, nz = 28 (section 3.4, last bullet) | Test `test_zero_power_cases_against_published_results` |
| k of A1 at 560.53 ppm on r = 1, 2, 4 (nz = 28) and the axial differences | Test `test_mesh_convergence_of_k` |
| Mesh-study table, section 3.2 | Record for every row; re-run for A1 r = 2 nz = 28, B1 r = 2 nz = 57 and C2 r = 2 nz = 28 |
| r = 16 rows, Richardson bands and the limits 560.0 to 560.2, 1243.6 to 1249.7, 1124.2 to 1129.8 ppm | Record (fixed-boron runs) and `tables.py`; the limits are extrapolations |
| Error of each mesh (+35, +12, +3.5 ppm; -8.7, -3.0, -1.0 %) | Derived from the records above; not a test |
| Comparison with [N] and [S] | The published values are in local copies; the comparison on r = 4, nz = 28 is a test, on r = 8 a record |
| Agreement with [K] within 3 pcm | Nothing: [K] could not be checked (section 3.1) |
| Nodal comparison, section 3.6 | Record (`nem_A1_567.7_s1.json`), not re-run |
| Full-power cases without feedback, section 3.7 | Record; C2 r = 2 nz = 28 re-run |
| Feedback coefficients, section 3.8 | Record; A2 r = 2 nz = 28 re-run; the coarse-mesh values within 15 to 20 % by test |
| Bank positions of the full-power cases (406 pcm) | Record `hfp_banks.json`, re-run |
| Map check, section 4.2 | Record `map_check.json`, re-run |
| 40 materials, single assembly k = 0.94398 and 446.46 ppm | Re-run (`work/neacrp/check_small.py`) |
| Null transient drift 1.5e-7 and 2.2e-8 (frozen feedback) | Test `test_transient_without_rod_motion_stays_at_power` (bounds 5e-7 and 5e-8) |
| Point-kinetics checks, time-step convergence on r = 1, nz = 14 | Tests `test_uniform_production_step_follows_point_kinetics`, `test_rod_ejection_against_point_kinetics_on_the_coarse_mesh`, `test_transient_converges_with_the_time_step` |
| Ejection table on r = 2 and r = 4 (section 4.5), BE/BDF2 numbers on r = 2 | Record (`transient_A1_r*.json`), not re-run |
| Costs, section 7 | Records (`timing_*.json`, `step_cost*.json`); the r = 8, nz = 57 row was measured while the machine was shared |
| The 1997 refined value 561.2 ppm | Nothing: a search-engine summary, not read |
| Coupled smoke runs, section 9 | Records in `work/neacrp/run/`; no test |
