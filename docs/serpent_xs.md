# Serpent 2 fixed-state group constants

`garnet.serpent_xs` reads the group constants that Serpent 2 writes to
`*_res.m` and turns one homogenized universe into a diffusion `Material`.
The file is parsed as literal data: no MATLAB/Octave code is executed and no
additional package is needed. The reader covers a single fixed state (no
branch interpolation, depletion history or B1 correction) and also exposes
the native assembly discontinuity factor (ADF) tallies of each record.

```python
from garnet import DiffusionEigenSolver, Grid
from garnet import read_serpent_results, read_serpent_xs

record = read_serpent_xs("assembly_res.m", universe="0")
material = record.to_diffusion_material(diffusion="cmm")
result = DiffusionEigenSolver(Grid((1, 1, 1), (1.0, 1.0, 1.0)), material,
                              bc="reflective", device="cpu").solve(
    tol_k=1e-11, tol_source=1e-10, max_outer=2000)
```

A reflective single cell is a zero-leakage, spatially uniform multigroup
balance: its eigenvalue is k∞ of the imported constants, independent of the
cell size and of the diffusion coefficients. Comparing it with Serpent needs a
zero-leakage reference (`TOT_LEAKRATE` = 0, no B1 correction).

## Supported output

Serpent 2 `*_res.m` files with group-constant generation (`set gcu`) and,
optionally, ADF output (`set adf`). Each `if (exist('idx', 'var')) ... end;`
counter block starts one record (one universe). Assignments of the form
`NAME (idx, [1: n]) = [ ... ];` or `NAME (idx, 1) = ...;` are read; numbers may
use `E` or `D` exponents, `Inf`/`NaN`, commas and `%` comments, and strings may
contain doubled quotes.

| Group | Fields |
| --- | --- |
| Required | `VERSION`, `GC_UNIVERSE_NAME`, `MACRO_NG`, `MACRO_E`, `INF_TOT`, `INF_ABS`, `INF_RABSXS`, `INF_NSF`, `INF_FLX`, `INF_S0`, `INF_SP0` |
| Required if fissile | `INF_CHIT` |
| Optional XS | `CMM_DIFFCOEF`, `INF_DIFFCOEF`, `TRC_DIFFCOEF`, `INF_FISS` with `INF_KAPPA` (both or neither) |
| Optional references | `IMP_KEFF`, `ANA_KEFF`, `INF_KINF`, `TOT_LEAKRATE` |
| Optional micro-group grid | `MICRO_NG` with `MICRO_E` (both or neither) |
| Optional ADF | `DF_N_SURF`, `DF_VOLUME`, `DF_SURF_AREA`, `DF_HET_VOL_FLUX`, `DF_HOM_VOL_FLUX`, `DF_HET_SURF_FLUX`, `DF_HOM_SURF_FLUX`, `DF_SURF_DF`, `DF_SURF_IN_CURR`, `DF_SURF_OUT_CURR`, `DF_SURF_NET_CURR` |

Validation is in two stages. When the file is read, every record's layout is
checked: the required fields, `MACRO_NG`, `MACRO_E` (`G+1` finite,
nonnegative, strictly descending boundaries), the surface count, and the
lengths of the statistical fields (`G`, `G²` or `n_surfaces × G` mean/error
pairs). A record's values are checked when it is used, and only for the fields
that use needs. `to_diffusion_material` checks the cross-section fields and
the selected diffusion coefficient: means and relative errors finite, errors
nonnegative, means nonnegative except `INF_RABSXS`, `INF_TOT` and the
diffusion coefficient positive, `INF_CHIT` summing to one within `1e-5`
(unless the region is non-fissile and the spectrum is all zero), `INF_FLX`
with a positive sum. `adf_estimate` checks the requested ADF field and the
volume and face areas; `DF_SURF_NET_CURR` may be negative. So a universe with
bad values, such as a reflector's negative `CMM_DIFFCOEF`, does not make the
file or its other universes unreadable; it is refused, with the record and
field named, when it is converted. When Serpent's out-scattering sums
`INF_SCATT0` / `INF_SCATTP0` are present, they must equal the row sums of
`INF_S0` / `INF_SP0`. That confirms the `[from, to]` layout; a file laid out
the other way is refused rather than silently transposed. An expression or unsupported indexing in a
recognized field is an error, as are a declared length that differs from the
data and a duplicate assignment within a record. Other fields are kept in
`record.fields` when they read cleanly. An unrecognized field with an
expression, a duplicate assignment or a length mismatch is ignored, not an
error. A full Serpent output, including the higher scattering moments
`INF_S1`… and `INF_SP1`…, therefore reads without change.

## Records and statistics

`read_serpent_results(path)` returns every record, with zero-based
`record_index` in file order. `read_serpent_xs(path, universe=None,
record_index=None, burn_step=None)` returns exactly one record; a selection
that matches zero or several records raises an error listing the available
`(record_index, universe)` pairs, with the burn step when the file has one. A
depletion `_res.m` repeats every universe once per step. Each record exposes
`burn_step`, `burnup` (MWd/kgU) and `burn_days` from `BURN_STEP`, `BURNUP`
and `BURN_DAYS`, or `None` when the file has no depletion output. Each record keeps the source path and its
SHA-256, the Serpent version, the universe name, `n_groups`, the raw fields and
`energy_bounds_mev` (descending, MeV, Serpent's upper `1e37` sentinel included).
`micro_energy_bounds_mev` and `n_micro_groups` return the printed micro-group
grid, or `None` when it is absent. Group structures are never rebinned.

`record.estimate(name)` splits a statistical field into `mean`,
`relative_error` and `absolute_error = |mean| × relative_error`. Serpent prints
relative standard errors (not percentages); a printed zero error does not mean
an exact value. No covariance or propagated uncertainty is inferred, and
returned arrays are copies. Only the recognized fields decode this way. The
rest of Serpent's output stays in `record.fields` as printed, as interleaved
mean and relative-error pairs (`raw[::2]`, `raw[1::2]`). That includes the
kinetics data (`INF_INVV`, `INF_CHID`, beta and lambda), the higher scattering
moments and the pin powers.

## Mapping to `Material`

`to_diffusion_material(diffusion="cmm")` uses the production balance:

| `Material` field | Serpent field | Note |
| --- | --- | --- |
| `diffusion` | `CMM_DIFFCOEF` (default), `INF_DIFFCOEF` or `TRC_DIFFCOEF` | cm; see below |
| `sigma_a` | `INF_RABSXS` | reduced absorption: absorption minus (n,xn) multiplication, cm⁻¹ |
| `sigma_s` | `INF_SP0` | scattering production matrix, row = source group, column = destination group, cm⁻¹ |
| `nu_sigma_f` | `INF_NSF` | cm⁻¹ |
| `chi` | `INF_CHIT` | total fission spectrum, renormalized to sum to one |
| `total` | `INF_TOT` | cm⁻¹ |
| `kappa_fission` | `INF_FISS × INF_KAPPA` | MeV/cm, only when both fields are present |

The diffusion coefficient is chosen explicitly and never falls back to
another field: `"cmm"` (default; cumulative migration method coefficient,
suited to whole-assembly infinite-lattice constants), `"inf"` (Serpent's
infinite-spectrum out-scattering approximation) or `"trc"` (Serpent's
transport-corrected coefficient, printed when the Serpent input supplies
transport-correction data). A missing requested field is an error. A
coefficient suited to a whole lattice is not automatically suited to a pin or
reflector subregion.

Reduced absorption with production scattering keeps the (n,xn) neutron gain.
Physical absorption (`INF_ABS`) and collision scattering (`INF_S0`) stay
available in the record, but using them instead drops that gain and lowers
k∞. `sigma_a` is therefore not a physical absorption tally. `record.balance_diagnostics()` reports the per-group residuals of the
collision balance (`INF_TOT − INF_ABS − ΣINF_S0`), of the production balance
(`INF_TOT − INF_RABSXS − ΣINF_SP0`) and of the multiplication term, without
modifying the data. When the production balance closes, `INF_RABSXS` equals
what `garnet.net_absorption` computes from `INF_TOT` and `INF_SP0`.

`INF_RABSXS` can be negative where the (n,xn) gain exceeds absorption, as in
beryllium or heavy water. `to_diffusion_material` keeps the signed value as
`sigma_a`, which `Material` accepts while the removal (`sigma_a` plus
out-scattering) stays positive in every group. It neither clamps it nor
substitutes another field. A record whose removal would not be positive is
refused, with the record named.

Non-fissile regions (all `INF_NSF` zero) may omit `INF_CHIT` or print it as
zeros; an absent or zero spectrum becomes the placeholder `[1, 0, …]`, which
carries no fission source. `kappa_fission` supports normalized power shapes
(it is zero where `INF_FISS` is zero); its uncertainty is not propagated. It is
in MeV/cm by default. `to_diffusion_material(energy_unit="J")` gives J/cm, the
unit `garnet.femffusion` uses. Use one unit for every material of a model;
otherwise the power shape tilts.

**Diffusion only.** The `Material` carries `total=INF_TOT` (the true total)
with P0 scattering only and no transport correction, and its name says
"diffusion only". Given to an SP_N or S_N solver, it would run uncorrected
isotropic transport.

## ADF tallies

`record.adf_estimate(name)` returns the native ADF estimates without rescaling
or reordering. Surface fields have shape `(n_surfaces, G)` (face-major, group
innermost, as printed); volume fields have shape `(G,)`. `n_surfaces` comes
from `DF_N_SURF`; four- and six-face records are tested. Six faces are
ambiguous: they can be a hexagonal prism's six sides or a cuboid's x−, x+, y−,
y+, z−, z+, and Serpent prints no surface type. `record.adf_surface` and
`record.adf_symmetry` keep the surface name (`DF_SURFACE`) and the symmetry
option (`DF_SYM`) Serpent prints; the face map is yours.

- Faces stay in the order in which Serpent prints them for the ADF surface
  type. The reader assigns no compass or axis labels: map faces to the
  receiving model's sides explicitly, using the Serpent ADF documentation for
  the surface type.
- `DF_HET_SURF_FLUX` and `DF_HOM_SURF_FLUX` are surface-averaged fluxes.
  `DF_SURF_IN_CURR`, `DF_SURF_OUT_CURR` and `DF_SURF_NET_CURR` are
  surface-integrated currents; divide by `DF_SURF_AREA` for a current density.
  The net current is inward minus outward (Serpent 2.2.2) and may be negative.
- `DF_SURF_DF` is Serpent's heterogeneous-to-homogeneous surface-flux ratio.
  `DF_VOLUME` and `DF_SURF_AREA` are checked to be positive.

The reader does not apply these factors in a solver or qualify them for a
different homogeneous reference. GARNET's Cartesian ADF interface
(`assembly_face_factors`) takes per-side factors in x−/x+/y−/y+/z−/z+ order;
build that array from the Serpent faces with an explicit face map.

## Limits

- One fixed state per record: no interpolation in temperature, density or
  burnup, no depletion history and no B1 leakage correction.
- Infinite-lattice constants only (`INF_` fields and the CMM/TRC diffusion
  coefficients); `B1_` fields are not read. The conversion has been checked for
  diffusion eigenvalue problems, not qualified for SPN/SN, transients or
  thermal feedback.
- Higher scattering moments, kinetics parameters and micro-depletion output are
  not interpreted: they stay raw in `record.fields`.
- One state per record: a depletion file is read step by step (`burn_step=`),
  with no interpolation between steps; coefficient and branch files (`.coe`)
  are not read.

## Verification

`tests/verification/test_serpent_xs.py`, `test_serpent_xs_contract.py` and
`test_serpent_adf_reader.py` use synthetic records only. They cover the literal
grammar (comments, escaped strings, `D` exponents, declared lengths, rejected
expressions that are never executed), record selection (by depletion step
too), layout checks on reading and value checks on use (one bad universe
leaves the others usable), the scattering orientation against `INF_SCATT0`,
the field mapping, non-fissile and power fields, signed reduced absorption
(k∞ against Serpent's production balance), micro-group and ADF fields, and an independent dense eigenvalue
check of the reflective one-cell solve within `1e-8`. Two optional ADF checks
read a local Serpent result named by `GARNET_SERPENT_ADF_CORE_PROBE` or
`GARNET_SERPENT_ADF_INVALID_CORE_PROBE` and skip otherwise.

See Serpent's documentation on [group constant generation](https://serpent.vtt.fi/docs/user_guide/gc_generation.html)
and its [output parameters](https://serpent.vtt.fi/mediawiki/index.php/Output_parameters)
for the definitions of each field.
