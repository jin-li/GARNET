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

## Fork extensions

The sections above describe the reader shared with upstream GARNET. This fork
adds the following; none of it is selected by `to_diffusion_material`.

### Signed higher scattering moments

`read_serpent_moment_results(path, required_orders=(0, 1, 2, 3))` and
`read_serpent_moment_xs(path, universe=, record_index=, burn_step=)` return
`SerpentMomentRecord` objects with the same selection contract as
`read_serpent_xs`. The required orders, and any other printed `INF_S1`…`INF_S7`
/ `INF_SP1`…`INF_SP7`, must hold `G²` finite signed mean/reported-error pairs;
this is checked when the file is read, with the other layout checks. The scalar
values are checked when the record is used, as for the scalar reader.
`record.to_moment_material(orientation=...)` builds the native moment material:
its loss is the total minus production scattering, and reduced absorption is
kept for provenance and balance diagnostics.

### Explicit native energy aggregation

`garnet.moment_energy_homogenization.collapse_native_energy_coefficients`
creates a derived `MomentMaterial` from native **mean arrays**, an explicitly
supplied volume-integrated scalar flux, energy boundaries, and a contiguous
partition of the original groups. It keeps every spatial region separate.
This is an optional transformation; the raw reader still rejects a zero total
cross section and does not fill missing fine-group estimates.

For aggregate group `I`, the supplied fluxes give
`Phi_I = sum(Phi_g for g in I)` and
`Sigma_I = sum(Phi_g * Sigma_g for g in I) / Phi_I`.
For a from-major scattering matrix, sum the flux-weighted numerator over both
incoming groups in `I` and outgoing groups in `J`, then divide by `Phi_I`.
Apply this separately to every `S_l` and `SP_l`. Sum outgoing `CHIT`
probabilities without renormalization. Pool the power coefficient directly
from `Phi * FISS * KAPPA`; `KAPPA` itself needs fission-rate weights.

```python
from garnet.moment_energy_homogenization import collapse_native_energy_coefficients

# Example: 23 descending energy groups, merging only the two lowest bins.
partition = tuple((g,) for g in range(21)) + ((21, 22),)
material = collapse_native_energy_coefficients(
    fields, integrated_flux, energy_bounds_mev, partition,
    source_provenance={"raw_results_sha256": source_hash},
)
```

`fields` must contain `INF_TOT`, `INF_NSF`, `INF_FISS`, `INF_KAPPA`,
`INF_RABSXS`, `INF_CHIT`, and matching `INF_S0`/`INF_SP0` through consecutive
order `L <= 7`; `INF_ABS` is optional. Matrices have incoming groups on rows.
All values must be finite; physical means are nonnegative, while reduced
absorption and higher scattering moments retain their signs. Every aggregate
must have positive flux and total XS. A fine group with zero flux and zero
total can contribute zero observed numerator to a supported aggregate; this
does not recover or qualify its missing fine-group cross section. No volume
factor is applied again to the supplied integrated flux.

The result has immutable arrays and provenance, with empty `reported_errors`:
aggregate covariance and errors are unknown. Original group errors are never
assigned to the derived means. The direct power coefficient remains defined
when fission is zero; the optional effective raw `INF_KAPPA` vector is omitted
unless division by the aggregated `INF_FISS` is supported in every group.
The method preserves scalar-reference reaction and loss numerators. Serpent's
higher-moment estimator limitations remain; this algebra does not establish
angular-moment-rate preservation or deterministic transport accuracy. See the
[formal Serpent definitions](https://serpent.vtt.fi/docs/user_guide/gc_generation.html).

### Point-reactor validation

The [example runner](https://github.com/jin-li/GARNET/blob/main/examples/serpent-xs/point-reactor/README.md) compares
each reflective GARNET solve with an independent dense balance:

```text
M = diag(RABSXS + row_sum(SP0)) - transpose(SP0)
q = solve(M, CHIT)
k = NSF · q
flux = q / sum(q)
```

It then compares k with `IMP_KEFF` and the sum-normalized group-integrated
spectrum with `INF_FLX`. This normalization is not flux per unit energy or
lethargy. The runner requires zero `TOT_LEAKRATE` and records B1 metadata.
`ANA_KEFF` (total component) and `INF_KINF` are informational references:
they need not equal the eigenvalue of the rounded imported production balance.

Acceptance requires convergence, dense k and spectrum errors ≤ `1e-8`, a
relative balance residual ≤ `1e-8`, Serpent k error ≤
`max(1e-5, 3 * IMP_KEFF absolute_error)`, spectrum maximum absolute error ≤
`1e-4`, and spectrum relative L2 error ≤ `5e-4`. Reported sigma units use
reference-only uncertainty. Normalized flux errors are deterministic checks;
the raw group uncertainties are retained without pretending to know their
correlations.

CPU solves precede GPU validation. `--device gpu --require-rocm` requires
actual HIP CuPy arrays and checks fusion disabled, then enabled. Unavailable
GPUs and failed checks produce reports and a nonzero exit status. JSON contains
source hashes, software versions, solver settings and individual checks; CSV
contains energy boundaries and normalized spectra. Solve timings are diagnostic,
not warmed performance benchmarks.

### Related fork interfaces

Separate explicit interfaces now retain native ADF surface estimates and signed
higher scattering moments. The experimental native-moment CPU/GPU adapters
require their own orientation, boundary and residual checks; they are not
selected automatically by `to_diffusion_material`. See the
[Serpent and mesh workflow](user/serpent-mesh.md) and
[methodology](methodology/data-verification.md).

Static kinetics import, raw regional inputs and matching adjoint projections
are described in [Static kinetics parameters](kinetics_parameters.md).
Importing global effective quantities is distinct from supplying the regional
production needed for a deterministic projection. ADF reconstruction and
reflector treatment are described in the [NEM workflow](user/nem-kinetics.md).
