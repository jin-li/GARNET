# Check log, October–November 2026

Dated records of full-suite runs and feature checks, moved out of
[docs/verification_validation.md](../verification_validation.md) on 2026-12-07 so
that document stays a feature-to-evidence map. Newest first, as they were
written; numbers are as recorded at the time.

## Core-solver code audit

On 28–29 October 2026 a code audit of the features with benchmark V&V
(diffusion, SPN/SDPN, Krylov solvers, kinetics, quasi-static acceleration,
thermal coupling, SPH and readers, the `Model` API and non-Cartesian meshes)
fixed 4 critical and 13 high-severity defects plus many smaller ones. The
[audit note](code_audit_2026-10-28.md) lists each finding and fix, the
results that moved, and the open items: SPH D-scaling normalization (O5,
resolved by the [SPH audit](sph_audit_2026-11-13.md) of 13 November 2026),
and the GMRES solve of non-symmetric SDPN blocks on very large meshes (O14,
shelved because it does not reach realistic problems). Resolved since:
automatic BDF order selection, which under-used orders 3–5 at loose tolerance
(O15), the
SDP1, SDPN and S_N transient steps, which could accept slow steps
unconverged (O13), the BDF3–6
fixed-step order cap, removable for BDF3 and BDF4 with `bdf_startup="graded"` (O1), the SPN/SDPN V&V report
against Carreño et al. (2024), Brantley–Larsen and C5G7
([report](../../vv/validation/carreno2024-sdpn/carreno2024-sdpn.pdf), O10), the diffusion transient step, which could accept slow
steps unsolved (O12), the GH200 IQS guard settings, re-checked and kept (O3), the GPU-only paths,
now executed on a GH200 together with the full suite (O4), the Brantley–Larsen SP3 offset (O8, mesh error), the LRA adaptive
temperature predictor (O2; no result moved), the unit-mixed adaptive BDF
error norm (O11; blockwise is now the default), exact HP-MR assembly pin fractions (O6), the transient SDPN
inner-solver default (O7, BiCGStab kept on measurement; `linear_solver`
added) and the external-file tests, which now find a FEMFFUSION checkout and
run (O9). The 17 new
regression modules (231 cases, about 26 s on CPU) and the extended existing
modules are mapped to their features in the tables below.

The fixes were verified with targeted test runs. The last full regular-suite
CPU run, made after the first batch of fixes, gave **1039 passed, 26 skipped,
6 xfailed**; those six expected failures have since been resolved.

On 2026-10-30, after the O12 fix, the regular CPU suite gave **1258 passed,
24 skipped** on merlin7 `cn000`, plus one failure in a test that relied on
unsolved steps; that test was then given a tight steady state and its module
passes. After O10 and the Marshak vacuum default, the same suite gave **1275 passed, 24 skipped**; the new
slow Brantley–Larsen and C5G7 tests pass when selected with `-m slow`. One test,
`test_cross_example_import_works_from_documented_entry_point`, fails
intermittently there: it allows 10 s for an example's cold `--help`, which
takes 8–11 s on that shared node. The full suite including slow tests gave
**1283 passed, 4 skipped, 0 failed** on a GH200
([record](../../vv/studies/gpu-paths-gh200)). On 2026-11-02, after O13,
O1 and O15, the regular CPU suite on `cn000` gave **1297 passed, 24 skipped**,
with that example test again over its 10 s (about 9 s before and after the
changes).
The full-suite records in the sections below predate the audit.

Recorded values moved by the fixes:

| Quantity | Change |
|---|---|
| VVER-440 `k` vs FEMFFUSION | about −420 pcm and not converging → −111/−92/−37/−14 pcm at refine 1/2/4/8 (corrected map placement) |
| Brantley–Larsen SP3 `k`, 80×80 mesh | 0.799648 → 0.800178, now +114 pcm from the paper on this mesh (coupled Marshak vacuum; this is mesh error, since the result extrapolates to the paper — see audit item O8) |
| BIBLIS and C5G7 SP3 `k` | BIBLIS +0.3 pcm; C5G7 unchanged |
| HP-MR drum worth, 2-D / 3-D | 2642 → 2649 pcm / 2652 → 2658 pcm (exact absorber areas) |
| HP-MR drum worth, unstructured mesh | 2462 → 2653 pcm, matching structured triangles (non-orthogonal correction) |
| HP-MR locally refined mesh `k` error | about −10 pcm → +3 to +10 pcm |
| HP-MR drum ramp, IQS maximum power error | 1.52% → 0.46% (predictor–corrector IQS) |
| Adaptive LRA-2D BDF2 P(3 s) | −3.6e-5 relative; TWIGL and fixed-step LRA bit-identical |
| Adaptive LRA-2D (refine 1), BDF2 rtol 1e-3 | blockwise error norm: 453 → 539 steps, peak power error −1.23e-2 → −5.7e-3, P(3 s) unchanged (O11) |
| HP-MR periodic assembly S_N `k∞` | 1.24523 → 1.20632 at refine 4, 1.18232 → 1.18414 at refine 8 (exact pin fractions, O6) |
| SP5/SP7/SDP2/SDP3 `k` with vacuum faces | coupled Marshak vacuum now the default: Brantley–Larsen +53 pcm, BIBLIS +0.9 pcm (per-moment Robin kept as `marshak_vacuum=False`) |
| Pin-resolved C5G7 `k` (exact pin areas now the default) | against the old 16 × 16 sampling: −226 pcm at 4 cells per pin, +22 pcm at 8; homogenized C5G7 unchanged |

Three test limits changed: VVER-440 from 600 to 250 pcm, TWIGL model-API
power samples from `0.02` to `0.005`, and the SPH leaky-colorset ratio from
0.25 to 0.3. The last was loosened because the Marshak SP3 reference keeps a
boundary-layer leakage that the coarse diffusion face cannot represent: the
homogenized error rose from 155 to 231 pcm and the SPH error from 18 to
65 pcm (ratio 0.28). That test was replaced after the SPH audit: the ratio
measured a compensating error of the old `D / mu` convention, and no
normalized SPH reproduces `k` on a vacuum-bounded colorset.

## Physical-state adaptive exponential check

The [eighth checkpoint](../../vv/studies/exponential-second-order/CHUNK8.md)
adds FTM2 `precursor_production` controls (PARCS-style quadratic and linear
physical production). Five new scalar coefficient tests use 90-digit
references and 26 solver tests use exact products, Radau and matrix-exponential
references; default FTM2 trajectories are bitwise unchanged. A 199-run
assessment over nine cases finds no error/work benefit: all production
models accept the same steps, while final precursor errors move by regime and
stay at least 50x inside the 0.1% budget. Setup reuse was closed by
measurement (below 1% of CPU march time). With FTM `output_rtol` also tuned,
FTM2 ties tuned BDF on the TWIGL ramp; BDF stays cheaper on the step. The
default CPU suite records 951 passed, 26 skipped and one example-import
timeout under concurrent load, which passes on retest. Merged with
`audit-fixes`, FTM2 results are bitwise unchanged and the suite records 1240
passed, 26 skipped and the same import timeout; the tri noise tests now state
their reflective boundary explicitly, as audit fix H9 requires.

The [seventh checkpoint](../../vv/studies/exponential-second-order/CHUNK7.md)
assesses TWIGL step/ramp on 20×20 and 40×40 meshes, with independent sparse
physical-generator references and a finer spatial check. **118 targeted
checks pass**; the later 12-case independent-reference check overlaps.
The 116-configuration comparison retains output-width-tuned adaptive BDF as
the cheaper tested method at the common 0.1% temporal power/shape/region/
integral/final-precursor budget. A 40×40-to-80×80 thermal-shape difference
of **1.10%** exposes a separate unresolved spatial budget. The
[QA record](garnet-exponential-twigl-2026-10-26.json) links the references,
mesh diagnosis, tests and combined work selections. This assessment does
not pass spatial-accuracy or performance-promotion conditions; full-suite
and GPU records below remain earlier evidence.

The [sixth checkpoint](../../vv/studies/exponential-second-order/CHUNK6.md)
adds an opt-in two-solve physical-history estimator and a reference audit
mode. **363 distinct CPU checks pass** across a 361-case regression and two
smooth-insertion stress cases; a separate 101-case focused batch overlaps.
At the 0.1% power/integral/precursor budget, tested history configurations
use **31.5–33.1% fewer solves** than full/fine FTM, while adaptive BDF still
uses less work. Audits cover 20,410 paired output-aware trials and 5,482
state-only/smooth-insertion trials, including 13 failed reference state
checks that the history estimate also flags. Tight exponential tails can
make this physical predictor more restrictive. The default stays step
doubling, output control remains independent, and no runtime speedup is
claimed. The [QA record](garnet-exponential-estimator-2026-10-26.json)
links the work/error studies, tests and isolated archive validation.

The [fifth checkpoint](../../vv/studies/exponential-second-order/CHUNK5.md)
adds optional physical midpoint/chord width control for linear output.
**314 regression checks pass**, and an updated **58-case focused batch**
passes with four additional output-aware physical-reference configurations;
the batches overlap. The rapid-rise FTM2 common-grid power error falls from
**2.20658% to 0.006738%** at unchanged state tolerance, and its power-integral
error falls from **0.910182% to 0.004572%**. The 160-run comparison still
finds adaptive BDF cheaper at matched power/integral/precursor accuracy.
Verification covers constant-power spectral redistribution, localized
multigroup output, six families and output-driven rollback on three
geometries. The [QA record](garnet-exponential-output-2026-10-26.json)
links the tests, benchmark and isolated source-archive check. Full-suite,
slow-study and GPU results below remain the preceding checkpoint's records.

On 26 October 2026, **259 targeted checks passed**, including 33 new adaptive
FTM cases. The default CPU run recorded **801 passed, 12 skipped, 10 slow
cases excluded**, with one example subprocess import failure because this
checkout was not installed. All four example checks passed on retest with
the absolute checkout path in `PYTHONPATH`; no example code changed. Across
the run and retest, all **802 distinct executable CPU checks pass**. The
original full-run failure remains in the evidence rather than being hidden.

The new `adaptive_ftm` controller compares physical full/two-half-step flux
and precursor fields, commits the fine state once per macro endpoint, and
restores all temporal history on rejection. Verification includes exact
accepted-half-step replay on three geometries, six-family Radau references,
and a localized two-group/two-family diffusion matrix exponential. The
masked-grid checks also led to explicit inactive-state/derivative masking
for FTM population histories.

The [fourth checkpoint](../../vv/studies/exponential-second-order/CHUNK4.md)
records 80 accuracy/work configurations. Adaptive BDF remains the cheapest
tested method at matched output accuracy. Long exponential steps expose a
separate linear-output-interpolation limit; neither a speedup nor a coupled
thermal accuracy claim is made. GPU execution was not repeated.

The refreshed source archive was installed into an isolated temporary
directory and passed an adaptive cylindrical event/rejection/callback check.
Evidence: [focused tests](../../vv/studies/exponential-second-order/chunk4-verification.xml),
[original full CPU run](../../vv/studies/exponential-second-order/chunk4-cpu.xml),
[example retest](../../vv/studies/exponential-second-order/chunk4-examples-verification.xml),
and [environment, source fingerprints and archive check](garnet-exponential-adaptive-2026-10-26.json).

## Exponential damping check

On 26 October 2026 the default CPU suite passed: **777 passed, 0 failed,
7 skipped, 13 slow cases excluded**, in 687.55 s. All **43 new method checks**
also passed in a final focused run. A later source edit only extends a
docstring; the executable AST is unchanged. GPU execution and the excluded
slow studies were not repeated.

The experimental `ftm-bdf2` recurrence transforms neutrons and precursors in
the current step's frame, using one endpoint solve before any requested
frequency refinement. The [damping checkpoint](../../vv/studies/exponential-second-order/CHUNK3.md)
records its derivation, guards and 196 error/work configurations. Adaptive
BDF remains the strongest tested comparator; no runtime speedup or positivity
guarantee is inferred from stiff damping.

The [new tests](../../tests/verification/test_exponential_damping.py) compare
Cartesian/r-z/triangular solves with an independent matrix recurrence, check
second-order refinement and six-family non-equilibrium precursors against
Radau, and verify distinct delayed spectra against a matrix exponential.
They also cover mapped material kinetics, BE fallbacks, frequency-corrector
accounting, event continuity, a stiff shutdown mode and unchanged thermal
exchanges/progress callbacks. The two-stage SDIRK2 candidate stays a dense
research driver because its extra stages did not earn an FV implementation.

The refreshed Colab source archive was installed in isolation. It ran an
r-z transient with an event restart, reproduced ordinary BDF2 at zero
frequency, and integrated a power-density field to 2 MW.

Evidence: [full pytest record](garnet-exponential-cpu-2026-10-26.xml),
[new verification record](../../vv/studies/exponential-second-order/chunk3-verification.xml),
and [environment, source fingerprints and archive checks](garnet-exponential-damping-2026-10-26.json).

## Transient API and cylindrical check

The transient API follow-up on 23 October 2026 passed the default CPU suite:
**666 passed, 0 failed, 7 skipped, 13 slow cases excluded**, in 714.27 s.
The final focused run passed **105 cases**, including three additional
parameterized guards for public steady-state reuse with untracked spatial
cross-section hooks. The full-suite snapshot predates that guard; the final
focused run covers both changed Python files. The optional-dependency and
hardware skips are the same as in the earlier CPU record below.

The [transient workflow checks](../../tests/verification/test_transient_model_api.py)
exercise common Cartesian/cylindrical/triangular reports, named material and
cached-state controls, event alignment, adaptive-step rejection, accepted-step
callbacks, and time-zero compatibility. Cylindrical checks include exact
annular volumes, full-core power integration, and full/quasi-static thermal
coupling. See the [transient API guide](../transient_api.md) and
[r-z example](../../examples/cylindrical_transient.py).

Six existing modules now exercise the public API where it expresses the same
physics calculation. All **58 test functions and 149 assertions** were
preserved. Their original files are retained byte-for-byte in
[`tests/legacy/`](../../tests/legacy), inactive by default; all **62 legacy cases
passed** separately in 168.81 s with `--run-legacy`.

The refreshed Colab source archive was installed in isolation and ran the r-z
example with fixed and adaptive BDF, including off-grid event times and a
power density integrating to 2 MW. CUDA execution and slow studies were not
repeated. These checks establish API and numerical regression coverage; the
demonstration cross sections are not a validated reactor design.

Evidence: [full pytest record](garnet-transient-cpu-2026-10-23.xml),
[preserved legacy record](garnet-transient-legacy-2026-10-23.xml), and
[environment, source fingerprints, focused results and archive checks](garnet-transient-api-2026-10-23.json).

## Diffusion API check

The diffusion API audit on 23 October 2026 added 44 workflow cases. The full
default CPU suite passed: **639 passed, 0 failed, 7 skipped, 13 slow cases
excluded**, in 712.10 s. A final focused run passed all **75 cases**, covering
the original model/TWIGL checks, new workflows, example imports, and the last
mesh-boundary input guard. The skips are the same optional dependencies,
external mesh inputs and CUDA cases listed in the earlier CPU record below.

The new checks verify named material replacement, constructor-option forwarding,
power integration on all three model types, snapshot consistency, Cartesian
thermal feedback and coupled equilibrium, invalid-input errors, and a one-cell
Gmsh mesh. Acceptance criteria and remaining API gaps are in the
[audit report](../api_audit.md); the
[workflow tests](../../tests/verification/test_diffusion_workflow_api.py) are the
executable specification.

The refreshed `dist/garnet-src.zip` was installed in isolation. It reproduced
the README eigenvalue `1.1352040511640966`, the `(2, 24, 24, 24)` flux shape,
and a power field integrating to 2 MW, and ran the new Cartesian coupled
example successfully. Syntax was checked in 177 Python files. GPU execution
and the excluded slow studies were not repeated.

Evidence: [full pytest record](garnet-api-cpu-2026-10-23.xml) and
[environment, source fingerprints, focused checks and archive validation](garnet-api-2026-10-23.json).
The record distinguishes the full-suite source snapshot from the two files
with the subsequent boundary guard and its final focused checks.

## GARNET rename check

The renamed checkout was checked on 23 October 2026 in a local staging
directory. **595 passed, 0 failed, 7 skipped, and 13 slow cases were
excluded** in 774.36 s. The earlier example-launch timeout did not
reproduce in this run; its original record is retained below. The staged
files are the ones applied to the renamed checkout.

The checks also covered all 17 Colab notebooks (111 code cells parsed), syntax
in 180 Python files and 11 shell scripts, and installation from
`dist/garnet-src.zip`. The installed package loaded its bundled 11-group
cross sections, honored `GARNET_FUSED=0`, and ran the README example with the
same eigenvalue and flux shape as before. The library's 56 source files
contain only the expected name substitutions.

The LRA figures and PDF were rebuilt from the preserved numerical records.
Historical JSON, CSV, cross-section data, and earlier raw QA records were
checked for byte-for-byte preservation. Hardware GPU studies were not rerun.
See the [rename validation record](garnet-rebrand-2026-10-23.json) for the
source fingerprint, environment, archive checks, and per-module counts, and
the [pytest record](garnet-cpu-2026-10-23.xml) for individual cases.

## Earlier CPU check

Checked on 23 October 2026 against revision `9241d54`. Pytest collected 614
cases, selecting 601 across 57 test modules: 511 verification cases and 90
validation cases. The configured default excluded 13 expensive cases.

**Result: 594 passed, 1 failed, 7 skipped, 13 deselected in 838.82 s.**

The failure is
[`test_cross_example_import_works_from_documented_entry_point`](../../tests/verification/test_examples_current.py):
its subprocess running `hpmr_adaptive_coupled_benchmark.py --help` exceeded the
10 s timeout. A focused recheck reproduced the timeout. Direct invocation of
the same command without that limit completed successfully. The numerical
checks reported no failures; the example-launch timeout remains an outstanding
QA failure in this recorded run.

The seven skips comprise unavailable preCICE bindings, two unavailable
external VVER mesh cases, two CUDA-device kernel cases, an optional `pyamg`
case, and a CUDA-less error-path test that skips when CuPy is installed.
The preCICE skip occurs at module import, so pytest reports it in addition to
the 601 selected test cases. Slow cases and GPU studies were not rerun here.

The environment was Linux x86_64, Python 3.12.12, NumPy 2.3.5, SciPy 1.16.3,
and pytest 8.4.2, with single-threaded OpenMP/OpenBLAS and pytest plugin
autoload disabled. The five FEMFFUSION cross-section reader tests used local
reference inputs through an `examples/` symlink to the checkout's `Examples/`
directory. The separate fixed VVER mesh path was absent.

Artifacts: [environment and per-module results (JSON)](cpu-2026-10-23.json),
[full pytest record (JUnit XML)](cpu-2026-10-23.xml), and
[focused timeout recheck (JUnit XML)](cpu-example-recheck-2026-10-23.xml).
The JSON records the source fingerprint and command. The README quickstart
also converged on CPU and returned the documented `(2, 24, 24, 24)` flux shape.
