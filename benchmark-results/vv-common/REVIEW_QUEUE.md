# V&V review / rerun queue

Questionable tests and results found while writing the V&V reports
(December 2026). To be worked through once the documentation stage is over.
Each item: where, what is wrong or doubtful, and the suggested action.

Priority: **H** = a result or test may be wrong; **M** = unverified input or
unconverged result presented as a comparison; **L** = record/doc hygiene or
missing data.

## vv-analytic-diffusion

| P | Item | Issue | Suggested action |
|---|---|---|---|
| L | `tests/verification/test_mesh_skewed.py` module docstring | Quotes the uncorrected scheme as +177, −197, −292, −316 pcm at n = 8–64 (centroid-distance TPFA). With `nonorthogonal_correction=False` the current code gives −5754, −6112, −6204, −6227 pcm (normal-distance TPFA). The test's `> 1e-2` assertion still holds; only the docstring is stale. | Update the docstring numbers or state which TPFA variant they describe. |

## vv-biblis-iaea, vv-vver440, vv-reflected-slab

| P | Item | Issue | Suggested action |
|---|---|---|---|
| ~~H~~ **resolved 2026-12-04** | Fix: replaced by `test_iaea_keff_and_node_power_coarse_meshes` (r=1,2,3; 10 s) and `test_iaea_keff_and_node_power_r4` (14 s), both non-slow. Reference = FEMFFUSION FE3 limit 1.0290729 (new `garnet.benchmarks.iaea.K_FEMFFUSION_FE3`) and the FE3 node map in `benchmark-results/garnet-vs-femffusion/data/reference/iaea3d.json`. Each mesh's measured k error (+322.4/−1.4/−41.7/−41.1 pcm) and node-power max/RMS are pinned to ±5 pcm, ±0.5/±0.2 %-pt, plus trend checks. Broken on purpose: Σa2 +0.3%, Σtr1 +1%, one node swapped, z-flipped map, unconverged reference all fail; albedo 0.4695 → 0.5 and an x-y-transposed map still pass. Tests pin GARNET's own mesh error, so a deliberate discretization change must update `IAEA_MEASURED`. | None. |
| (original) | `tests/validation/test_biblis_iaea.py::test_iaea_geometry_and_keff` | Checks only \|k − 1.02903\| < 100 pcm at r=2. There the error is a coincidental −1.4 pcm sign crossing (r=4: −41 pcm) while node powers are 31% off, so the test would pass a broken solver. | Test at r ≥ 4 against the FEMFFUSION FE3 limit and add a node-power check (CPU). |
| M | VVER-440 `K_REFERENCE = 1.00349` | Provenance of the FEMFFUSION value (degree, refinement) unknown; GARNET converges at observed order 1.26 only; Richardson limit +2.6 pcm from it. | Run FEMFFUSION's refinement ladder; run GARNET refine 16 (CPU ~25 min or GH200). |
| M | BIBLIS / VVER-440 powers | No reference assembly powers in the repo; reports rely on self-convergence (BIBLIS r=8 vs r=32: 0.62%; VVER r=4 vs r=8: 1.19%). | Add published BIBLIS powers and FEMFFUSION VVER powers to `garnet/benchmarks/`. |
| M | `test_vver440.py` Gmsh-mesh cases | Skipped without a FEMFFUSION checkout. | Set `FEMFFUSION_DIR` and rerun (CPU). |
| L | IAEA reference value | Test uses published 1.02903; converged FEMFFUSION FE3 limit is 1.0290729 (+4.3 pcm). | Decide which is the reference; document it. |
| L | VVER-440 test tolerance | 250 pcm at refine 1 against an actual −111 pcm; no power check. | Tighten after the reference is settled. |
| L | IAEA-3D node powers | Below 1% only at r ≥ 24 (stored GH200 runs; r=28: 0.70% max, 0.25% RMS). Local r=8 not rerun (single-thread too slow). | None needed unless the GH200 records go stale. |

## SVEA-96 Optima2 (unfinished work, added at the user's request)

| P | Item | Issue | Suggested action |
|---|---|---|---|
| H | SVEA-96 Optima2 modelling (session of 2026-12-02 on `2D-1D-transport-v2`) | Not in any branch (git grep), stash or cluster scratch dir (request 0040). Literature sources survive only in a local `/tmp` scratchpad (`/tmp/claude-1000/-data-user-poncet-m-GARNET/241b83c9-106f-440f-9bdd-e1c1071ca823/scratchpad/`: WCAP-15942-NP-A Supp. 1, WCAP-17769-NP, NUREG/CR-7284, GRS-814, SSM, SKI, Forsmark-3 isotopics), which a reboot can wipe. | Copy the sources into the repo (e.g. `dev-refs/svea/`) now; status and open items in [SVEA_OPTIMA2_STATUS.md](SVEA_OPTIMA2_STATUS.md). **Constraints (user, 2026-12-04):** continue the work on the 2D-1D branch (`2D-1D-transport-v2`), not `main`; never run literature-search agents on the cluster. |

## Stored benchmark records (rendered without reruns)

| P | Item | Issue | Suggested action |
|---|---|---|---|
| H **prepared 2026-12-04, not submitted** | Rerun ready: driver `examples/hpmr_coupled_transient.py` gained `--tol-step` and per-record provenance; `slurm/run_garnet_hpmr_iqs_gh.sh` + `stage_and_submit_hpmr_iqs_gh.sh` moved to the results/full-suite layout with .done markers; `tools/assess_hpmr_iqs_guards.py` checks for reference stalls. Reference: BE, dt 0.05 s, tol_step 1e-8 (post-O12 error ≈ 8×tol), plus a dt 0.025 s check to 60 s. 4 jobs gh-daily, ≤ ~22 GPU-h. CPU smoke runs pass. Request draft: scratchpad `w-iqs/request-draft.sh`. | **Blocked on item 1** (tol_step fix); the draft gates on a commit containing it. Then ask the user to submit. |
| (original) | `hpmr-iqs-gh200` (Oct re-check) | Production guarded-IQS decision rests on runs predating the O12 step fix: the full-diffusion reference stalls for 498 steps (1–2 s, 31–50 s, 165–200 s) with catch-up jumps up to 1.1e-2; IQS shape solves and fallbacks use the same unfixed step. Guarded 0.181% vs fixed 8.15% is unverified on current code. | Cluster (gh-daily): `slurm/stage_and_submit_hpmr_iqs_gh.sh` — reference ≈12.7 h, guarded ≈1 h, fixed ≈0.5 h. |
| M | `hpmr-quasistatic-cpu` | 2026-08-11 record predates the IQS predictor–corrector and O12: all 12 rows (speedups 0.96–3.17×, errors 1.97–11.5%) are old-code. | Local: `examples/hpmr_quasistatic_benchmark.py --refine 3` (~93 s). |
| M | `gpu-paths-gh200` | Last GPU runs 2026-10-29 on snapshot 20967d3; O12, O13, O15 and later never ran on GPU; preCICE, SymPy derivation and one PyAMG test never ran on GH200. | Cluster: full suite on current main (~8 min gh-hourly) with sympy and pyamg. |
| M | `transient-sdpn-inner-solver` | All 20 runs predate the O13 fix (tol_step 1e-6 errors 4e-5–4e-4 are pre-fix); decision still supported by post-fix data in `transient-step-convergence`. | Update README; no rerun. |
| M | `exponential-prototype` | Timings from a 2026-10-25 tree (b496309) pre-O12/O15; FTM2 supersedes it. Non-monotone adaptive BDF5 (rtol 1e-5: 96 solves, 0.031%; 1e-4: 141 solves, 0.068%) consistent with the old order selector. | None unless FTM1 is revived. |
| M | `exponential-second-order` | All checkpoints pre-O12/O15 (adaptive-BDF comparator counts 92–138 TWIGL solves are pre-O15); the 1.10% 40×40 vs 80×80 thermal-shape difference is unresolved. | Rerun TWIGL BDF selection on CPU if FTM2 promotion is reconsidered. |
| M | `transient-acceleration` 07i/07j | 1.49–2.00× speedups and "auto order picks q = 1–2" are pre-O11/O12/O15 and measured against a 64-step BE run, not a converged reference; "GPU gate pending" decisions never updated. | Local: `hpmr_bdf_cpu_benchmark` (~15–25 s/run) against a tight reference. |
| M | `hpmr-iqs-gh200` (Aug calibration) | Reference cancelled at 110 s: accuracy after 110 s unvalidated. | Covered by the H rerun. |
| L | `hpmr-iqs-gh200` README | Only the 200 s row is marked as inside a stall window; 1 s and 40 s rows are too. | Fix footnote (PDF already marks all three). |
| L | Code audit O13 text | Says post-fix BiCGStab is "18–37% less time" than GMRES; stored times give 17–37% (BL20 at 1e-6: 3.84 vs 4.65 s). | Correct the text. |
| L | `exponential-second-order` chunk 4 | The failure in `chunk4-cpu.xml` is an AssertionError import traceback in `examples/hpmr_adaptive_coupled_benchmark.py`, not a timeout (only chunk 8 timed out); retests pass. | Correct any wording calling it a timeout. |
| L | `lra2d-bdf-cpu` | README only, no machine-readable data; static ladder and transient table (461/21 steps, 31.07 s) predate the audit and blockwise norm. Not rendered. | Point at the LRA report, or rerun `examples/lra2d_bdf_benchmark.py --refine 4 --cherezov-controls` locally and store JSON. |
| L | `lra2d-adaptive-bdf-report` | Still uses the superseded concatenated error norm. | Regenerate with the blockwise norm (CPU). |
| L | `transient-step-convergence` | `hpmr2d-ladder-*.json` lack environment/commit provenance. | Add on rerun. |
| L | `transient-acceleration` | 16 of 18 steps have Markdown notes only, no machine-readable records. | Store JSON on rerun. |

| H | SVEA future-work entry and plan | Never written: the 2026-12-02 session announced `docs/svea96_optima2_plan.md`, deferred it, and ended when the dimensions-search agent was stopped. Only the literature search happened (partly). | Write the plan on `2D-1D-transport-v2`. |
| H | SVEA water-cross geometry | Public WCAPs redact dimensions; best open numbers are from the SKB/SSM canister report (pitch 12.78 mm, rod OD 9.84 mm, channel 140.2/137.4/1.4 mm, central cross 29.6 mm / 0.8 mm wall). Water-cross internals and part-length rod lengths missing; sources disagree (active length 3710 vs 3680 mm). | Fetch GRS PHYSOR-2020, Giust thesis, NUREG/CR-7251, WCAP-16081-NP appendix, Uppsala thesis by hand — or agree an "Optima2-like" reference geometry. |
| L | `takeda-2d1d-mpact` (on `2D-1D-transport-v2`) | `report.tex` has new quadrature text but the PDF was never rebuilt (local TeX lacks etoolbox for hyperref). | Rebuild on the login node, or drop hyperref as in `vv-common/garnetvv.sty`. |

## vv-hpmr, vv-hpmr-sph

| P | Item | Issue | Suggested action |
|---|---|---|---|
| ~~H~~ **resolved 2026-12-04** | Fix: worth tests use the polar (exact-area) absorber and assert 2-D worth at refine 6 = 2705.3 pcm against a stored 2714.0 ± 50 pcm (refine-16 polar; same code, finer mesh). New negative control: refine-4 raster must miss by > 500 pcm (misses by 761). 3-D: cheap guard refine 4 (2658, bound ±100) + slow refine-6 check (2716, ±50). SPH tests moved to polar; all thresholds hold (diffusion gap 41–44 pcm, other-factor max 0.088 vs 0.1 — thin, as before). Broken on purpose: raster and polar-r4 fail; arc area ×0.9 or Σ ×0.8 still pass (worth of a near-black arc moves < 50 pcm), so arc data stays pinned by `test_drum_absorber.py`. Default `test_hpmr.py` 58 s under load (27 s before). | Consider an independent worth reference (S_N or Monte Carlo). |
| (original) | `test_hpmr.py` drum-worth tests (and the SPH validation tests) | Use the raster absorber at refine 4: worth 1953 pcm, 760 pcm below the converged ≈2714 pcm (polar arc: 2649 at r4, 2714 at r16; raster area off −3.3% at r4, +29% at r6, +34% at r8). Assertions are orderings and worth > 500 / > 2000 pcm, so a several-hundred-pcm worth error passes. | Use the polar arc or refine ≥ 6; assert worth against a stored value to ~50 pcm (CPU). |
| M | HP-MR polar drum-worth curve | 10° differential worth ripples ±70 pcm at refine 4 (roughness 142), 63 at refine 8: the polar arc removes the raster's dead steps but not an angular ripple. Worth curves and drum transients below refine 8 carry it. | Investigate per-cell mixing of the near-black absorber, or require refine ≥ 8 for drum curves (CPU). |
| M | `test_hpmr_sph*.py` assertions | Fixed-k SPH takes k as input, so "SPH Δk < 0.1 pcm" is near-tautological. Factors not mesh-converged: thermal B4C μ 0.760 (r4) vs 0.678 (r8); diffusion gap 62 → 89 pcm. | Assert rates and factors; add a refine-8 case (CPU). |
| M | `test_hpmr_sph*.py` bound \|μ−1\| < 0.1 | Tested drums-in only (0.081–0.088); drums-out gives 0.101–0.108 and would fail. | Decide whether the bound is physical; add the drums-out state. |
| M | `test_sph_df.py` | Asserts flux-volume SPH > 20 pcm off; measured 20.49 pcm (0.5 pcm margin). Fragile. | Lower threshold to ~10 pcm. |
| M | 11-group pin-power reconstruction | Peak 2.56, min 0.73, within-assembly tilt up to 173% next to the drums; no pin-resolved reference anywhere; test checks only the form-function identity and tilt > 1%. | Compare with pin-resolved S_N or Serpent (check the SPH-audit GH200 evidence first). |
| L | `test_hpmr.py::test_single_drum_mirror_symmetry` | Compares only drum 1 vs 4; full check (two classes of 6, equal to 1e-14) is cheap. | Extend. |
| L | `test_hpmr.py::test_k_stable_under_refinement` | Allows 100 pcm between r4 and r6; measured 31 pcm. | Tighten. |
| L | HP-MR cross sections | Placeholder data in these checks: no absolute reactivity validated. | Stated in both PDFs. |
| L | Not covered | S_N assembly homogenization (`run_cases.py snhom`, ~30 s); 2D refine 24 and 3D refine 8 × 20 layers dropped under the CPU cap. | Run when CPU is free. |

## vv-twigl-langenbuch, vv-anl7416-8a1, vv-c5g7-td

| P | Item | Issue | Suggested action |
|---|---|---|---|
| ~~H~~ **resolved 2026-12-04** | `garnet/benchmarks/anl_bss8.py` `P_REFERENCE[1.0] = 1.596` | The reference is right. The +8.1% came from a bug in `dev-refs/anl8a1_vertex_scheme.py`: its 1/v term used the latest inner iterate instead of the previous time level (a prompt-jump run). Fixed; the re-derived scheme now matches every Exhibit A entry to 0.2% (P(1) 1.599 vs 1.596, P(4) 2.663 vs 2.659). FV traces are smooth through t = 1 s; ramp ends at exactly 1 s in both. Report regenerated. | Optional: check the digits against a scan of ANL-7416 Suppl. 2 (RSICC package MIS-004 only). |
| M | `test_twigl_langenbuch.py::test_langenbuch_transient_shape` | Peak moves +0.087 (1.605 → 1.692) from 20 to 10 cm cells; test checks the 20 cm peak against an approximate literature value (1.6) ±0.15, wider than the mesh effect. | Add a published full LMW trace; rerun at refine 2–4 (cluster or long CPU). |
| M | `test_c5g7_td.py` | Docstring says FEMFFUSION SP1 reference traces are in the example scripts; none exist in the repo. Prompt-jump bracket spans a factor 3.9; TD3-4 "P(1) < 0.9" met by 0.087 only. Behavioural evidence only. | Commit reference traces; tighten tolerances. |
| M | `test_anl7416_8a1.py` | Band vs Exhibit A is ±13%; only tight check is a ±1% self-regression pin (P(4) = 2.979). The claim that the book's discretisation explains the +29 pcm k0 and +8.6% P(4) gaps rests only on the dev-refs re-derivation. | Find an independent fine-mesh reference. |
| M | `test_model_twigl.py` docstring | Claims second-order static convergence; measured ratios 1.9, 3.2, 3.7, coarsest mesh on the other side of the reference; reference has 5 digits (±0.5 pcm) vs −0.9 pcm error at h = 0.5 cm. | Reword (no rerun). |
| L | TWIGL references | Published to two decimals, so ±0.005 is the best demonstrable agreement; the fast test's 1 cell/8 cm mesh is 0.023 off. | Informational. |
| L | C5G7-TD coverage | Only 1 cell/pin and Δt = 0.1 s (each TD0 rod step = one BE step); full 17-case, 10 s traces not run. | GPU ladder: `python examples/c5g7_td.py <case> 2 gpu --t-end 10 --dt 0.01`. |
| L | ANL refine-8 transient | Quoted from the `anl_bss8.py` docstring, not recomputed. | Optional cluster rerun. |

## vv-transient-kinetics

| P | Item | Issue | Suggested action |
|---|---|---|---|
| ~~H~~ **resolved 2026-12-04** | Root cause (`garnet/transient.py`, diffusion step stopping test): the amplitude error \|f−1\| was measured against the whole fixed source Fx; the next step inherits an accepted error e as a missing source e·Fx, and Fx/D ≈ Λ/(β dt) grows as dt shrinks (≈400 at 50 µs), so the power error rose as dt fell. Not O12 regressing: O12's amplitude target simply did not scale with dt. Fix: new `_amplitude_tolerance` = tol_step·min(1, D/Fx), floored at 1e-11; `_step_inner_floor` takes it (identical when it equals tol_step). BE 0.1/0.05/0.025 ms: 2.87e-4/2.69e-4/1.44e-4 → 2.86e-4/1.43e-4/7.19e-5 (= the tol_step 1e-10 result); BDF2 end error now 6.6–7.4e-7 at every dt. Cost 1.1–1.9× sweeps, 1.0–1.5× inners at small dt; unchanged at dt = 0.05 s. TWIGL BDF2 end error at 62.5 µs 3.5e-5 → 8e-8. Regression `test_default_step_tolerance_error_falls_when_dt_is_halved` (24 s, non-slow; fails with ratio 1.07 when reverted). 349 + 26 transient tests pass. | Follow-ups below. |
| M | SDP1/SDPN/S_N transient steps (`transient.py` ~2555, 2861, 3493; branch `spn_stepper.py:249`, `sn_stepper.py:393`) | Keep the plain `amplitude < tol_step` test, so very likely the same dt scaling; the monolithic/FGMRES path measured clean. | Check `TransientSDP1Solver` on the point-kinetics core at 50 µs (CPU); apply the same scaling if confirmed. |
| M | `time-rollback-coupling` | Has the identical diffusion-step defect (`transient.py` floor line 2223, test line 2335); the patch applies verbatim. | Port the fix when that branch is updated or merged. |
| M | New 1e-11 amplitude floor vs reduced precision | With `dtype=float32` (if used for transients/IQS on GPU), an amplitude target as small as 1e-11 is unreachable; at very small dt a fp32 run could now raise "did not converge" where it used to (wrongly) accept. Not exercised by any test. *(Coordinator's review of the diff.)* | Tie the floor to the working dtype's epsilon, or check that transients always run in fp64. |
| (original) | `TransientSolver` default `tol_step=1e-6` (reaches `test_transient_point_kinetics.py::test_matches_point_kinetics_for_uniform_perturbation`) | Over 0.5 s, halving Δt 0.1 → 0.05 ms *raises* the final error 7e-7 → 2.1e-4 (BDF2) and 6e-7 → 2.7e-4 (BE); error accumulates through the slow delayed rise. At `tol_step=1e-10` both converge cleanly at orders 1 and 2. Looks like audit O12's slow-step early acceptance returning at small Δt. | Diagnose the step convergence test; add a regression at Δt = 50 µs over 0.5 s (CPU, ~1 min). Data: `vv-transient-kinetics` section `pkfloor`. |
| M | `test_timescheme.py::test_bdf_converges_on_smooth_stiff_decay` | Ratio thresholds 5.0 (BDF3) and 7.0 (BDF4) admit orders 2.3/2.8; measured ratios 8.8/18.1; BDF5/6 unchecked. | Tighten to ≈0.8·2^q, add q = 5, 6 (CPU). |
| M | `test_quasistatic_accuracy.py` | "Faster than first order" gate uses only 1 and 0.5 ms shape steps (ratio 4.1); at 2–4 ms observed order is 1.0–1.3. | Document the range or add a coarse-step check (CPU). |
| L | Fixed-step BDF5/6 | Only second order with the default uniform start; graded start fixes BDF3/4 but is refused for BDF5/6. | Document in the user guide. |
| L | `test_kinetics_reference.py` docstring | Calls the step "0.615 $"; with its six families (β = 0.00745) it is 0.537 $. References unaffected. | Fix the comment. |
| L | S_N slow-step accuracy | Matches diffusion reference to 1.1e-6 vs ~1e-11 for other models (inside 1e-5 bound). | Check whether the S_N default step tolerance is meant to be that loose. |
| L | Adaptive error vs rtol | Not monotone at loose rtol (auto order: 4.0e-6 at 1e-3 vs 7.1e-6 at 1e-4). | Informational. |

## vv-neutron-noise, vv-thermal-coupling, vv-precice-coupling

| P | Item | Issue | Suggested action |
|---|---|---|---|
| M | `tests/verification/test_feedback.py` problem | Test core has k = 0.0175 (120×120×1 cm slab, vacuum 1 cm z faces), so its pcm/K values (Doppler −6.4, expansion −935) are ~57× inflated and physically meaningless; sign/linearity/additivity still valid. | Use reflective z faces so k ≈ 1 (CPU). |
| M | `tests/validation/test_coupled_precice.py` (HP-MR) | Never recorded passing: skipped (no pyprecice) in both stored GH200 full-suite runs. Numbers in `docs/coupling.md` (max \|Δk\| 5e-13 over 33 its; IQN-ILS 6 vs 33) are untraceable. | Cluster: `envs/precice/bin/python -m pytest tests/validation/test_coupled_precice.py -o addopts= -rs`, keep the output. |
| M | `tests/validation/test_noise_femffusion.py` | Docstring claims L2 diff falls to 1.0e-3 / 0.8e-3 at 120 cells; measured 2.0e-3 / 9.3e-4, flat at 240 and 480 cells because the reference is one 60-element FEMFFUSION solve. Convergence vs FEMFFUSION not demonstrated. | Generate refined FEMFFUSION references (120, 240 elements). |
| L | S_N preCICE records | Only pass/fail + durations kept; traces lost in pytest tmp dirs, so report numbers come from docstrings. Tests and `examples/precice_sn` exist only on `time-rollback-coupling`. task2 has a log but no xml. | Keep traces on the next cluster run. |
| L | `test_noise_point_kinetics.py::test_localized_source_global_to_local_transition` | Requires a 0.02 shape-similarity drop at 100 Hz; measured 0.033; the real transition is near 1 kHz. Weak. | Test at 1 kHz. |
| L | `test_feedback.py` tolerances | Additivity 5% and linearity 2% against measured ~1e-7 and 8e-6: cannot catch real errors. | Tighten. |
| L | `test_coupling.py::test_coupled_transient_holds_the_steady_state` docstring | Quotes 2e-9 round-off envelope; on CPU power stays exactly 1.0. | State the platform. |

## vv-sn-transport, vv-eigen-solvers

| P | Item | Issue | Suggested action |
|---|---|---|---|
| M | `test_sdpn_adjoint.py` SDP2/SDP3 vacuum variants | sdp2-vacuum-symmetrized/-plain/-marshak/-marshak-spn-precond give bit-identical k (0.24072627466062188) and importance; sdp3-vacuum = sdp3-marshak. Since the coupled-Marshak default, per-moment Robin vacuum is untested and `symmetrize` probably is too. | Pass `marshak_vacuum=False` explicitly; verify `symmetrize` changes the operator (CPU). |
| M | IAEA-3D SDP3, power + Anderson at `tol_k=1e-11` | 1434 outers / 25 s vs 75 for SP3 and 24 with Wielandt: looks like the Anderson-history degradation that `test_solver_convergence.py` guards, but that test only checks BIBLIS at default tolerance. | Investigate; add an outer-count bound at tight tolerance (CPU). |
| M | `test_wielandt.py::test_upscatter_core_converges_where_plain_stops_early` | At default tolerance plain stops 8.7e-8 from tight k, fixed shift 7.9e-8 (adaptive 5.3e-9): the test never shows plain failing and the fixed shift passes its 1e-7 bound narrowly. | Assert plain exceeds the bound or tighten (CPU). |
| M | `test_sn.py::test_transport_correction_and_sp3_bracket` | SP3 overshoots S_N by 194 pcm (105–112% of the gap) rather than "closing most of it"; the S_N reference moves 250 pcm from 2×8 to 4×16 quadrature, 1 cm mesh unrefined. | Converge the S_N reference in angle and space before using it as a bracket (CPU). |
| L | `test_sphere_sn.py` problem 43 (negative P1 kernel) | k−1 moves away from 0 with angular refinement (−0.35, −0.71, −0.80 pcm), extrapolates to −0.83 pcm; within tolerance but not the stated "monotone from above"; unexplained. | Shell-refinement ladder for problem 43 (CPU). |
| L | `test_tri_sn.py::test_scb_converges_faster_than_step` | SCB pre-asymptotic to 48 rows (orders 1.28/1.51/1.69/2.01). | Caveat only (in PDF). |
| L | `test_linalg_krylov.py::test_gmres_restart_cycles` | Restart-5 and full GMRES both take 11 its: restart path barely exercised. | Use a harder system. |
| L | `test_preconditioner.py` | Neumann degree 3 cuts iterations but costs 2.0× Jacobi wall time on CPU (gain is meant for GPU). | Caveat only; verify the GPU gain is recorded somewhere. |
| L | `test_tri_sn_adjoint.py` broken-adjoint controls | "no transposition" and "fission not swapped" give the same k by construction (similar operators), so one control adds no k coverage. | Check flux shape instead of k for one of them. |
| L | Tests absent on `main` | `test_sn_2d1d.py`, `test_tri_sn_2d1d.py`, `test_coarse_cmfd.py`, `test_diffusion_cmfd.py` live only on `2D-1D-transport-v2`; not covered by these reports. | Report them once that branch is merged. |

## vv-adf-equivalence

| P | Item | Issue | Suggested action |
|---|---|---|---|
| ~~H~~ **resolved 2026-12-04 (pending paper check)** | Cause: the two MOX rows were in the wrong zones (high-Pu M1 at the 3.15 cm edges, low-Pu M2 in the 14.7 cm interior). Swapped: shooting k = 1.04131905 (+6.9 pcm; FV converges to it, and on a 1.05 cm mesh like the paper's lands 19 pcm lower), all five fuel-node powers match Fig. 2 to 0.0006 (were off by up to 0.18). 30+ boundary/geometry/input variants on the old zoning stayed −853 to −903 pcm. Test now pins the paper's k to 10 pcm and node powers to 0.002; old zoning, one-edge swap, gap-as-baffle and reflective edge all fail. No-factor homogenization gap is now +83 pcm, so the non-triviality threshold went 100 → 50 pcm. `vv-adf-equivalence` regenerated. | The paper itself could not be read (ResearchGate/MDPI 403): confirm the zone labels of Fig. 2 against the paper text when available. |
| (original) | Dall'Osso 1D slab (`examples/dallosso_1d_reference.py`, `test_dallosso_adf_reference.py`) | GARNET and an independent shooting solve agree (k = 1.03263376) but both sit −861.7 pcm from the paper's 1.04125 at every mesh: an input/geometry interpretation gap, not discretisation. The test only checks self-consistency, so it cannot catch this. | Recheck the slab data and BCs against the paper; once resolved, pin the paper's k in the test. |
| M | Bernal 3D ADF benchmark (`examples/bernal_adf_benchmark.py`) | Core map reconstructed from the paper's figures, never verified. Neither k nor the ADF worth (−102 pcm at r=2, −192 at r=6) is mesh-converged at r=6 (ADF-off k turns upward after r=3). The old README caption implied convergence. | Verify the map against the source; extend the ladder past r=6 (cluster) before quoting −134/−212 pcm vs VALKIN/PARCS. |
| L | `adf-gh200/` | Directory name promises GH200 data; only CPU records exist, the GH200 campaign was never run. | Run it or rename/annotate the directory. |
| L | ADF GPU-only tests (14 in the ADF files) | Skipped locally (no CUDA). | Include in the next GH200 full-suite run. |
