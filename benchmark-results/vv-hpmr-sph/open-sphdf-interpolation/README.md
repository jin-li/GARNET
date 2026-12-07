# OPEN: SPH-DF tables in drum angle (HP-MR), identity test and 5-degree check — parked 2026-12-07

Status: **not finished, parked on purpose** (user, 2026-12-07). Tracked as the
first item of "Open investigations" in
[`../../vv-common/REVIEW_QUEUE.md`](../../vv-common/REVIEW_QUEUE.md).
Nothing here is a result yet; these are the scratch scripts and logs of the
first look, kept so the work can resume without redoing it.

## What is known

**Context (added 2026-12-07, read first).** The spacings tested below are 45 deg
(22.5 from 0/45) and 180 deg (45 from 0/180), because only those tables
existed. The control-drums skill (section 4.5, from the November audit)
already records that coarse tables fail with the sector zoning: 5 deg tables
keep k within 38 pcm and pin RMS 0.22 %, 10 deg give 121 pcm, 30 deg 670 pcm,
the error coming from the drum-sector cross sections. So the numbers below are
consistent with that and are not a new failure of SPH-DF. What is new: at
these coarse spacings SPH-DF also loses to no equivalence in k. The open
question is whether SPH-DF beats no equivalence at the recommended 5 deg
spacing on x86 tables with the fixed zoning.

1. **At 45/180 deg spacing, interpolated SPH-DF is worse in k than no equivalence.** Linear
   interpolation of the SPH-DF tables (zone constants, SPH factors `mu`,
   boundary factors `gamma`, per-group form functions) between table angles,
   node `local:4:1:polar`, sector zoning `SPH_DRUM_SECTORS=8 SPH_OUTER_BE=1
   SPH_SECTOR_ALIGN=1`, against the refine-16 net S_N reference:

   | target | SPH-DF + form | SPH-DF, f = 1 | no equivalence |
   |---|---|---|---|
   | 22.5 deg from 0/45 | -446 pcm, asm 7.8 %, pin RMS 8.0 %, max 40.8 % | -446, 8.2, 10.7, 46.9 | +346, 9.7, 10.1, 40.7 |
   | 45 deg from 0/180 | -1238 pcm, 13.8, 19.4, 167 | -1238, 14.2, 19.2, 155 | -510, 15.5, 19.1, 153 |

   Measured with the GH200 tables in the old zoning (`sphdf_eval.log`); the
   identity error of those tables (below, <= 14 pcm) is small next to this.
   `tools/assess_sph_df_tables.py` itself notes -248..-652 pcm at 30 deg
   spacing for this method (2026-11-18). Every deliberate break of a would-be
   interpolation test was weak (< 3x): weight w -> 1-w is a no-op at the
   22.5 midpoint; factors not interpolated ~1.1x; form functions dropped
   1.3x on pin RMS; nearest table 2.7x on pin max. No test was written: it
   could only pin a poor result.

2. **Round-off tie in the drum-sector zoning (fixed).** 48 drum-ring cells per
   angle lay exactly on an aligned sector boundary and were assigned by libm
   round-off, which differs between aarch64 (GH200) and x86; GH200 tables then
   missed their own reference on x86 by -2.9 pcm (22.5) / -14.1 pcm (45).
   Fixed in `garnet/equivalence.py` (`_SECTOR_TIE`, commit a0c7a36), with
   `test_drum_sector_assignment_is_not_decided_by_round_off`. x86 tables made
   locally with the fix reproduce their reference exactly (-0.000 pcm, 0 %).

## Data

- GH200 tables (old zoning, aarch64): `results/hpmr-pin-ref/sphdf/sphdf_{0,22.5,45,180}.npz`
  (jobs 638297-638300, request 0053).
- x86 tables with the fix: `results/hpmr-pin-ref/sphdf-cpu/sphdf_{0,22.5,45,180}.npz`
  (merlin7 jobs 11930793-11930796, request 0055; `.done` markers next to them).
  Local copies of 22.5/45 made before that: `results/followups-20261207/pinref/sphdf-cpu/`.
- S_N references (net, refine 16) at 0/22.5/45/180 and asym1:
  `results/hpmr-pin-ref/out/` and, reduced, `garnet/benchmarks/data/hpmr_pin_power_sn_r16_net.npz`.
- Scripts here: `sphdf_eval.py` (node path, `SphDfNode`, ~10 s per solve),
  `sphdf_eval2.py` (the test's path, `SphDfTable` + `MeshDiffusionEigenSolver`,
  ~60 s per solve); `sphdf_eval.log/json` = the table above;
  `generate-cpu-local-22.5-45.log` = the local x86 generation.

## To resume

1. Check the four x86 jobs ended with status 0, then copy the tables into the
   repo: `python tools/vendor_hpmr_pin_power_references.py sphdf results/hpmr-pin-ref/sphdf-cpu`
   (writes `garnet/benchmarks/data/hpmr_sphdf_tables_r16_net.npz`;
   `hpmr_sphdf_table()` raises until it exists).
2. Add the identity test (a table at its own angle reproduces its reference
   k and pins) to `tests/verification/test_hpmr_assembly_pin_power.py`; mark
   it slow or use the `SphDfNode` path (the mesh path is ~60 s per solve).
3. Re-measure interpolation at the spacing the skill recommends (5 deg,
   or the tool's 7.5 deg grid; needs S_N references at the table midpoints,
   a GH200 job), on x86 tables with the fixed zoning, against no
   equivalence too; `tools/assess_sph_df_tables.py attribute` to see which
   quantity carries the error. If SPH-DF still loses to no equivalence at
   5 deg, that is a real finding.
4. Then decide what the drum-angle tables in the control-drums workflow should
   use, and only then write an interpolation test with breaks that fail by > 3x.
