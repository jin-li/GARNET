# TWIGL 2D and Langenbuch/LMW 3D kinetics

The primary artifact is [vv-twigl-langenbuch.pdf](vv-twigl-langenbuch.pdf):
TWIGL static eigenvalue and step/ramp power against Hageman & Yasinsky
(mesh and time-step ladders, BE vs BDF2, Model-API path), and the Langenbuch
3D core: static k against FEMFFUSION's FE3 limit and the rod-bank transient on
20/10/5/2.5 cm cells against Smith (1979), first hand (mesh limit of the peak
1.7257 +- 0.0069; converged GARNET within -1.6 to -0.2 % of Smith's Table 6-13
reference, a Richardson-extrapolated CUBBOX trace good to ~1 %). The earlier
"unexplained 3 % gap" was against Smith's Table 6-10 QUANDRY run without the
rod-cusping adjustment (via Valavi et al. 2021), which Smith puts > 5 % off.
Specification checked against Smith's Appendix A4.5: one difference, the
top-reflector rod positions (fuel 1 rodded in Smith; reflector + rod here, as in
FEMFFUSION's input;
+15 pcm static, -0.6/-0.75 % in P at 20/30 s on 10 cm cells), see
`data/smith1979-composition-20261207.json` and the report section "Smith
(1979), first hand". Thesis: `dev-refs/Smith_1979_MIT_thesis_NuclE.pdf`
(local, not committed).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 20-30 min on one CPU thread)
```

- `run_cases.py [twigl] [langenbuch]` -> `data/twigl.json`, `data/langenbuch.json`
- `run_fine_mesh.py` (GH200, `slurm/stage_and_submit_langenbuch_fine.sh`) ->
  `data/fine-mesh-20261204/lmw-r{2,4,8}-dt{0.25,0.1}.json` + `PROVENANCE.txt`;
  `make_figures.py` writes the Richardson extrapolation to `richardson.json` there
- `data/test-pin-20261204.json`: values pinned in `test_langenbuch_transient_shape`
  and the deliberate-break results
- FEMFFUSION reference: `../garnet-vs-femffusion/data/reference/langenbuch3d.json`

Tests covered: `tests/benchmarks/test_twigl_langenbuch.py`, `tests/benchmarks/test_model_twigl.py`.

Static k: compare with FEMFFUSION's FE3 limit 0.999484 (same input, corners
excised); GARNET's ladder there is not asymptotic (-9.0 / -12.4 / -4.4 pcm at
5 / 2.5 / 1.25 cm, GH200, ../garnet-vs-femffusion). Transient: Smith's Table 6-13
reference is for his specification (fissile top-reflector rod positions), an
offset of about -0.6 to -0.75 % against GARNET's default; like for like is
`build_langenbuch(top_reflector_rods="fuel")`, converged run prepared
(`GARNET_LMW_TOP=fuel slurm/stage_and_submit_langenbuch_fine.sh`), not run.
