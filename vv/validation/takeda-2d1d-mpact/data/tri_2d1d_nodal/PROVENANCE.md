# Takeda model 1, triangular 2D/1D with the nodal axial solver: timing records

The 8 JSON files here are the unmodified records of one GH200 Slurm array.
They record the triangle rows of `docs/sn_2d1d_solver.md` ("Takeda model 1 at
5 cm planes", "GARNET against MPACT on equal terms") that were December 2026
runs with no stored record. `make_figures.py` does not read them, and the
report does not quote these rows.

## Run

- **Job:** gmerlin7 array job **1401752** (tasks 0–7; each JSON also stores
  its own `SLURM_JOB_ID`), partition `gh-hourly`, host `gpu003`, one
  NVIDIA GH200 120GB per task (`CUDA_VISIBLE_DEVICES=0`), 2026-12-27
  21:40–21:49 CET.
  - Up to four tasks ran at the same time, each on its own GPU of the node
    (PCI buses 0009, 0019, 0029, 0039 in the task logs).
  - `nvidia-smi` before each task showed no other process on its GPU.
- **Code:** commit **aa49e127eca500d673eaaea649c83767966d2125** (`main`).
  Each task ran on a `git archive` copy of that commit's `garnet/`, so
  working-tree edits could not reach it. Each JSON's `provenance` field is
  the node copy's record, and `env.GARNET_SOURCE_COMMIT` is the commit.
- **Driver:** `takeda_tri_record.py` in this directory, a copy of the script
  that ran (sha256
  `9b4a315010c01374eef61fbbba73c0dcfa0d9fd837b8beb15936f6ef909990f3`).
  - It is the driver of job 1395263 (`takeda_ab.py`, the same solver call).
  - It adds, per solve, the region fluxes and their errors against
    `REFERENCE_FLUX_CASE2` (case 2), the CuPy pool bytes after the solve and
    the process max RSS.
  - `tasks.tsv` lists each task's label, commit and arguments:

        PYTHONPATH=<garnet copy> GARNET_FUSED=1 OMP_NUM_THREADS=1 \
          python takeda_tri_record.py --label c2-n20-dz5-sp3 --case 2 --n 20 \
          --dz 5 --repeat 3 --budget 1800 --out 0-c2-n20-dz5-sp3.json

- **Versions:** Python 3.13.7 (aarch64), NumPy 2.3.2, SciPy 1.16.3,
  CuPy 13.6.0, PyAMG 5.4.1, NVIDIA driver 595.91.07.

## Settings

`garnet.sn_2d1d.TriSN2D1DSolver` on
`garnet.benchmarks.takeda.build_takeda1(case, n_per_5cm=n, dz=dz)`, the full
core on the blended triangular mesh.
- Angular quadrature and planes: `n_polar=4`, `n_azi=64`, `scheme="scb"`,
  `sweep="fused"`, `engine="levels"`.
- Axial solver: `axial_discretization="nodal"`, `axial_bc="vacuum"`, with
  `axial_solver` `"sp3"` (default) or `"diffusion"` (`--set`).
- CMFD: Wielandt, `cmfd_solver="mg"`, default options. Task 2 sets
  `cmfd_options={"group_solve": "bicgstab"}`. `device="gpu"`.
- Convergence: `solve(tol_k=1e-7, tol_source=1e-6, max_outer=300)`.

| task | case | n | dz (cm) | axial | CMFD group solves |
|---|---|---|---|---|---|
| 0 | 2 | 20 | 5 | SP3 | V-cycle |
| 1 | 2 | 20 | 5 | diffusion | V-cycle |
| 2 | 2 | 20 | 5 | diffusion | BiCGStab |
| 3 | 2 | 10 | 5 | diffusion | V-cycle |
| 4 | 2 | 10 | 5 | SP3 | V-cycle |
| 5 | 2 | 10 | 2.5 | diffusion | V-cycle |
| 6 | 2 | 10 | 2.5 | SP3 | V-cycle |
| 7 | 1 | 10 | 5 | diffusion | V-cycle |

## Timing protocol

Each process runs one untimed warm-up solve (`runs[0]`, `warm: true`; CuPy
compilation, AMG caches), then 3 timed solves, each on a fresh solver.
- `solve_s` is the wall time around `solve()`, up to `k` being read back to
  the host.
- `setup_s` is the solver constructor (≤ 2.3 s), timed separately.
- `build_s` is the model build (≤ 3.7 s).
- `timings` splits the solve: `planes`, `cmfd_power` (the CMFD eigensolve),
  `current_sweeps`, ...
- `solve_median_s`, `solve_range_s` and `k_spread` summarise the 3 timed
  solves. `k_spread` is ≤ 3.3e-12 in every task.
- `pool_after_solve.total_bytes` is the CuPy pool after each solve.
  - The docs quote it after the first solve of the process (the warm-up), in
    GiB. That is the measure the December figures used, and it reproduces
    them (12.6 GiB for n = 20 SP3).
  - Later solves build a fresh solver while the pool still caches the
    previous one's blocks, so the pool grows to about twice that.
    `pool_max_total_bytes` is that maximum, not one solve's footprint.

## Summary

From the repository root (the script is outside the repository):

    python3 results/code-review-2026-12-15/takeda/summarize_bisect.py <run dir>

| task | Δk (pcm) | outers | solve median (range), s | CMFD (s) | planes (s) | GiB |
|---|---|---|---|---|---|---|
| 0 c2 n20 dz5 SP3 | −786.3 | 9 | 79.3 (78.9–79.7) | 42.8–43.5 | 22.3–22.4 | 12.6 |
| 1 c2 n20 dz5 diffusion | −1287.7 | 10 | 91.7 (91.7–92.6) | 51.9–53.0 | 25.6–25.8 | 11.7 |
| 2 c2 n20 dz5 diffusion, BiCGStab | −1287.7 | 10 | 75.7 (74.7–75.7) | 36.1–37.4 | 25.5–25.8 | 11.8 |
| 3 c2 n10 dz5 diffusion | −1383.6 | 9 | 21.5 (21.5–21.8) | 11.1–11.4 | 6.1–6.2 | 2.9 |
| 4 c2 n10 dz5 SP3 | −880.7 | 9 | 21.4 (21.3–21.8) | 11.2–11.6 | 5.8 | 3.1 |
| 5 c2 n10 dz2.5 diffusion | −1389.2 | 10 | 33.6 (33.5–33.8) | 13.2–13.5 | 13.6–13.7 | 5.9 |
| 6 c2 n10 dz2.5 SP3 | −879.4 | 10 | 34.0 (32.7–34.7) | 12.5–13.9 | 13.2–13.6 | 6.3 |
| 7 c1 n10 dz5 diffusion | −2665.7 | 11 | 38.0 (35.3–38.1) | 19.7–21.6 | 11.1–11.5 | 2.9 |

Δk is against the benchmark reference k (`REFERENCE_K`). Every k equals the
value the docs gave for the December runs.
