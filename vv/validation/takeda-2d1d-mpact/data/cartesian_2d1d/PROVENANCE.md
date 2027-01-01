# Takeda model 1, Cartesian 2D/1D time-to-accuracy records

The 22 JSON files here are the unmodified records of one GH200 Slurm array.
`make_figures.py` reads them for the report's time-to-accuracy table
(`tables/cart_tta.tex`), the figure `figures/time_to_accuracy.pdf` and the number
macros that start with `cart` in `tables/numbers.tex`.

## Run

- **Job:** gmerlin7 array job **1397684** (tasks 0–11; each JSON also stores
  its own `SLURM_JOB_ID`), partition `gh-hourly`, host `gpu003`, one
  NVIDIA GH200 120GB per task (`CUDA_VISIBLE_DEVICES=0`), 2026-12-27
  19:07–19:11 CET (started and finished stamps of the records).
- **Code:** base commit **cce7debd8e867d37224b710ccff0b5dc49a9b9f4**
  (fix/review-2), plus the quarter-core change, review snapshot **tq-1**.
  The working tree's `garnet/` was copied when the array was submitted, so
  later edits could not reach the queued tasks.
  - The diff of `garnet/` against cce7deb is 4 files, +241/−47 lines:
    `cart_2d1d.py`, `_cmfd_2d1d.py`, `benchmarks/takeda.py`,
    `sn2d1d_stepper.py`.
  - The diff file `garnet-vs-base.diff` has sha256
    `efd0344a48a2908b78911ca0892000af6728b5e69df82cac38b377c71ad68155`.
  - sha256 of the four changed library files. They are identical to the tq-1
    snapshot and were stored in each node copy's `PROVENANCE.txt`:
    - `cart_2d1d.py` `25db78e80f631f32b1c8ed0df0c480e61caefb981be40cad901f1f3c4dd8e765`
    - `_cmfd_2d1d.py` `6133ffffa667da90fd812e0487b90f7716cd29aec0e2abbfb82d2cfaab1b1220`
    - `benchmarks/takeda.py` `203bafa7cdb0161aeff2474b48567c0f3cd55e65bd770e937782540a8e3cb7d3`
    - `sn2d1d_stepper.py` `ffbd76d1b2184657173bb6087440f6f2bd9f809bfb15eba62e467e960b476ed9`
  - Each JSON's `provenance` field is the node copy's record.
    `env.GARNET_SOURCE_COMMIT` is the base commit.
- **Driver:** `../../takeda_cart.py`, a copy of the script that ran
  (sha256 `2686eb9008a5f9c675569c240bbd1a94b99bab9e2606a45c29c1343a754c5b6e`).
  One process per configuration and closure:

      PYTHONPATH=<repo> GARNET_FUSED=1 OMP_NUM_THREADS=1 \
        python takeda_cart.py --label q-c2-h1.25-sp3 --case 2 --cells 4 \
        --quarter --axial sp3 --out 1-q-c2-h1.25-sp3.json

  `--cells` is the number of radial cells per 5 cm (h = 5 / cells cm). Leave out
  `--quarter` for the full core.
- **Versions:** Python 3.13.7 (aarch64), NumPy 2.3.2, SciPy 1.16.3,
  CuPy 13.6.0, PyAMG 5.4.1, CUDA runtime 12.9, driver 595.91.07.
- **Tests:** task 11 of the same array ran
  `tests/verification/test_takeda_quarter_core.py`, `test_cart_2d1d.py` and
  `test_cart_2d1d_fused.py` on the GPU: 73 tests, 0 failures.

## Settings

`garnet.cart_2d1d.CartSN2D1DSolver` on
`garnet.benchmarks.takeda.build_takeda1_cartesian(case, cells_per_5cm, dz=5,
quarter=...)`.
- Angular quadrature: `n_polar=4`, `n_azi=64`, which is MPACT's 4 polar × 16
  azimuths per octant. Diamond-difference planes.
- Axial solver: `axial_discretization="nodal"`, with `axial_solver`
  `"diffusion"` or `"sp3"`. The planes are 5 cm.
- CMFD: Wielandt, `cmfd_shift=0.03`, `cmfd_solver="mg"`, default
  `cmfd_options`. `device="gpu"`.
- Convergence: `solve(tol_k=1e-7, tol_source=1e-6, max_outer=300)`.
- Domain:
  - `quarter=True` is the benchmark's own domain, x, y, z in (0, 25) cm with
    reflective x = 0, y = 0 and z = 0 (`radial_bc` = reflective/vacuum on each
    axis). It is the domain MPACT ran, which Stimpson et al. call the
    "quarter core".
  - `quarter=False` is the full core, x, y, z in (−25, 25) cm, all faces
    vacuum. It has 8× the volume and cells, and the same k: Δk = 0.0000 pcm at
    every mesh.

## Timing protocol

Each process runs one untimed warm-up solve (CuPy compilation, AMG and LU
caches), then 3 timed solves, each on a fresh solver.
- `solve_s` is the wall time around `solve()`, up to `k` being read back to
  the host.
- `setup_s` is the solver constructor, timed separately (≤ 0.07 s here).
- `build_s` is the model build.
- `solve_median_s` and `solve_min_s` summarise the 3 timed runs.
- `wall_s` is the whole process, including imports, the warm-up and the
  three solves.
- `pool_end.total_bytes` is the CuPy memory pool at the end.
- `nvidia_smi_before` shows that no other process was on the GPU.

## Summary

From the repository root:

    python3 results/code-review-2026-12-15/takeda/cartesian/summarize_cart.py <run dir>

That script is outside the repository. `make_figures.py` computes the same table
from these files.

Mesh limit: Richardson extrapolation over the quarter core at h = 0.15625,
0.3125 and 0.625 cm. The observed order is 1.99. The limit is −727.7 pcm (SP3)
and −1228.8 pcm (diffusion).
