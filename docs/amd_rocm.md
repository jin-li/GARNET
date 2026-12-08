# AMD GPUs (ROCm)

GARNET runs on AMD GPUs through CuPy's ROCm build. CuPy keeps the
`cupy.cuda` namespace on ROCm, so the same device code path serves both GPU
families; no solver has a separate AMD implementation.

## Install

On Linux x86_64 with a ROCm 7 runtime:

```bash
python -m pip install -e '.[rocm]'
python -c 'import cupy; assert cupy.cuda.runtime.is_hip; print(cupy.cuda.runtime.getDeviceCount())'
```

The `rocm` extra installs `cupy-rocm-7-0`. Install only one CuPy distribution
per environment: the CUDA and ROCm wheels provide the same `cupy` module. The
process needs read/write access to `/dev/kfd` and `/dev/dri/renderD*`; check
`rocminfo` in the same environment as Python, since containers and sandboxes can
hide the devices. Do not set `HSA_OVERRIDE_GFX_VERSION` to impersonate a
different GPU.

## Device selection

| `device=` | Meaning |
|---|---|
| `"auto"` | First GPU of either family if one is usable, otherwise the CPU |
| `"gpu"` | Any GPU; raises instead of falling back to the CPU |
| `"cuda"` | Requires a CUDA build of CuPy |
| `"rocm"` or `"hip"` | Requires a ROCm build of CuPy |
| `"cpu"` | NumPy/SciPy; never imports CuPy |

`garnet.backend.is_rocm(xp)` tells the two builds apart, and `device_name(xp)`
reports `rocm (cupy): <name>` or `cuda (cupy): <name>`.

## Validation

`examples/validate_rocm.py` checks an installation and writes a JSON report.
It solves small diffusion, SP3 and transient problems and an internally coupled
thermal case on the CPU and on the AMD GPU, with fused kernels off and on, and
compares k, normalized flux, power and temperature against explicit tolerances.
It also probes PCG graph capture, a CSR matrix-vector product, the SN and TriSN
DSA factories and TriSN level-sweep graphs. It exits non-zero unless the GPU
arrays are real HIP arrays and every required check passes:

```bash
python examples/validate_rocm.py --sizes 8 12 --output rocm-validation.json
```

Measured on an AMD Radeon 8060S (gfx1151) with ROCm 7.2, CuPy 14.2.0 and
Python 3.13: all seven required cases passed with fusion off and on. The
largest CPU/GPU differences were 2.2e-16 in k, 6.4e-14 in normalized flux
(relative L2), 3.4e-14 in transient power and 1.1e-12 K in temperature. With
fused kernels, PCG captured a graph once and replayed it; the result matched
direct PCG exactly. TriSN level-sweep graphs ran, and the CSR and DSA probes
matched their host results. The GPU-dependent tests (`test_backend.py`,
`test_gpu_paths.py`, `test_fused_kernels.py`, `test_cartesian_adf.py`) pass
on that GPU.

## Limits

- PCG graph capture needs fused kernels (`GARNET_FUSED` not set to `0`), an
  operator with `out=` and an allocation-free preconditioner. Otherwise the
  solver records the reason in `PCGWorkspace.graph_error` and runs the same
  iterations without a graph.
- CuPy lists sparse matrices among its ROCm limitations. Only the CSR product
  and the DSA factories above were checked; CPU sparse LU paths are unchanged.
- The first solve compiles kernels (seconds); later runs use CuPy's cache.
  Small problems are launch-bound and run faster on the CPU.
- Multi-GPU runs, preCICE coupling and large full-core transport were not
  validated on AMD hardware.
