# **GARNET**♦️: A GPU-native Advanced Reactor Neutronics Toolkit

**GARNET**️ is a Python-based reactor physics solver for multigroup neutron diffusion and simplified transport (SPN/SDPN). It is a GPU-focused code; the employed methods are meant to simplify GPU implementation and optimise performance. The code is written with CuPy (CUDA Python) for GPU with an automatic numpy fallback for testing on CPU. The main application is homogenized full-core transient analysis.

GARNET was formerly called **NDgpu**; that name may still appear in saved
results and older reports. The Python package is now `garnet`.

The core solvers support:
- Cartesian and cylindrical r-z grids, body-fitted triangular meshes, and
  extruded triangular prisms; unstructured meshes for diffusion.
- Criticality and adjoint calculations with diffusion, SP1/3/5/7, and SDP1/2/3.
- SN transport on Cartesian, triangular/prism and 1-D spherical grids, hybrid
  SN/diffusion, and SN transients.
- Neutron kinetics, coupled thermal transients, and quasi-static acceleration.
- Frequency-domain neutron noise and first-order perturbation reactivity.
- SPH correction, including boundary discontinuity factors (hybrid SPH-DF),
  assembly discontinuity factors (ADF), pin-power reconstruction, and
  cross-section readers for Griffin and FEMFFUSION data.

## Built for GPU

- **Matrix-free stencils.** On structured grids, operators work directly with
  each cell and its neighbours, avoiding the cost of assembling and storing
  large sparse matrices.
- **Device-resident fields.** Fluxes, material data, and temperatures stay on
  the GPU during iterations, reducing transfers to and from the CPU.
- **CUDA kernel fusion.** Custom kernels combine small array operations into
  fewer GPU launches, reducing launch overhead and temporary arrays.
- **Neumann polynomial preconditioning.** The optional preconditioner uses a
  few cheap parallel passes to improve each solver correction. This can reduce
  iterations and global synchronizations: the pauses needed to combine results
  across the GPU.
- **Warm starts and adaptive tolerances.** Solves reuse previous solutions.
  Early iterations use looser accuracy targets, which tighten as the calculation
  converges. Working memory is reused too.

See the [GPU profiling and measurements](docs/gpu_kernel_optimization_plan.md)
for timings and hardware-dependent trade-offs. Users without access to GPU
hardware can test drive the [Google Colab notebooks](https://github.com/poncetma/GARNET/tree/main/notebooks).

## Install

Python 3.10 or later is required. From a checkout:

```bash
python -m pip install -e .              # CPU: NumPy and SciPy
python -m pip install -e '.[cuda12]'    # GPU: also install CuPy for CUDA 12
python -m pip install -e '.[rocm]'      # AMD GPU: CuPy for ROCm 7 (Linux x86_64)
```

Set `device="cpu"`, `"gpu"`, or `"auto"` on a solve. `auto` selects a GPU
when available and otherwise uses the CPU; `gpu` requires a working GPU (CUDA
or ROCm) and never falls back to the CPU. `"cuda"` and `"rocm"` (or `"hip"`)
additionally require that GPU family. See [AMD GPUs (ROCm)](docs/amd_rocm.md).

## Quickstart

A reflected two-group PWR quarter core: build it from materials and boxes,
solve it with diffusion and SP3, edit a material by name, and run a rod
withdrawal transient. This is [examples/quickstart.py](examples/quickstart.py);
it runs in about 7 s on a laptop CPU (`python examples/quickstart.py --device cpu`).

```python
import numpy as np

from garnet import Kinetics, Material, Model

device = "auto"  # GPU if CuPy finds one, else CPU

# 1. Materials: two-group constants (cm, 1/cm), scattering is from -> to.
B2 = 0.8e-4  # axial buckling of the 2-D IAEA problem, applied as D * B2


def two_group(name, d, sa, nsf2, s12):
    d = np.array(d)
    return Material(name=name, diffusion=d, sigma_a=np.array(sa) + d * B2,
                    nu_sigma_f=[0.0, nsf2], sigma_s=[[0.0, s12], [0.0, 0.0]])


outer = two_group("outer fuel", [1.5, 0.4], [0.010, 0.080], 0.135, 0.02)
inner = outer.replace(name="inner fuel", sigma_a=outer.sigma_a + [0.0, 0.005])
rodded = outer.replace(name="rodded fuel", sigma_a=outer.sigma_a + [0.0, 0.050])
reflector = two_group("reflector", [2.0, 0.3], [0.0, 0.010], 0.0, 0.04)

# 2. Geometry: quarter core, 170 x 170 cm in 5 cm cells, painted box by box
#    (later boxes overwrite earlier ones). Reflective on the symmetry planes.
core = (Model(size=(170, 170), cells=(34, 34))
        .fill(reflector)
        .add_box(outer, x=(0, 130), y=(0, 110))
        .add_box(outer, x=(0, 110), y=(0, 130))
        .add_box(inner, x=(0, 90), y=(0, 90))
        .add_box(rodded, x=(0, 10), y=(0, 10))      # centre rod (a quarter of it)
        .add_box(rodded, x=(70, 90), y=(0, 10))     # rod bank on the axes
        .add_box(rodded, x=(0, 10), y=(70, 90))
        .add_box(rodded, x=(50, 70), y=(50, 70))    # diagonal rod
        .set_boundary("vacuum", x=("reflective", "vacuum"), y=("reflective", "vacuum")))

# 3. Steady state: printing the result gives k, the neutron balance and
#    per-material power. Arrays are plain NumPy.
steady = core.steady(device=device)
print(steady)
q = steady.power_density(total_power=1e6)           # W/cm3 for 1 MW in this 1 cm slice
fuel = q > 0
print(f"power peaking (5 cm cells): {q.max() / q[fuel].mean():.3f}")

# 4. Same core with SP3 transport, and the adjoint (importance) solution.
sp3 = core.steady(method="sp3", device=device)
adjoint = core.steady(adjoint=True, device=device)
print(f"diffusion k = {steady.k_eff:.6f}, SP3 k = {sp3.k_eff:.6f} "
      f"({1e5 * (sp3.k_eff - steady.k_eff):+.1f} pcm), adjoint k = {adjoint.k_eff:.6f}")

# 5. Edit by name: pull every rod (rodded fuel becomes outer fuel). The
#    geometry is shared; only the material changes.
rods_out = core.with_materials({"rodded fuel": outer.replace(name="rodded fuel")})
k_out = rods_out.steady(device=device).k_eff
worth = 1e5 * (1 / steady.k_eff - 1 / k_out)
print(f"bank worth: {worth:.0f} pcm")

# 6. Kinetics and a transient: withdraw 10 % of the bank worth over 0.5 s,
#    starting from the critical (k-scaled) steady state.
core.set_kinetics(Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08]))
ramp = lambda t: min(t / 0.5, 1.0)


def materials_at(t):
    extra = (1 - 0.1 * ramp(t)) * (rodded.sigma_a - outer.sigma_a)
    return {"rodded fuel": rodded.replace(sigma_a=outer.sigma_a + extra)}


tr = core.transient(t_end=2.0, dt=0.02, materials_at=materials_at,
                    initial_steady=steady, device=device)
print(tr)
print(f"P(0.5 s) = {tr.power_at(0.5):.3f} P0, P(2 s) = {tr.final_power:.3f} P0")
```

Abridged output (CPU):

```text
  k_eff       : 1.037525
  status      : converged in 22 outer / 288 inner iterations, 0.02 s
  material           volume   fission
    reflector        42.9%      0.0%
    outer fuel       29.1%     53.9%
    inner fuel       24.9%     43.2%
    rodded fuel       3.1%      2.9%
power peaking (5 cm cells): 1.376
diffusion k = 1.037525, SP3 k = 1.038349 (+82.4 pcm), adjoint k = 1.037526
bank worth: 2093 pcm
  time span            : 0 -> 2 s, 100 steps (backward-euler), 4.09 s on cpu (numpy)
    trace     :    ▁▂▂▃▃▄▄▅▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇█
P(0.5 s) = 1.170 P0, P(2 s) = 1.199 P0
```

The data are the 2-D IAEA benchmark's two-group constants on a simplified
layout, so k_eff is not the benchmark value. The transient starts from the
critical state (fission source divided by k0) and withdraws 10 % of the bank
worth, about 0.3 $, over 0.5 s.

Use `Model` for Cartesian geometry, `CylindricalModel` for r-z,
`HexLattice.build()` → `TriReactor` for hexagonal or prismatic cores, and
`MeshModel` for an existing unstructured mesh. The
[user guide](docs/user_guide.md) walks through materials, geometry,
SPH data, moving control drums, and coupled calculations.

## Documentation

- [User guide](docs/user_guide.md), [model API reference](docs/model_api.md), and [API audit](docs/api_audit.md).
- [Transient and r-z workflows](docs/transient_api.md): timed controls, adaptive BDF, progress callbacks, and reusable results.
- [Thermal coupling](docs/coupling.md): conduction, feedback, energy balance,
  and preCICE integration.
- [Theory report](docs/theory/garnet-theory.pdf): equations, finite-volume
  discretization, eigenvalue and transient algorithms, with recomputed
  verification and validation ([LaTeX source and data](docs/theory/)).
- [Examples](examples/) and a [GPU walkthrough](notebooks/colab_coupled_transient_gpu_latest.ipynb).

## Verification and validation
**Start here: [vv/README.md](vv/README.md)** lists every V&V record (data, scripts and PDF report), sorted by the kind of reference it is compared with, with links to the covering tests.

**GARNET** code is AI generated. For that reason, there is greater emphasis on V&V and regression testing. Results of major test cases are examined with human eyes. 

The test suite covers analytic solutions, spatial and
temporal convergence, conservation, and published reactor benchmarks. The
[V&V report](docs/verification_validation.md) maps each core feature to its
tests, states the acceptance criteria, and records dated CPU results.
Comparisons with numerical references (analytic solutions, other codes,
published deterministic results, self-convergence) are *verification*;
*validation* is reserved for experiments and Monte Carlo references.

**Verification**

| Evidence | Report or study |
|---|---|
| Diffusion, SPN/SDPN, S_N, mesh convergence, adjoints, and SPH | [Core numerical verification](docs/verification_validation.md#core-numerical-verification) · [analytic records](vv/README.md#verification-analytic-exact-and-self-convergence) |
| BIBLIS, IAEA-3D, VVER-440, TWIGL, Langenbuch, ANL kinetics, C5G7-TD, and noise (code-to-code) | [Reactor benchmark comparisons](docs/verification_validation.md#reactor-benchmark-comparisons) · [benchmark records](vv/README.md#verification-code-to-code-reactor-benchmarks) |
| Conduction, feedback, energy balance, and coupling | [Thermal and coupling checks](docs/verification_validation.md#thermal-and-coupling-checks) · [coupling records](vv/README.md#verification-coupling-and-multiphysics) |
| Adaptive BDF, LRA-2D accuracy, and matched-error cost | [Rendered study (PDF)](vv/verification/code-to-code/lra2d-adaptive-bdf/lra2d-adaptive-bdf.pdf) · [data and reproduction](vv/verification/code-to-code/lra2d-adaptive-bdf/) |
| 2D/1D transport on Takeda model 1 against MPACT on equal terms | [Rendered study (PDF)](vv/validation/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf) · [data and reproduction](vv/validation/takeda-2d1d-mpact/) |
| 3-D HP-MR guarded quasi-static transients on GH200 | [Accuracy study and recorded results](vv/studies/hpmr-iqs-gh200/) |
| T4 GPU accuracy and performance | [3-D transient study](vv/studies/transient-acceleration/step-08a-adaptive-bdf-gpu-readiness.md) · [optimization studies](vv/studies/transient-acceleration/) |
| SPH equivalence for control-drum cores (HP-MR) | [SPH audit](docs/qa/sph_audit_2026-11-13.md) · [SPH record (PDF)](vv/verification/code-to-code/hpmr-sph/hpmr-sph.pdf) |
| October 2026 code audit: findings, fixes, moved results, and open items | [Audit note](docs/qa/code_audit_2026-10-28.md) · [summary in the V&V report](docs/verification_validation.md#core-solver-code-audit) |

**Validation** (Monte Carlo or experiment; [details](tests/validation/README.md))

| Evidence | Report or study |
|---|---|
| OECD/NEA C5G7: k against MCNP/OpenMC (1.18655), pin powers against the NEA MCNP solution | [SP_N/SDP_N study (PDF)](vv/validation/carreno2024-sdpn/carreno2024-sdpn.pdf) · [test](tests/validation/test_c5g7.py) |
| Godiva critical sphere (k = 1.000) with GeN-Foam's S_N data | [Godiva study (PDF)](vv/validation/godiva-genfoam/godiva-genfoam.pdf) |
| Takeda model 1 against the Takeda–Ikeda Monte Carlo eigenvalues (2D/1D transport) | [Takeda study (PDF)](vv/validation/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf) |

These checks cover the numerical methods and the stated benchmark models.
HP-MR demonstration cross sections and homogenization choices still need
assessment for a new design; the reports distinguish these from solver error.
GPU results are tied to the hardware and workloads used in each study.

To run the tests:

```bash
python -m pip install -e '.[test]'
python -m pytest tests                 # regular suite; excludes slow cases
python -m pytest tests -o addopts=     # include the expensive full-core cases
python -m pytest tests/legacy --run-legacy  # preserved pre-API tests
```

Optional tests require CUDA, preCICE, or external reference files. See the
[V&V report](docs/verification_validation.md#reproducing-the-checks) for setup
and the [test layout](tests/README.md) for the split into verification
(exact references), benchmarks (code-to-code/analytic benchmark verification)
and validation (Monte Carlo or experiment).

Licensed under the [Apache v2.0 license](LICENSE).

## References

Key sources for the formulations and numerical methods:

- **SDPN:** A. Carreño, A. Vidal-Ferràndiz, D. Ginestar and G. Verdú (2024),
  [Development of a diffusive simplified double PN approximation to the neutron transport equation](https://doi.org/10.1016/j.anucene.2024.110675).
  *Annals of Nuclear Energy* **207**, 110675. SDPN equations, coefficient tables,
  and boundary conditions.
- **SP3:** P. S. Brantley and E. W. Larsen (2000),
  [The Simplified P3 Approximation](https://doi.org/10.13182/NSE134-01).
  *Nuclear Science and Engineering* **134**, 1–21. Two-moment formulation and
  Marshak boundary conditions.
- **GPU diffusion and preconditioning:** Y. E et al. (2017),
  [Development of a GPU-accelerated 3D neutron dynamics code for PB-FHR](https://doi.org/10.1016/j.nucengdes.2017.04.001).
  *Nuclear Engineering and Design* **320**, 88–102. Fine-mesh finite volumes
  and Neumann-polynomial preconditioned CG on GPU.
- **SPH equivalence:** V. Labouré et al. (2019),
  [Hybrid super homogenization and discontinuity factor method for continuous finite element diffusion](https://doi.org/10.1016/j.anucene.2019.01.003).
  *Annals of Nuclear Energy* **128**, 443–454. Reaction-rate/leakage equivalence
  and SPH normalization, adapted here to finite volumes.
- **Diffusion transients:** A. Cherezov, A. Vasiliev and H. Ferroukhi (2025),
  [Application of Backward Differential Formula and Anderson’s method for multigroup diffusion transient equation](https://doi.org/10.1016/j.anucene.2024.110837).
  *Annals of Nuclear Energy* **210**, 110837. BDF integration, multigroup
  iteration, and transient benchmark comparisons.
- **Quasi-static kinetics:** J. Devooght and E. Mund (1980),
  [Generalized Quasi-Static Method for Nuclear Reactor Space-Time Kinetics](https://doi.org/10.13182/NSE80-A19288).
  *Nuclear Science and Engineering* **76**, 10–17. Background for flux
  amplitude/shape factorization; GARNET uses a single amplitude.
- **Anderson acceleration:** H. F. Walker and P. Ni (2011),
  [Anderson Acceleration for Fixed-Point Iterations](https://doi.org/10.1137/10078356X).
  *SIAM Journal on Numerical Analysis* **49**, 1715–1735. The least-squares
  mixing form used for SPH and coupled fixed-point solves.
- **Flexible Krylov solves:** Y. Saad (1993),
  [A Flexible Inner-Outer Preconditioned GMRES Algorithm](https://doi.org/10.1137/0914028).
  *SIAM Journal on Scientific Computing* **14**, 461–469. FGMRES with variable
  inner preconditioning for coupled energy-group systems.
