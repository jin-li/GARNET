"""One-group reflected slab against the exact transcendental eigenvalue and flux.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py      # seconds

Covers tests/benchmarks/test_reflected_slab.py with a longer ladder, the exact
flux shape (cos in the core, sinh in the reflector) and the Model-API route.
Writes data/slab.json.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

import garnet  # noqa: E402
from garnet import DiffusionEigenSolver  # noqa: E402
from garnet.benchmarks import (SLAB_CORE, SLAB_REFLECTOR, bare_k, build_reflected_slab,  # noqa: E402
                               reflected_k)

R = vv.Report(__file__)
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
A, B = 25.0, 20.0


def exact_flux(x, a=A, b=B):
    """Exact fundamental mode, continuous flux and current at x = a, phi(0) = 1."""
    Dc, Sac, nuSf = SLAB_CORE.diffusion[0], SLAB_CORE.sigma_a[0], SLAB_CORE.nu_sigma_f[0]
    Dr, Sar = SLAB_REFLECTOR.diffusion[0], SLAB_REFLECTOR.sigma_a[0]
    k = reflected_k(a=a, b=b)
    Bc = math.sqrt((nuSf / k - Sac) / Dc)
    L = math.sqrt(Dr / Sar)
    amp = math.cos(Bc * a) / math.sinh(b / L)
    return np.where(x <= a, np.cos(Bc * x), amp * np.sinh((a + b - x) / L)), Bc, L


rows = []
profiles = {}
for cells in (9, 18, 45, 90, 180, 360, 720, 1440):
    p = build_reflected_slab(cells=cells)
    with vv.Timer() as t:
        res = DiffusionEigenSolver(p.grid, p.materials, material_map=p.material_map, bc=p.bc,
                                   device="cpu").solve(**TIGHT)
    x = p.grid.cell_centers(0)
    phi = res.flux_numpy[0, :, 0, 0]
    ex, _, _ = exact_flux(x)
    # normalise both to unit L2 norm (the FV flux is cell-averaged; second order either way)
    phi_n = phi / np.sqrt(np.mean(phi ** 2))
    ex_n = ex / np.sqrt(np.mean(ex ** 2))
    rows.append(dict(cells=cells, h=p.grid.size[0] / cells, interface=p.core_half_width,
                     k=res.k_eff, k_ref=p.k_reference, err_pcm=(res.k_eff - p.k_reference) * 1e5,
                     flux_max_rel=float(np.max(np.abs(phi_n - ex_n)) / np.max(ex_n)),
                     outers=res.outer_iterations, seconds=t.s))
    if cells in (18, 90):
        profiles[cells] = dict(x=x.tolist(), phi=phi_n.tolist())
    print(f"cells={cells:5d} a={p.core_half_width:.3f} k={res.k_eff:.10f} "
          f"err={rows[-1]['err_pcm']:+.4f} pcm flux={rows[-1]['flux_max_rel']:.2e} {t.s:.2f}s", flush=True)

xf = np.linspace(0, A + B, 600)
exf, Bc, L = exact_flux(xf)
exact = dict(x=xf.tolist(), phi=(exf / np.sqrt(np.mean(exact_flux(np.linspace(0, A + B, 20001))[0] ** 2))).tolist(),
             Bc=Bc, L=L)

# Model API route and its agreement with the low-level solve
with vv.Timer() as t:
    k_model = (garnet.Model(size=(A + B,), cells=(90,)).fill(SLAB_CORE)
               .add_box(SLAB_REFLECTOR, x=(A, A + B)).set_boundary(x=("reflective", "zero-flux"))
               .steady(**TIGHT).k_eff)
p = build_reflected_slab(cells=90)
k_low = DiffusionEigenSolver(p.grid, p.materials, material_map=p.material_map, bc=p.bc,
                             device="cpu").solve(**TIGHT).k_eff
k_inf = SLAB_CORE.nu_sigma_f[0] / SLAB_CORE.sigma_a[0]
summary = dict(k_inf=k_inf, k_bare=bare_k(), k_reflected=reflected_k(),
               savings_pcm=(reflected_k() - bare_k()) * 1e5,
               k_model=k_model, k_low_90=k_low, model_seconds=t.s,
               core=dict(D=SLAB_CORE.diffusion[0], sa=SLAB_CORE.sigma_a[0], nsf=SLAB_CORE.nu_sigma_f[0]),
               reflector=dict(D=SLAB_REFLECTOR.diffusion[0], sa=SLAB_REFLECTOR.sigma_a[0]))
R.save_json("slab.json", dict(provenance=vv.provenance(), rows=rows, profiles=profiles, exact=exact,
                              summary=summary))
print(summary)
