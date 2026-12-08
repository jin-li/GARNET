"""Overhead of the model API against the raw solver call it wraps (plan PP).

For each case the model path (``problem.to_model().steady(...)``) and the raw
path (the solver class on the same arrays) run with the same tolerances; the
script reports the best of ``--repeat`` wall times, the overhead, the part of
it spent building the result (report, diagnostics, copies), and checks that
k and flux agree bit for bit.

    python tools/assess_api_overhead.py [--device cpu] [--size small|large] [--repeat 3]

Writes one JSON line per row (prefix ``ROW``) and a table. Accuracy and cost
are reported together, as the benchmark protocol asks.
"""

import argparse
import json
import time

import numpy as np

from garnet import DiffusionEigenSolver, HexLattice, Material, PWR_TWO_GROUP
from garnet.backend import get_backend, synchronize
from garnet.benchmarks.c5g7 import build_c5g7_2d
from garnet.benchmarks.hpmr import build_hpmr2d, build_hpmr3d
from garnet.mesh import UnstructuredDiffusionSolver
from garnet.tri import TriDiffusionEigenSolver

REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]
SIZES = {"small": dict(c5g7=[2, 4], hpmr=[4, 8], hpmr3d=[(2, 20)], mesh=[4, 8], lattice=[4, 8]),
         "large": dict(c5g7=[8, 16], hpmr=[16, 32], hpmr3d=[(4, 40), (8, 40)],
                       mesh=[16, 32], lattice=[16, 32])}


def _lattice(refine):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in CORNERS:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 30.0)
    return lat


def cases(size, device):
    """(name, size label, cells, model_call, raw_call) per row; each call
    returns an object with k_eff and a flux."""
    sz = SIZES[size]
    for s in sz["c5g7"]:
        p = build_c5g7_2d(cells_per_pin=s, pin_resolved=True)
        model = p.to_model()
        yield ("C5G7 pin-resolved, Model", f"{s} cells/pin", p.grid.n_cells if hasattr(p.grid, "n_cells")
               else int(np.prod(p.grid.shape)),
               lambda m=model: m.steady(device=device, **TOL),
               lambda p=p: DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                                                mix_material=p.mix_material, mix_weight=p.mix_weight,
                                                device=device).solve(**TOL))
    for r in sz["hpmr"]:
        p = build_hpmr2d(refine=r, drum_angle_deg=30.0, absorber="polar")
        core = p.to_model()
        yield ("HP-MR 2-D, TriReactor", f"refine {r}", int(p.active.sum()),
               lambda c=core: c.steady(device=device, **TOL),
               lambda p=p: _tri_raw(p, device))
    for r, nz in sz["hpmr3d"]:
        p = build_hpmr3d(refine=r, nz=nz, drum_angle_deg=30.0, absorber="polar")
        core = p.to_model()
        yield ("HP-MR 3-D, TriReactor", f"refine {r}, nz {nz}", int(p.active.sum()),
               lambda c=core: c.steady(device=device, **TOL),
               lambda p=p: _tri_raw(p, device))
    for r in sz["mesh"]:
        q = _lattice(r).build_mesh(levels=1)
        mm = q.to_model()
        yield ("drum-band mesh, MeshModel", f"refine {r}, levels 1", q.mesh.n_cells,
               lambda m=mm: m.steady(device=device, **TOL),
               lambda q=q: UnstructuredDiffusionSolver(q.mesh, *q.solver_materials(),
                                                       alpha_boundary=q.alpha_boundary,
                                                       device=device).solve(**TOL))
    for r in sz["lattice"]:
        lat = _lattice(r)
        built = lat.build()
        yield ("HexLattice.steady (rebuilds)", f"refine {r}", int(built.active.sum()),
               lambda lat=lat: lat.steady(device=device, **TOL),
               lambda b=built: _tri_raw(b, device))


def _tri_raw(p, device):
    return TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                   mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                   mix_weight=p.mix_weight, device=device).solve(**TOL)


def best_time(call, repeat, xp):
    best, out = np.inf, None
    for _ in range(repeat):
        synchronize(xp)
        t0 = time.perf_counter()
        out = call()
        synchronize(xp)
        best = min(best, time.perf_counter() - t0)
    return best, out


def result_time(result, repeat):
    """Time to rebuild the result object alone, from the raw solver result."""
    model = result.model
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        model._wrap_result(result.raw, result.method) if hasattr(model, "_wrap_result") else None
        best = min(best, time.perf_counter() - t0)
    return best if hasattr(model, "_wrap_result") else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", default="small", choices=sorted(SIZES))
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    xp = get_backend(args.device)
    print(f"{'case':30} {'size':18} {'cells':>9} {'raw s':>8} {'model s':>8} "
          f"{'overhead':>14} {'result s':>9} {'dk':>8} {'flux':>8}")
    for name, label, cells, model_call, raw_call in cases(args.size, args.device):
        t_raw, raw = best_time(raw_call, args.repeat, xp)
        t_mod, res = best_time(model_call, args.repeat, xp)
        t_res = result_time(res, args.repeat)
        raw_flux = np.asarray(raw.flux_numpy if hasattr(raw, "flux_numpy") else raw.flux)
        dk = abs(res.k_eff - raw.k_eff)
        dflux = float(np.abs(res.flux.reshape(-1) - raw_flux.reshape(-1)).max()
                      / np.abs(raw_flux).max())
        over = t_mod - t_raw
        row = dict(case=name, size=label, cells=cells, device=args.device, raw_s=t_raw,
                   model_s=t_mod, overhead_s=over, overhead_pct=100 * over / t_raw,
                   result_s=t_res, dk=dk, dflux_rel=dflux, k=res.k_eff)
        print("ROW " + json.dumps(row))
        print(f"{name:30} {label:18} {cells:>9,} {t_raw:>8.3f} {t_mod:>8.3f} "
              f"{over:>+7.3f} {100 * over / t_raw:>+5.1f}% {t_res:>9.4f} {dk:>8.1e} {dflux:>8.1e}",
              flush=True)


TOL = dict(tol_k=1e-8, tol_source=1e-7)

if __name__ == "__main__":
    main()
