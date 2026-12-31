"""Mesh-refinement ladders and exact invariants behind the analytic diffusion tests.

    OMP_NUM_THREADS=4 PYTHONPATH=../../../.. python run_cases.py      # ~5-10 min on CPU

Covers tests/verification/test_diffusion_analytic.py, test_sp3_analytic.py,
test_cylindrical.py, test_tri_prisms.py, test_mesh_skewed.py,
test_unstructured_mesh.py and test_conduction.py, extended to longer ladders.
Writes data/ladders.json, data/invariants.json, data/conduction.json.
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

from garnet import (DiffusionEigenSolver, Grid, ONE_GROUP_DEMO, PWR_TWO_GROUP,  # noqa: E402
                    CylindricalModel, Material, SP3UEigenSolver, k_bare_box, k_bare_box_sp3,
                    k_from_buckling, k_infinite)
from garnet.mesh import UnstructuredDiffusionSolver  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver, TriGrid  # noqa: E402
from tests.verification import test_conduction as tc  # noqa: E402
from tests.verification import test_mesh_skewed as tsk  # noqa: E402
from tests.verification import test_unstructured_mesh as tun  # noqa: E402

R = vv.Report(__file__)
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
BOX = (90.0, 90.0, 90.0)


def ladder(name, label, ns, h_of_n, k_exact, solve, extra=None):
    rows = []
    for n in ns:
        with vv.Timer() as t:
            k = solve(n)
        rows.append(dict(n=n, h=h_of_n(n), k=k, err_pcm=(k - k_exact) * 1e5, seconds=t.s))
        print(f"  {name:22s} n={n:4d} k={k:.8f} err={rows[-1]['err_pcm']:+9.3f} pcm  {t.s:6.1f}s",
              flush=True)
    out = dict(name=name, label=label, k_exact=k_exact, rows=rows)
    out.update(extra or {})
    return out


def cart(mat, solver_cls=DiffusionEigenSolver):
    def solve(n):
        res = solver_cls(Grid(shape=(n, n, n), size=BOX), mat, device="cpu").solve(**TIGHT)
        assert res.converged
        return res.k_eff
    return solve


# ------------------------------------------------------------- k ladders
L = []
L.append(ladder("cart_1g", "Cartesian 3D, 1 group, diffusion", (8, 16, 32, 64), lambda n: 90 / n,
                k_bare_box(ONE_GROUP_DEMO, BOX), cart(ONE_GROUP_DEMO)))
L.append(ladder("cart_2g", "Cartesian 3D, 2 groups, diffusion", (8, 16, 32, 64), lambda n: 90 / n,
                k_bare_box(PWR_TWO_GROUP, BOX), cart(PWR_TWO_GROUP)))
L.append(ladder("sp3_1g", "Cartesian 3D, 1 group, SP$_3$", (8, 16, 32, 48), lambda n: 90 / n,
                k_bare_box_sp3(ONE_GROUP_DEMO, BOX), cart(ONE_GROUP_DEMO, SP3UEigenSolver)))
L.append(ladder("sp3_2g", "Cartesian 3D, 2 groups, SP$_3$", (8, 16, 32, 48), lambda n: 90 / n,
                k_bare_box_sp3(PWR_TWO_GROUP, BOX), cart(PWR_TWO_GROUP, SP3UEigenSolver)))

CYL_MAT = Material(diffusion=[1.3], sigma_a=[0.030], nu_sigma_f=[0.035])
RC, HC, J0 = 80.0, 160.0, 2.404825557695773


def cyl(n):
    return (CylindricalModel(radius=RC, height=HC, cells=(n, 2 * n)).fill(CYL_MAT)
            .set_boundary(r=("reflective", "zero-flux"), z="zero-flux")
            .steady(device="cpu", **TIGHT)).k_eff


L.append(ladder("cyl", "r-z cylinder, 1 group (Bessel $J_0$ mode)", (10, 20, 40, 80, 160),
                lambda n: RC / n, 0.035 / (0.030 + 1.3 * ((J0 / RC) ** 2 + (math.pi / HC) ** 2)), cyl))

HT = 120.0


def triz(nz):
    g = TriGrid(shape=(3, 3, 2, nz), side=5.0, height=HT)
    res = TriDiffusionEigenSolver(g, PWR_TWO_GROUP, bc=("reflective", "reflective", "zero-flux"),
                                  device="cpu").solve(**TIGHT)
    return res.k_eff


L.append(ladder("triz", "tri-z prisms, axial slab, 2 groups", (8, 16, 32, 64, 128), lambda n: HT / n,
                k_from_buckling(PWR_TWO_GROUP, (math.pi / HT) ** 2), triz))

KSQ = tsk._bare_square_k()


def skew(n, corr=True, perturb=0.0):
    mesh = tsk._diagonal_cut_square(n, perturb=perturb, seed=n)
    return tsk._solve(mesh, nonorthogonal_correction=corr).k_eff


L.append(ladder("skew_corr", "diagonal-cut squares, corrected", (8, 16, 32, 64), lambda n: tsk.L / n,
                KSQ, skew))
L.append(ladder("skew_tpfa", "diagonal-cut squares, plain TPFA", (8, 16, 32, 64), lambda n: tsk.L / n,
                KSQ, lambda n: skew(n, corr=False)))
L.append(ladder("jitter", "jittered triangles ($\\pm$25\\%), corrected", (16, 32, 64, 128),
                lambda n: tsk.L / n, KSQ, lambda n: skew(n, perturb=0.25)))


def hexes(n):
    mesh = tun._hex_grid(n, n, n, 90.0, 90.0, 90.0)
    return UnstructuredDiffusionSolver(mesh, [ONE_GROUP_DEMO], np.zeros(mesh.n_cells, int),
                                       alpha_boundary=tun._ZERO_FLUX, device="cpu").solve(
        tol_k=1e-10, tol_source=1e-9).k_eff


L.append(ladder("hex3d", "unstructured 3D hexahedra, 1 group", (8, 16, 32), lambda n: 90 / n,
                k_bare_box(ONE_GROUP_DEMO, BOX), hexes))
R.save_json("ladders.json", dict(provenance=vv.provenance(), ladders=L))

# ------------------------------------------------------- exact invariants
inv = []


def add(name, value, ref, tol, note=""):
    inv.append(dict(name=name, value=value, ref=ref, diff=abs(value - ref), tol=tol, note=note))
    print(f"  {name:50s} |diff|={abs(value - ref):.2e} tol={tol:.0e}", flush=True)


kinf2 = k_infinite(PWR_TWO_GROUP)
add("Cartesian diffusion, reflective: $k = k_\\infty$",
    DiffusionEigenSolver(Grid((8, 8, 8), BOX), PWR_TWO_GROUP, bc="reflective", device="cpu")
    .solve(**TIGHT).k_eff, kinf2, 1e-6)
add("Cartesian SP$_3$, reflective: $k = k_\\infty$",
    SP3UEigenSolver(Grid((8, 8, 8), BOX), PWR_TWO_GROUP, bc="reflective", device="cpu")
    .solve(**TIGHT).k_eff, kinf2, 1e-6)
add("tri-z, all reflective: $k = k_\\infty$",
    TriDiffusionEigenSolver(TriGrid((3, 3, 2, 4), side=5.0, height=HT), PWR_TWO_GROUP,
                            bc=("reflective",) * 3, device="cpu").solve(**TIGHT).k_eff, kinf2, 1e-9)
k_axis_refl = cyl(40)
k_axis_zero = (CylindricalModel(radius=RC, height=HC, cells=(40, 80)).fill(CYL_MAT)
               .set_boundary(r=("zero-flux", "zero-flux"), z="zero-flux")
               .steady(device="cpu", **TIGHT)).k_eff
add("r-z: axis bc is inert (reflective vs zero-flux at $r=0$)", k_axis_zero, k_axis_refl, 1e-12)
m6 = tun._hex_grid(6, 6, 6, 30.0, 30.0, 30.0)
add("unstructured hexes, reflective: $k = k_\\infty$",
    UnstructuredDiffusionSolver(m6, [ONE_GROUP_DEMO], np.zeros(m6.n_cells, int), alpha_boundary=0.0,
                                device="cpu").solve(tol_k=1e-10).k_eff, k_infinite(ONE_GROUP_DEMO), 1e-6)
n, Lq = 12, 60.0
mh = tun._hex_grid(n, n, n, Lq, Lq, Lq)
k_u = UnstructuredDiffusionSolver(mh, [PWR_TWO_GROUP], np.zeros(mh.n_cells, int), alpha_boundary=0.5,
                                  device="cpu").solve(**TIGHT).k_eff
k_s = DiffusionEigenSolver(Grid((n, n, n), (Lq, Lq, Lq)), PWR_TWO_GROUP, bc="vacuum",
                           device="cpu").solve(**TIGHT).k_eff
add("unstructured hexes = structured Cartesian (2 groups, vacuum)", k_u, k_s, 1e-5)
from garnet.benchmarks import build_vver440  # noqa: E402
p = build_vver440(refine=1)
k2d = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active, mask_bc=p.mask_bc,
                              device="cpu").solve(**TIGHT).k_eff
g3 = TriGrid(shape=p.grid.shape + (2,), side=p.grid.side, height=30.0)
k3d = TriDiffusionEigenSolver(g3, p.materials, np.repeat(p.material_map[..., None], 2, axis=3),
                              active=np.repeat(p.active[..., None], 2, axis=3), mask_bc=p.mask_bc,
                              bc=("reflective",) * 3, device="cpu").solve(**TIGHT).k_eff
add("VVER-440 extruded to tri-z (reflective z) = 2D", k3d, k2d, 1e-7)
R.save_json("invariants.json", dict(provenance=vv.provenance(), invariants=inv))

# ------------------------------------------------------------ conduction
cond = []
for kind in ("dirichlet", "robin"):
    rows = []
    for n in (10, 20, 40, 80, 160, 320):
        if kind == "dirichlet":
            x, T, _, _ = tc._slab(n, bc=(("adiabatic", "isothermal"), "adiabatic", "adiabatic"),
                                  ambient=600.0)
            ex = tc._dirichlet_exact(x, 600.0)
        else:
            x, T, _, _ = tc._slab(n, bc=(("adiabatic", 0.05), "adiabatic", "adiabatic"), ambient=400.0)
            ex = tc._robin_exact(x, 0.05, 400.0)
        rows.append(dict(n=n, h=tc.LENGTH / n, max_err_K=float(np.max(np.abs(T - ex))),
                         span_K=float(np.ptp(ex))))
        if n == 40:
            prof = dict(x=x.tolist(), T=T.tolist(), exact=ex.tolist())
    cond.append(dict(kind=kind, rows=rows, profile_n40=prof))
    print(f"  conduction {kind}: {[f'{r['max_err_K']:.2e}' for r in rows]}", flush=True)
R.save_json("conduction.json", dict(provenance=vv.provenance(), cases=cond,
                                    params=dict(k=tc.K, h=tc.H, q=tc.Q, T_sink=tc.T_SINK, L=tc.LENGTH)))
print("done")
