"""VVER-440 2D (Chao & Shatilla) on body-fitted triangles: k and assembly powers.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py      # ~10 min on CPU

k against the converged FEMFFUSION diffusion reference (garnet.benchmarks
.vver440.K_REFERENCE = 1.003441; before 2026-12-04 the unrefined FE3 value
1.00349, now K_FE3_R0); make_figures.py re-references the errors to the current
K_REFERENCE, so k values computed against the former one stay usable. The
FEMFFUSION ladder (data/femffusion_ladder.json) is collected from
results/femffusion-refs/out/vver440/ (tools/femffusion_reference_ladders.py),
not computed here. Assembly powers against GARNET's own finest mesh (no
reference assembly powers are stored in the repository). Also the 60-degree
map symmetry and the bulk +0.1$ transient of tests/benchmarks/test_vver440.py.
The Gmsh-mesh cases need a FEMFFUSION checkout (tests/_femffusion.py) and are
run only when it is found. Writes data/vver440.json.
"""

from __future__ import annotations

import math
import resource
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet.benchmarks import build_vver440  # noqa: E402
from garnet.benchmarks.vver440 import HEX_PITCH, K_FE3_R0, K_REFERENCE, _hex_sites  # noqa: E402
from garnet.hexraster import hex_round, hex_site_xy, rasterize_hex_sites  # noqa: E402
from garnet.tri import TriDiffusionEigenSolver  # noqa: E402
from tests._femffusion import femffusion_path  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-9, tol_source=1e-8)
SITES = _hex_sites()
ORDER = sorted(SITES)                     # fixed assembly order (R, C)
INDEX = {rc: i for i, rc in enumerate(ORDER)}


def hex_index(raster):
    """Assembly index of every triangle (-1 outside), by the centroid's nearest site."""
    h = raster.side
    av = np.array([h * math.sqrt(3.0) / 2, h * 0.5])
    bv = np.array([0.0, h])
    na, nb, _ = raster.material_map.shape
    out = np.full((na, nb, 2), -1, dtype=np.int64)
    for a, b, t in zip(*np.nonzero(raster.material_map > 0)):
        O = (raster.origin[0] + a - 1) * bv + (raster.origin[1] + b - 1) * av
        x, y = O + (av + bv) * (1.0 if t == 0 else 2.0) / 3.0
        Rf = y / (HEX_PITCH * math.sqrt(3.0) / 2.0)
        C, Rr = hex_round(x / HEX_PITCH - Rf / 2.0, Rf)
        out[a, b, t] = INDEX[(Rr, C)]
    return out


def assembly_power(p, flux, idx):
    w = np.stack([np.asarray(m.nu_sigma_f) for m in p.materials])
    dens = np.einsum("g...,...g->...", flux, w[p.material_map])
    if dens.ndim == 4:
        dens = dens[..., 0]
    n = len(ORDER)
    pw = np.zeros(n)
    vol = np.zeros(n)
    inside = idx >= 0
    np.add.at(pw, idx[inside], dens[inside])
    np.add.at(vol, idx[inside], 1.0)
    a = pw / vol
    fuel = np.array([np.asarray(p.materials[SITES[rc]].nu_sigma_f).sum() > 0 for rc in ORDER])
    a = np.where(fuel, a, np.nan)
    return a / np.nanmean(a)


rows = []
for r in (1, 2, 4, 8):
    p = build_vver440(refine=r)
    raster = rasterize_hex_sites(SITES, HEX_PITCH, r)
    assert np.array_equal(raster.material_map, p.material_map)
    s = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                mask_bc=p.mask_bc, device="cpu")
    with vv.Timer() as t:
        res = s.solve(**TOL)
    assert res.converged
    ap = assembly_power(p, res.flux_numpy, hex_index(raster))
    rows.append(dict(refine=r, cells=int(p.active.sum()), k=res.k_eff,
                     err_pcm=(res.k_eff - K_REFERENCE) * 1e5, outers=res.outer_iterations,
                     inners=res.inner_iterations, seconds=t.s,
                     rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                     assembly_power=ap.tolist()))
    print(f"refine={r:2d} cells={rows[-1]['cells']:7d} k={res.k_eff:.7f} err={rows[-1]['err_pcm']:+8.2f} "
          f"{t.s:7.1f}s rss={rows[-1]['rss_mb']:.0f}MB", flush=True)
    R.save_json("vver440.json", dict(provenance=vv.provenance(), k_reference=K_REFERENCE,
                                      k_fe3_r0=K_FE3_R0, rows=rows))

# ------------------------------------------------- 60-degree symmetry check
xy = {rc: np.array(hex_site_xy(*rc, 1.0)) for rc in SITES}
centre = np.mean(list(xy.values()), axis=0)
key = lambda q: (round(2 * q[0]), round(2 * q[1] / np.sqrt(3)))  # noqa: E731
rot60 = np.array([[0.5, -np.sqrt(3) / 2], [np.sqrt(3) / 2, 0.5]])
mat = {rc: 5 if m == 8 else m for rc, m in SITES.items()}
placed = {key(q - centre): mat[rc] for rc, q in xy.items()}
rotated = {key(rot60 @ (q - centre)): mat[rc] for rc, q in xy.items()}
sym_ok = rotated == placed

# --------------------------------------------------- bulk +0.1$ transient
from garnet import TransientSolver  # noqa: E402
from garnet.tri import TriGroupOperator  # noqa: E402
p = build_vver440(refine=1, perturbation="bulk")
with vv.Timer() as t:
    tr = TransientSolver(p.grid, p.problem_at, p.kinetics, active=p.active, mask_bc=p.mask_bc,
                         device="cpu", group_operator=TriGroupOperator,
                         eig_solver=TriDiffusionEigenSolver).solve(t_end=1.0, dt=0.02)
transient = dict(t=np.asarray(tr.times).tolist(), P=np.asarray(tr.power).tolist(), seconds=t.s)
print(f"transient P(1s)={transient['P'][-1]:.5f} {t.s:.1f}s", flush=True)

# ------------------------------------------------------------- Gmsh mesh
msh = femffusion_path("examples/2D_VVER440/VVER440.msh")
gmsh = None
if Path(msh).is_file():
    from garnet.benchmarks.vver440 import build_vver440_msh
    from garnet.mesh import UnstructuredDiffusionSolver
    mesh, mats, cm, alpha = build_vver440_msh(msh)
    with vv.Timer() as t:
        k = UnstructuredDiffusionSolver(mesh, mats, cm, alpha).solve(**TOL).k_eff
    gmsh = dict(cells=mesh.n_cells, k=k, err_pcm=(k - K_REFERENCE) * 1e5, seconds=t.s)
R.save_json("vver440.json", dict(provenance=vv.provenance(), k_reference=K_REFERENCE,
                                  k_fe3_r0=K_FE3_R0, rows=rows,
                                  sites=[list(rc) for rc in ORDER],
                                  materials=[SITES[rc] for rc in ORDER],
                                  symmetry_60=sym_ok, n_sites=len(SITES), transient=transient,
                                  gmsh=gmsh, gmsh_path=msh))
print("done", sym_ok, gmsh)
