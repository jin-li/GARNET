"""ADF and reference-equivalence cases: synthetic slabs, Dall'Osso, Bernal, C5G7 colorsets.

    OMP_NUM_THREADS=1 PYTHONPATH=../.. python run_cases.py      # ~3-5 min on one CPU core

Drives the example modules (examples/adf_slab_reference.py,
adf_slab_2g_reference.py, dallosso_1d_reference.py, bernal_adf_benchmark.py,
c5g7_colorset_adf.py) that the tests in tests/verification/test_adf_slab_reference.py,
test_dallosso_adf_reference.py, test_cartesian_adf.py and test_colorset_adf.py
import. The stored s = 2...16 colorset and r = 6 factor-contrast records in
benchmark-results/adf-gh200/ are read by make_figures.py, not recomputed here,
except a fresh s = 2 colorset run that checks them against the current code.
Writes data/slab1g.json, slab2g.json, dallosso.json, bernal.json, colorset_s2.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "vv-common"))
sys.path.insert(0, str(HERE.parents[1]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver, Grid, Material  # noqa: E402
from garnet.adf import assembly_face_factors  # noqa: E402
from examples import adf_slab_reference as s1  # noqa: E402
from examples import adf_slab_2g_reference as s2  # noqa: E402
from examples import dallosso_1d_reference as dal  # noqa: E402
from examples import bernal_adf_benchmark as ber  # noqa: E402
from examples import c5g7_colorset_adf as col  # noqa: E402

R = vv.Report(__file__)
PROV = vv.provenance()
# optional section names on the command line: slabs dallosso bernal colorset pytest
ONLY = set(sys.argv[1:])


def want(name):
    return not ONLY or name in ONLY


def timed(fn, *a, **kw):
    with vv.Timer() as t:
        out = fn(*a, **kw)
    if isinstance(out, dict):
        out["cpu_seconds"] = t.s
    return out


# ------------------------------------------------------- one-group slab
if want("slabs"):
    ref1 = s1.heterogeneous_reference()
    het1 = []
    for per_cm in (1, 2, 4, 8, 16):
        n = 30 * per_cm
        grid = Grid((n, 1, 1), (30.0, 1.0, 1.0))
        centers = (np.arange(n) + 0.5) / per_cm
        mmap = np.searchsorted(np.cumsum(s1.LAYERS[:, 0]), centers).reshape(grid.shape)
        mats = [Material([d], [a], [p]) for _, d, a, p in s1.LAYERS]
        with vv.Timer() as t:
            res = DiffusionEigenSolver(grid, mats, mmap, bc="reflective", device="cpu").solve(
                tol_k=1e-11, tol_source=1e-10, inner_rtol_floor=1e-12)
        het1.append(dict(cells_per_cm=per_cm, h=1.0 / per_cm, k=res.k_eff,
                         err_pcm=1e5 * (res.k_eff - ref1["k"]) / ref1["k"], cpu_seconds=t.s))
        print(f"  1G het FV h={1/per_cm:.4f} err={het1[-1]['err_pcm']:+.4f} pcm", flush=True)
    runs1 = [timed(s1.run, n, on) for n in (1, 2, 4, 8) for on in (False, True)]
    for r in runs1:
        print(f"  1G slab n={r['refinement']} ADF={r['reference_factors']} dk={r['delta_k_pcm']:+.3e} pcm "
              f"flux={r['region_flux_max_relative_error']:.2e}", flush=True)


    # continuous heterogeneous profile and homogenized cell fluxes for the figure
    def continuous_profile(npts_per_layer=60):
        xs, phi = [], []
        state = np.array([1.0, 0.0, 0.0])
        x0 = 0.0
        for layer in s1.LAYERS:
            start = state.copy()
            start[2] = 0.0
            for x in np.linspace(0, layer[0], npts_per_layer):
                xs.append(x0 + x)
                phi.append(s1._transfer(ref1["k"], layer, start, x)[0])
            state = s1._transfer(ref1["k"], layer, start)
            x0 += layer[0]
        return np.array(xs), np.array(phi)


    def homogenized_cells(n, enabled):
        factors, _ = s1.reference_factors(ref1, n)
        grid = Grid((3 * n, 1, 1), (30.0, 1.0, 1.0))
        regions = np.repeat(np.arange(3), n).reshape(grid.shape)
        side = np.ones((1, 6, *grid.shape))
        for r in range(3):
            side[0, 0][regions == r] = factors[r, 0]
            side[0, 1][regions == r] = factors[r, 1]
        adf = assembly_face_factors(regions, side) if enabled else None
        mats = [Material([D], [a], [p]) for D, a, p in ref1["coeff"]]
        res = DiffusionEigenSolver(grid, mats, regions, bc="reflective", device="cpu", adf=adf,
                                   linear_solver="gmres" if enabled else "cg").solve(
            tol_k=1e-12, tol_source=1e-11, inner_rtol_floor=1e-13)
        flux = res.flux_numpy[0].ravel()
        flux *= ref1["avg"].sum() / flux.reshape(3, n).mean(axis=1).sum()
        return dict(n=n, adf=enabled, x=grid.cell_centers(0).tolist(), flux=flux.tolist(),
                    factors=factors.tolist())


    xs, phi = continuous_profile()
    # same normalization as the region averages: phi(0) = 1 in heterogeneous_reference
    profiles = [homogenized_cells(n, on) for n, on in ((8, False), (8, True), (1, True))]
    R.save_json("slab1g.json", dict(provenance=PROV, reference=dict(
        k=ref1["k"], region_flux=ref1["avg"], edge_flux=ref1["edge_flux"], edge_current=ref1["edge_current"],
        coeff=ref1["coeff"], widths=ref1["widths"]), layers=s1.LAYERS, heterogeneous_fv=het1, runs=runs1,
        profile=dict(x=xs, phi=phi), homogenized=profiles))

    # ------------------------------------------------------- two-group slab
    ref2 = s2.heterogeneous_reference()
    inadmissible2 = []
    for n in (1, 2):
        try:
            s2.reference_factors(ref2, n)
            inadmissible2.append(dict(n=n, admissible=True))
        except RuntimeError as exc:
            inadmissible2.append(dict(n=n, admissible=False, message=str(exc)))
    het2 = []
    for per_cm in (1, 2, 4, 8, 16):
        n = 30 * per_cm
        grid = Grid((n, 1, 1), (30.0, 1.0, 1.0))
        centers = (np.arange(n) + 0.5) / per_cm
        layer = np.searchsorted(np.cumsum([w for w, _ in s2.LAYERS]), centers)
        mmap = np.array([s2.LAYERS[i][1] for i in layer]).reshape(grid.shape)
        mats = [Material([d1, d2], [a1, a2], [p1, p2], [[0, sc], [0, 0]])
                for d1, d2, a1, a2, p1, p2, sc in s2.MATERIALS]
        with vv.Timer() as t:
            res = DiffusionEigenSolver(grid, mats, mmap, bc="reflective", device="cpu").solve(
                tol_k=1e-11, tol_source=1e-10, inner_rtol_floor=1e-12)
        het2.append(dict(cells_per_cm=per_cm, h=1.0 / per_cm, k=res.k_eff,
                         err_pcm=1e5 * (res.k_eff - ref2["k"]) / ref2["k"], cpu_seconds=t.s))
        print(f"  2G het FV h={1/per_cm:.4f} err={het2[-1]['err_pcm']:+.4f} pcm", flush=True)
    runs2 = [timed(s2.run, n, on) for n in (4, 8, 16) for on in (False, True)]
    for r in runs2:
        print(f"  2G slab n={r['refinement']} ADF={r['reference_factors']} dk={r['delta_k_pcm']:+.3e} pcm", flush=True)
    R.save_json("slab2g.json", dict(provenance=PROV, reference_k=ref2["k"], heterogeneous_fv=het2,
                                    runs=runs2, inadmissible=inadmissible2))

# ------------------------------------------------------------- Dall'Osso
if want("dallosso"):
    dal_runs = [timed(dal.run, r) for r in (1, 2, 4, 8)]
    for r in dal_runs:
        print(f"  Dall'Osso dx={r['dx_cm']:.5f} k={r['k']:.8f} vs paper {r['delta_k_pcm']:+.1f} pcm", flush=True)
    with vv.Timer() as t:
        k_shoot = dal.analytical_k()
    dal_ref = [timed(dal.reference_factor_comparison, r) for r in (1, 2)]
    R.save_json("dallosso.json", dict(provenance=PROV, published_k=dal.PUBLISHED_K, shooting_k=k_shoot,
                                      shooting_seconds=t.s, runs=dal_runs, reference_factors=dal_ref))

# ---------------------------------------------------------------- Bernal
if want("bernal"):
    base = ber.paper_map()          # checked against the paper's Figs. 5, 6, 8 (2026-12-07)
    bern = []
    for r in (1, 2, 3, 4, 5, 6):
        for on in (False, True):
            out = ber.run(base, r, on)
            bern.append(out)
            print(f"  Bernal r={r} ADF={on} k={out['k_eff']:.8f} {out['pcm_vs_valkin']:+.1f} pcm "
                  f"{out['solve_seconds']:.1f}s", flush=True)
    for r in (1, 2, 3, 4):
        out = ber.run(base, r, True, axial_factors=True)
        bern.append(out)
        print(f"  Bernal r={r} ADF+axial k={out['k_eff']:.8f}", flush=True)
    R.save_json("bernal.json", dict(provenance=PROV, valkin=ber.VALKIN, parcs=ber.PARCS, runs=bern))

# --------------------------------------------- C5G7 colorsets, fresh s = 2
if want("colorset"):
    lib = col.assembly_library(2, "cpu")
    studies = []
    for layout in ("checker2", "checker3", "island3"):
        with vv.Timer() as t:
            st = col.study(layout, 2, (1, 2, 17), "cpu", library=lib)
        st["wall_seconds"] = t.s
        studies.append(st)
        print(f"  colorset {layout} s=2 k_ref={st['k_ref']:.7f} ({t.s:.1f}s)", flush=True)
    lib_out = {k: {kk: vv_ for kk, vv_ in v.items() if kk != "material"} for k, v in lib.items()}
    R.save_json("colorset_s2.json", dict(provenance=PROV, library=lib_out, studies=studies))
# ---------------------------------------------------- unit-test record
if want("pytest"):
    import subprocess
    files = [f"tests/verification/test_{n}.py" for n in (
        "adf_slab_reference", "dallosso_adf_reference", "cartesian_adf", "colorset_adf",
        "equivalence", "mixing", "griffin_xs", "form_functions")]
    subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q",
                    "-rs", *files, f"--junitxml={R.data / 'pytest.xml'}"], cwd=HERE.parents[1], check=False)
print("done")
