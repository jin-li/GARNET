"""C5G7-TD (2D) diffusion-kinetics exercises behind tests/validation/test_c5g7_td.py.

    OMP_NUM_THREADS=1 PYTHONPATH=../.. python run_cases.py [static] [transient] [dt] [checks]

Pin-cell homogenized, 1 cell per pin (51 x 51 x 7 groups), CPU. Writes
data/static.json (rodded/voided static worths of all 17 cases),
data/transient.json (selected traces), data/dt.json (time-step sensitivity),
data/checks.json (the unit-test acceptance checks with their measured values).
No published C5G7-TD diffusion trace is stored in the repository, so these
runs are behavioural and self-convergence evidence only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "vv-common"))
sys.path.insert(0, str(HERE.parents[1]))
import vvtools as vv  # noqa: E402

from garnet import DiffusionEigenSolver, TransientSolver  # noqa: E402
from garnet.benchmarks import build_c5g7_2d, build_c5g7_td  # noqa: E402
from garnet.benchmarks.c5g7_td import CASES  # noqa: E402

R = vv.Report(__file__)
TOL = dict(tol_k=1e-9, tol_source=1e-8)
STUDIES = set(sys.argv[1:]) or {"static", "transient", "dt", "checks"}
# Time of the maximum perturbation of each exercise (TD0: the 10% step).
T_PEAK = {0: 0.5, 1: 1.0, 2: 1.0, 3: 1.0}


def k_at(prob, t):
    mats, mmap = prob.problem_at(t)
    return DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu").solve(**TOL).k_eff


def march(case, t_end, dt):
    prob = build_c5g7_td(case, cells_per_pin=1)
    with vv.Timer() as t:
        r = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc,
                            device="cpu").solve(t_end=t_end, dt=dt)
    return r, t.s


if "static" in STUDIES:
    rows, k0 = [], None
    for case, (ex, _) in CASES.items():
        prob = build_c5g7_td(case, cells_per_pin=1)
        with vv.Timer() as t:
            if k0 is None:
                k0 = k_at(prob, 0.0)
            k1 = k_at(prob, T_PEAK[ex])
        rho = (k1 - k0) / (k1 * k0)
        rows.append(dict(case=case, exercise=ex, t=T_PEAK[ex], k=k1, rho_pcm=rho * 1e5, seconds=t.s))
        print(f"{case} k={k1:.6f} rho={rho * 1e5:+.1f} pcm {t.s:.1f}s", flush=True)
    st = build_c5g7_2d(cells_per_pin=1)
    k_st = DiffusionEigenSolver(st.grid, st.materials, st.material_map, bc=st.bc,
                                device="cpu").solve(**TOL).k_eff
    R.save_json("static.json", dict(provenance=vv.provenance(), k0=k0, k_steady_builder=k_st, rows=rows))

if "transient" in STUDIES:
    runs = []
    for case in ("TD0-1", "TD1-1", "TD1-5", "TD2-1", "TD3-4"):
        r, s = march(case, 4.0, 0.1)
        runs.append(dict(case=case, dt=0.1, k0=float(r.k0), times=r.times.tolist(), power=r.power.tolist(),
                         inners=int(r.total_inner_iterations), seconds=s))
        print(f"{case} P(1)={np.interp(1.0, r.times, r.power):.4f} P(4)={r.power[-1]:.4f} {s:.0f}s",
              flush=True)
        R.save_json("transient.json", dict(provenance=vv.provenance(), runs=runs))

if "dt" in STUDIES:
    runs = []
    for dt in (0.2, 0.1, 0.05):
        r, s = march("TD1-1", 2.0, dt)
        runs.append(dict(case="TD1-1", dt=dt, times=r.times.tolist(), power=r.power.tolist(),
                         inners=int(r.total_inner_iterations), seconds=s))
        print(f"dt={dt} P(1)={np.interp(1.0, r.times, r.power):.5f} {s:.0f}s", flush=True)
    R.save_json("dt.json", dict(provenance=vv.provenance(), runs=runs))

if "checks" in STUDIES:
    out = {}
    # TD0-1 prompt drop bracketed by the prompt-jump estimate (test 4)
    prob = build_c5g7_td("TD0-1", cells_per_pin=1)
    k1 = k_at(prob, 0.5)
    r, s = march("TD0-1", 0.2, 0.02)
    rho = (k1 - r.k0) / (k1 * r.k0)
    lo, hi = (b / (b - rho) for b in (0.003, 0.007))
    out["td0_prompt"] = dict(rho=rho, p=float(r.power[-1]), lo=0.8 * lo, hi=1.5 * hi,
                             monotone=bool(np.all(np.diff(r.power) <= 1e-12)), seconds=s)
    # TD1 worth ordering at 1 s (test 5)
    p1 = {}
    for case in ("TD1-1", "TD1-2", "TD1-3", "TD1-4", "TD1-5"):
        r, s = march(case, 1.0, 0.1)
        p1[case] = float(r.power[-1])
    out["td1_order"] = p1
    # TD3-4 dip and recovery (test 6), from the stored 4 s trace (same dt = 0.1)
    tr = next(x for x in R.load_json("transient.json")["runs"] if x["case"] == "TD3-4")
    tt, pp = np.asarray(tr["times"]), np.asarray(tr["power"])
    pa = lambda t: float(pp[np.searchsorted(tt, t - 1e-9)])  # noqa: E731
    out["td3_dip"] = dict(p1=pa(1.0), p3=pa(3.0), pmin=float(pp[tt <= 3.0 + 1e-9].min()),
                          tmin=float(tt[np.argmin(pp)]))
    R.save_json("checks.json", dict(provenance=vv.provenance(), **out))
    print("checks", out, flush=True)
print("done")
