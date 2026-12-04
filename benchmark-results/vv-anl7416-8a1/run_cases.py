"""ANL-7416 Problem 8-A1 (r-z delayed supercritical transient) cases.

    OMP_NUM_THREADS=1 PYTHONPATH=../.. python run_cases.py      # ~10 min CPU

Covers tests/validation/test_anl7416_8a1.py, extended to mesh and time-step
ladders, plus the vertex-centred re-derivation of the reference codes' scheme
(dev-refs/anl8a1_vertex_scheme.py). Writes data/static.json, data/transient.json,
data/vertex.json, data/divergence.json.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "vv-common"))
sys.path.insert(0, str(HERE.parents[1]))
import vvtools as vv  # noqa: E402

from garnet import Model  # noqa: E402
from garnet.benchmarks import build_anl8a1  # noqa: E402
from garnet.benchmarks.anl_bss8 import (ANL8A1_KINETICS, K_REFERENCE, P4_REFERENCE_SPREAD,  # noqa: E402
                                       P_REFERENCE)

R = vv.Report(__file__)
TOL = dict(tol_k=1e-10, tol_source=1e-9)
K_EIGEN = 0.867053
BETA = float(np.sum(ANL8A1_KINETICS.beta))
STUDIES = set(sys.argv[1:]) or {"static", "vertex", "transient", "divergence"}


def core(prob, t=0.0):
    mats, mmap = prob.problem_at(t)
    return Model.from_grid(prob.grid, mats, mmap, bc=prob.bc, kinetics=prob.kinetics)


def pref_points(res):
    tt = np.asarray(res.times)
    return {str(t): float(res.power[np.argmin(np.abs(tt - t))]) for t in P_REFERENCE}


# ------------------------------------------------------------- static
if "static" in STUDIES:
    rows = []
    for refine in (1, 2, 4, 8):
        p = build_anl8a1(refine=refine)
        with vv.Timer() as t:
            k0 = core(p, 0.0).steady(device="cpu", **TOL).k_eff
            k1 = core(p, 1.0).steady(device="cpu", **TOL).k_eff
        rho = 1.0 - k0 / k1
        rows.append(dict(refine=refine, cells=int(30 * 28 * refine ** 2), k0=k0, k1=k1,
                         err_pcm=(k0 - K_REFERENCE) * 1e5, err_eig_pcm=(k0 - K_EIGEN) * 1e5,
                         worth_dollar=rho / BETA, seconds=t.s))
        print(f"static r={refine} k0={k0:.6f} ({rows[-1]['err_pcm']:+.1f} pcm) "
              f"worth={rho / BETA:.4f} $ {t.s:.1f}s", flush=True)
    R.save_json("static.json", dict(provenance=vv.provenance(), k_ref=K_REFERENCE, k_eigen_ref=K_EIGEN,
                                    beta=BETA, rows=rows))

# ------------------------------------------------ vertex-centred scheme
if "vertex" in STUDIES:
    spec = importlib.util.spec_from_file_location("anl8a1_vertex", HERE.parents[1] / "dev-refs"
                                                  / "anl8a1_vertex_scheme.py")
    vx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vx)
    with vv.Timer() as t:
        k0, phi0, _ = vx.solve_k(0.0)
        k1, _, _ = vx.solve_k(1.0)
        out = vx.transient(k0, phi0, dt=0.01)
    R.save_json("vertex.json", dict(provenance=vv.provenance(), k0=k0, k1=k1,
                                    worth_dollar=(1 - k0 / k1) / BETA, dt=0.01,
                                    power={str(k): float(v) for k, v in out.items()}, seconds=t.s))
    print(f"vertex k0={k0:.6f} worth={(1 - k0 / k1) / BETA:.4f}$ P4={out[4.0]:.4f}", flush=True)

# ------------------------------------------------------------ transient
if "transient" in STUDIES:
    runs = []
    # refine 8 (54k cells, 200 steps) is too slow for a shared CPU; its trace is
    # quoted from garnet/benchmarks/anl_bss8.py (stored_refine8 below).
    cases = [(1, 0.02, "backward-euler"), (2, 0.02, "backward-euler"), (4, 0.02, "backward-euler"),
             (2, 0.04, "backward-euler"), (2, 0.01, "backward-euler"),
             (2, 0.04, "bdf2"), (2, 0.02, "bdf2"), (2, 0.01, "bdf2")]
    for refine, dt, scheme in cases:
        p = build_anl8a1(refine=refine)
        with vv.Timer() as t:
            res = core(p).transient(t_end=4.0, dt=dt, at=p.problem_at, device="cpu",
                                    time_scheme=scheme)
        every = max(1, int(round(0.04 / dt)))
        runs.append(dict(refine=refine, dt=dt, scheme=scheme, k0=float(res.k0),
                         times=np.asarray(res.times)[::every].tolist(),
                         power=np.asarray(res.power)[::every].tolist(), at_ref=pref_points(res),
                         seconds=t.s, steps=len(res.times) - 1))
        print(f"trans r={refine} dt={dt} {scheme} P4={runs[-1]['at_ref']['4.0']:.4f} {t.s:.1f}s",
              flush=True)
    # Mesh-converged trace recorded in the benchmark module (refine 8, BE, dt 0.02)
    stored8 = {"0.2": 1.041, "0.4": 1.114, "0.6": 1.222, "0.8": 1.386, "1.0": 1.648, "1.2": 1.821,
               "1.4": 1.910, "1.6": 1.987, "1.8": 2.062, "2.0": 2.135, "3.0": 2.500, "4.0": 2.887}
    R.save_json("transient.json", dict(provenance=vv.provenance(), stored_refine8=dict(
        source="garnet/benchmarks/anl_bss8.py docstring (refine 8, backward Euler, dt 0.02)",
        at_ref=stored8),
                                       p_ref={str(k): v for k, v in P_REFERENCE.items()},
                                       p4_spread=list(P4_REFERENCE_SPREAD), runs=runs))

# ------------------------------------------- divergence-form (non-symmetric) path
if "divergence" in STUDIES:
    p = build_anl8a1(perturbed=False)
    k_cg = core(p).steady(device="cpu", **TOL).k_eff
    eig = [dict(solver="cg (SPD weighted)", k=k_cg)]
    for name in ("bicgstab", "gmres"):
        k = core(p).steady(device="cpu", **TOL, solver_kwargs={"symmetric_operator": False,
                                                              "linear_solver": name}).k_eff
        eig.append(dict(solver=f"{name} (divergence form)", k=k))
    p = build_anl8a1()
    tr = {}
    for lab, kw in (("cg", {}), ("bicgstab", dict(symmetric_operator=False, linear_solver="bicgstab"))):
        with vv.Timer() as t:
            res = core(p).transient(t_end=4.0, dt=0.02, at=p.problem_at, device="cpu", solver_kwargs=kw)
        tr[lab] = (np.asarray(res.power), t.s)
    R.save_json("divergence.json", dict(provenance=vv.provenance(), eigen=eig,
                                        max_rel_power_diff=float(np.max(np.abs(tr["bicgstab"][0]
                                                                               / tr["cg"][0] - 1))),
                                        seconds={k: v[1] for k, v in tr.items()}))
    print("divergence done", flush=True)
print("done")
