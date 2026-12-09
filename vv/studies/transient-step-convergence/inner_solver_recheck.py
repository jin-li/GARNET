"""Post-amplitude-target recheck of BiCGStab vs GMRES in the SDP3 transient step.

    OMP_NUM_THREADS=2 PYTHONPATH=../../.. python inner_solver_recheck.py [reps] [cases...]
    (RECHECK_TAG=<tag> writes data/inner-solver-recheck-<date>-<tag>.json instead)

Reruns the O7/O13 comparison (transport_slow_step.py, cases bl20 and biblis2,
SDP3 on the non-symmetric path) at the current code, i.e. after the
2026-12-04 amplitude-target scaling (commits 8832b1f / eac961a), at the
O7 step dt = 0.01 s and at dt = 1 ms (bl20-1ms: 50 steps to 0.05 s), where
the delayed source is small against the fission source and the scaled
target binds. Records, per configuration: max_t |P/P_ref - 1| against a
GMRES tol_step 1e-11 reference on the same case (a BiCGStab 1e-11 run is
stored too, to show the reference does not depend on the solver), operator
applies (inners), fixed-point sweeps, best-of-reps wall time, and the
smallest amplitude target seen relative to tol_step (1 = scaling inactive).
Appends to data/inner-solver-recheck-<date>.json.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "tests" / "verification"))
import garnet  # noqa: E402
import garnet.transient as gt  # noqa: E402
from garnet import Kinetics, Material, TransientSDPNSolver  # noqa: E402

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
CASES = sys.argv[2:] or ["bl20", "biblis2", "bl20-1ms"]
STEADY = dict(tol_k=1e-10, tol_source=1e-9)


def bl(n=20, t_end=0.5, dt=0.01):
    from test_sdpn_symmetric import _bl_problem
    grid, mats, mmap, bc = _bl_problem(n)
    fuel = mats[0]
    pert = [Material(name="fuel*", diffusion=fuel.diffusion, sigma_a=fuel.sigma_a * 0.995,
                     nu_sigma_f=fuel.nu_sigma_f, total=fuel.total, chi=fuel.chi), mats[1]]
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
    return dict(grid=grid, problem=lambda t: (mats if t <= 0 else pert, mmap), kin=kin,
                bc=bc, t_end=t_end, dt=dt, extra={})


def biblis(r=2):
    from garnet.benchmarks.biblis import build_biblis
    p = build_biblis(r, xs="femffusion")          # the O7/O13 data set
    m1 = p.materials[1]
    sa = np.array(m1.sigma_a, float)
    sa[1] *= 0.997
    pert = list(p.materials)
    pert[1] = Material(name="m1*", diffusion=m1.diffusion, sigma_a=sa,
                       nu_sigma_f=m1.nu_sigma_f, sigma_s=m1.sigma_s, chi=m1.chi)
    kin = Kinetics(velocities=[1.25e7, 2.5e5], beta=[0.0065], decay=[0.08])
    return dict(grid=p.grid, problem=lambda t: (p.materials if t <= 0 else pert,
                                                p.material_map),
                kin=kin, bc=p.bc, t_end=0.2, dt=0.01,
                extra=dict(active=p.active, mask_bc=p.mask_bc))


BUILD = {"bl20": bl, "biblis2": biblis,
         "bl20-1ms": lambda: bl(t_end=0.05, dt=0.001)}

# Record the amplitude target each step uses, relative to tol_step.
_orig_amp = gt._amplitude_tolerance
_amp_log = []


def _logged_amp(tol_step, *a, **k):
    out = _orig_amp(tol_step, *a, **k)
    _amp_log.append(out / tol_step)
    return out


gt._amplitude_tolerance = _logged_amp


def run(c, solver, tol):
    s = TransientSDPNSolver(c["grid"], c["problem"], c["kin"], order=3, bc=c["bc"],
                            device="cpu", linear_solver=solver, **c["extra"])
    _amp_log.clear()
    t0 = time.perf_counter()
    r = s.solve(t_end=c["t_end"], dt=c["dt"], tol_step=tol, steady_kwargs=STEADY)
    sec = time.perf_counter() - t0
    return r, sec, s, (min(_amp_log) if _amp_log else None)


def git_head():
    try:
        return subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT),
                               "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:                                     # noqa: BLE001
        return "unknown"


date = datetime.date.today().isoformat()
# RECHECK_TAG=<tag> writes a separate record (e.g. after a solver change)
tag = os.environ.get("RECHECK_TAG")
out_path = HERE / "data" / (f"inner-solver-recheck-{date}-{tag}.json" if tag
                            else f"inner-solver-recheck-{date}.json")
rec = json.loads(out_path.read_text()) if out_path.exists() else dict(
    environment=dict(date=date, commit=git_head(), host=platform.node(),
                     threads=f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}",
                     python=platform.python_version(), numpy=np.__version__,
                     note="CPU, taskset 6 cores shared with another agent's job; "
                          "one configuration at a time in one process, best of reps"),
    setup=dict(driver="inner_solver_recheck.py", model="SDP3 (order=3, non-symmetric "
               "path, vacuum faces)", steady=STEADY, reference="GMRES at tol_step 1e-11",
               error="max over all steps of |P/P_ref - 1|",
               amp_ratio_min="min over steps and sweeps of amplitude target / tol_step"),
    runs=[])
for case in CASES:
    c = BUILD[case]()
    ref, sec, s, amp = run(c, "gmres", 1e-11)
    default = TransientSDPNSolver(c["grid"], c["problem"], c["kin"], order=3, bc=c["bc"],
                                  device="cpu", **c["extra"])
    assert default._linsolve.__name__ != "cg", "case runs the symmetric (CG) path"
    pref = np.asarray(ref.power)
    print(f"{case}: ref GMRES 1e-11 k0={ref.k0:.7f} P(end)={pref[-1]:.9f} "
          f"inners={ref.total_inner_iterations} {sec:.1f}s amp_min={amp}", flush=True)
    rows = [dict(case=case, solver="gmres", tol_step=1e-11, role="reference", k0=float(ref.k0),
                 dt=c["dt"], t_end=c["t_end"], power=pref.tolist(),
                 inners=int(ref.total_inner_iterations),
                 sweeps=int(sum(ref.step_iterations)), seconds=[sec], amp_ratio_min=amp)]
    for solver, tol in (("bicgstab", 1e-11), ("bicgstab", 1e-6), ("gmres", 1e-6),
                        ("bicgstab", 1e-8), ("gmres", 1e-8)):
        secs = []
        for _ in range(1 if tol < 1e-10 else REPS):
            r, sec, s, amp = run(c, solver, tol)
            secs.append(sec)
        p = np.asarray(r.power)
        err = float(np.max(np.abs(p / pref - 1.0)))
        rows.append(dict(case=case, solver=solver, tol_step=tol, k0=float(r.k0), dt=c["dt"],
                         t_end=c["t_end"], linsolve=s._linsolve.__name__,
                         max_rel_power_error=err, inners=int(r.total_inner_iterations),
                         sweeps=int(sum(r.step_iterations)), seconds=secs,
                         amp_ratio_min=amp, power=p.tolist()))
        print(f"  {solver:8s} ({s._linsolve.__name__:8s}) tol {tol:.0e}  dk0={r.k0 - ref.k0:+.1e} "
              f"err={err:.2e}  inners={r.total_inner_iterations:7d}  sweeps={sum(r.step_iterations):5d}"
              f"  best {min(secs):6.2f}s  amp_min={amp:.3g}", flush=True)
    rec["runs"] = [x for x in rec["runs"] if x["case"] != case] + rows
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1) + "\n")
print("done")
