"""ANL-7416 Problem 8-A1: an r-z delayed-supercritical ramp, BDF2 steps.

A two-group thermal reactor, a 240 x 525 cm cylinder with six delayed
families. For one second the thermal absorption rises by 3 %/s in two upper
regions and falls by 3 %/s in a larger lower one, then holds: a delayed
supercritical power rise. ``Model.from_grid`` wraps the benchmark's r-z problem as
a :class:`garnet.CylindricalModel`; ``transient(..., at=problem.problem_at,
time=TimeControl(scheme="bdf2"))`` marches it with second-order BDF steps.

V&V record: vv/verification/code-to-code/anl7416-8a1 (data/transient.json,
refine 2, BDF2, dt 0.04 s: k0 = 0.867342, P(1 s) = 1.6623, P(4 s) = 2.9749;
data/static.json: k0 +44 pcm from the book's 0.866901 at refine 2). Exhibit A
of the book gives P(0.2 s) = 1.039 and P(4 s) = 2.659; the record traces the
late-time gap (+8.6 % mesh-converged) to the reference codes' vertex scheme.

    python examples/api/anl7416_8a1.py [refine] [dt]
"""

import sys

import numpy as np

from garnet import Model, TimeControl
from garnet.benchmarks.anl_bss8 import K_REFERENCE, P_REFERENCE, build_anl8a1


def run(refine=2, dt=0.04, t_end=4.0):
    problem = build_anl8a1(refine=refine)
    core = Model.from_grid(problem.grid, *problem.problem_at(0.0), bc=problem.bc,
                           kinetics=problem.kinetics)
    res = core.transient(t_end=t_end, dt=dt, at=problem.problem_at, device="cpu",
                         time=TimeControl(scheme="bdf2"))
    times = np.asarray(res.times)
    power = {t: float(res.power[np.argmin(np.abs(times - t))]) for t in P_REFERENCE if t <= t_end}
    return dict(k0=float(res.k0), power=power, k_ref=K_REFERENCE, p_ref=P_REFERENCE)


if __name__ == "__main__":
    out = run(*(float(a) if i else int(a) for i, a in enumerate(sys.argv[1:3])))
    print(f"k0 = {out['k0']:.6f} ({(out['k0'] - out['k_ref']) * 1e5:+.0f} pcm from {out['k_ref']})")
    for t, p in out["power"].items():
        print(f"  t = {t:3.1f} s: P/P0 = {p:.4f}  (Exhibit A {out['p_ref'][t]:.3f})")
