"""ANL-7416 8-A1: recompute the refine-8 transient that run_cases.py quotes.

    OMP_NUM_THREADS=2 PYTHONPATH=../../../.. python run_refine8.py

Same call as run_cases.py's transient study (Model.transient, BE, dt 0.02 s,
t_end 4 s, CPU, default tolerances) at refine 8 (240 x 224 = 53,760 cells),
which run_cases.py skips as too slow and replaces by the trace stored in the
comment of garnet/benchmarks/anl_bss8.py (written 2026-07-17, 171d25f).
Writes data/transient-refine8.json; progress every 10 steps on stdout.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(REPO))
import vvtools as vv  # noqa: E402

from garnet import Model, TimeControl  # noqa: E402
from garnet.benchmarks import build_anl8a1  # noqa: E402
from garnet.benchmarks.anl_bss8 import P_REFERENCE  # noqa: E402

REFINE, DT, SCHEME = 8, 0.02, "backward-euler"
STORED8 = {"0.2": 1.041, "0.4": 1.114, "0.6": 1.222, "0.8": 1.386, "1.0": 1.648, "1.2": 1.821,
           "1.4": 1.910, "1.6": 1.987, "1.8": 2.062, "2.0": 2.135, "3.0": 2.500, "4.0": 2.887}


def main():
    p = build_anl8a1(refine=REFINE)
    mats, mmap = p.problem_at(0.0)
    core = Model.from_grid(p.grid, mats, mmap, bc=p.bc, kinetics=p.kinetics)
    t0 = time.perf_counter()
    count = [0]

    def on_step(t, flux, power):
        count[0] += 1
        if count[0] % 10 == 0:
            print(f"step {count[0]:4d} t={t:.3f} P={float(power):.5f} wall={time.perf_counter() - t0:.1f}s",
                  flush=True)

    with vv.Timer() as tm:
        res = core.transient(t_end=4.0, dt=DT, at=p.problem_at, device="cpu", time=TimeControl(scheme=SCHEME),
                             on_step=on_step)
    tt = np.asarray(res.times)
    at_ref = {str(t): float(res.power[np.argmin(np.abs(tt - t))]) for t in P_REFERENCE}
    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (
        f"plus uncommitted garnet/ changes by other work (not on this code path): {', '.join(dirty)}"
        if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7), OMP_NUM_THREADS=2 pinned to cores 0-5 under nice, shared "
                         "with other agents; wall time indicative")
    out = dict(provenance=prov, refine=REFINE, cells=int(30 * 28 * REFINE ** 2), dt=DT, scheme=SCHEME,
               k0=float(res.k0), steps=len(tt) - 1, seconds=tm.s, solve_seconds=float(res.solve_seconds),
               inner_iterations=int(res.total_inner_iterations), times=tt.tolist(),
               power=np.asarray(res.power).tolist(), at_ref=at_ref,
               stored_docstring=dict(source="garnet/benchmarks/anl_bss8.py comment (171d25f, 2026-07-17)",
                                     at_ref=STORED8),
               max_abs_diff_vs_stored=max(abs(at_ref[k] - v) for k, v in STORED8.items()),
               p_ref={str(k): v for k, v in P_REFERENCE.items()})
    vv.Report(__file__).save_json("transient-refine8.json", out)
    print(f"done k0={res.k0:.6f} P4={at_ref['4.0']:.4f} (stored 2.887) {tm.s:.1f}s "
          f"inners={out['inner_iterations']} max|diff|={out['max_abs_diff_vs_stored']:.4f}", flush=True)


if __name__ == "__main__":
    main()
