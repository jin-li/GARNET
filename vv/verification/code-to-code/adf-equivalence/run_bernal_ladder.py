"""Bernal 3D mesh ladder past r = 6: one refinement per call.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_bernal_ladder.py <r> [tight]

Writes data/bernal_ladder/r<r>.json (ADF off and on, run() of
examples/bernal_adf_benchmark.py, tol_k 1e-9 / tol_source 1e-8). With
`tight`, solves ADF off and on again at tol_k 1e-10 / tol_source 1e-9 /
inner floor 1e-12 and writes r<r>_tight.json: the iteration-floor check of
the ladder's k trend. Core map: examples/bernal_adf_benchmark.paper_map,
checked against the paper's Figs. 5, 6 and 8 on 2026-12-07 (the ladder of
2026-12-05 used the earlier provisional_map, fuel at the inner corners).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from examples import bernal_adf_benchmark as ber  # noqa: E402

r = int(sys.argv[1])
tight = "tight" in sys.argv[2:]
R = vv.Report(__file__)
(R.data / "bernal_ladder").mkdir(exist_ok=True)
base = ber.paper_map()
runs = []
for on in (False, True):
    if tight:
        t0 = time.perf_counter()
        solver, m = ber.make_problem(base, r, on)
        res = solver.solve(tol_k=1e-10, tol_source=1e-9, inner_rtol_floor=1e-12)
        out = dict(refinement=r, adf=on, k_eff=res.k_eff, converged=bool(res.converged),
                   outer_iterations=res.outer_iterations, inner_iterations=res.inner_iterations,
                   solve_seconds=res.solve_seconds, wall_seconds=time.perf_counter() - t0,
                   tol=dict(tol_k=1e-10, tol_source=1e-9, inner_rtol_floor=1e-12))
    else:
        out = ber.run(base, r, on)
    runs.append(out)
    print(f"RESULT r={r} adf={on} tight={tight} k={out['k_eff']:.8f} outers={out['outer_iterations']} "
          f"inners={out['inner_iterations']} t={out['solve_seconds']:.1f}s", flush=True)
R.save_json(f"bernal_ladder/r{r}{'_tight' if tight else ''}.json",
            dict(provenance=vv.provenance(), map="paper_map (Figs. 5, 6, 8 of the paper; checked 2026-12-07)",
                 valkin=ber.VALKIN, parcs=ber.PARCS, runs=runs))
