"""Langenbuch/LMW 3-D kinetics on finer meshes, against the QUANDRY trace.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_fine_mesh.py \
        --refine 4 --dt 0.1 --device gpu --out DIR [--t-end 60]
        [--top-reflector-rods reflector|fuel]

The transient of run_cases.py (``march``: TransientSolver on
build_langenbuch(refine), corners filled with reflector, BDF2, default
tol_step) on the given mesh (20/refine cm cells) and step, on any device.
Writes DIR/lmw-r<refine>-dt<dt>.json:

    k0, steps, inners, seconds, t_peak, p_peak, p_end
    quandry       {t: [P_garnet, P_QUANDRY, P_garnet/P_QUANDRY - 1]} at the
                  times of garnet.benchmarks.langenbuch.POWER_REFERENCE_QUANDRY
                  (0, 5, 10, 20, 30, 40, 50, 60 s; Smith 1979 Table 6-10,
                  QUANDRY without the rod-cusping adjustment)
    smith         the same against POWER_REFERENCE_SMITH (Smith 1979 Table
                  6-13, Richardson-extrapolated CUBBOX, ~1 %)
--top-reflector-rods fuel (file name lmw-r<refine>-dt<dt>-fuel.json): the
top-reflector rod positions as fuel 1 rodded, Smith's Fig. A4-13.
    times, power  the full trace, every step
    provenance    host, device, versions, the staging record (PROVENANCE.txt)

Cluster runs: slurm/stage_and_submit_langenbuch_fine.sh (GH200).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))

from garnet import TransientSolver  # noqa: E402
from garnet.benchmarks import build_langenbuch  # noqa: E402
from garnet.benchmarks.langenbuch import (PEAK_REFERENCE,  # noqa: E402
                                          POWER_REFERENCE_QUANDRY, POWER_REFERENCE_SMITH)


def provenance(device):
    import scipy
    info = dict(date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=platform.node(),
                machine=platform.machine(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, device=device,
                threads=os.environ.get("OMP_NUM_THREADS", "default"),
                job=os.environ.get("SLURM_JOB_ID"))
    if device != "cpu":
        try:
            import cupy
            from cupy.cuda import runtime
            name = runtime.getDeviceProperties(0)["name"]
            info.update(cupy=cupy.__version__,
                        gpu=name.decode() if isinstance(name, bytes) else name)
        except Exception as exc:  # noqa: BLE001
            info["gpu"] = f"unavailable: {exc}"
    stage = REPO / "PROVENANCE.txt"          # written by slurm/stage_repo.sh
    if stage.exists():
        info["staging"] = stage.read_text()
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refine", type=int, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--t-end", type=float, default=60.0)
    ap.add_argument("--scheme", default="bdf2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-reflector-rods", default="reflector", choices=("reflector", "fuel"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    suffix = "" if a.top_reflector_rods == "reflector" else f"-{a.top_reflector_rods}"
    path = os.path.join(a.out, f"lmw-r{a.refine}-dt{a.dt:g}{suffix}.json")
    print(f"Langenbuch refine {a.refine} ({20.0 / a.refine:g} cm), dt {a.dt:g} s, "
          f"{a.scheme}, t_end {a.t_end:g} s, device {a.device} -> {path}", flush=True)

    prob = build_langenbuch(refine=a.refine, top_reflector_rods=a.top_reflector_rods)
    t0 = time.perf_counter()
    r = TransientSolver(prob.grid, prob.problem_at, prob.kinetics, bc=prob.bc,
                        device=a.device).solve(t_end=a.t_end, dt=a.dt,
                                               time_scheme=a.scheme, verbose=True)
    seconds = time.perf_counter() - t0
    t = np.asarray(r.times, dtype=float)
    p = np.asarray(r.power, dtype=float)
    i = int(np.argmax(p))
    def against(ref):
        out = {}
        for tq, pq in ref.items():
            if tq <= a.t_end + 1e-9:
                j = int(np.argmin(np.abs(t - tq)))
                out[f"{tq:g}"] = [float(p[j]), pq, float(p[j] / pq - 1.0)]
        return out

    quandry, smith = against(POWER_REFERENCE_QUANDRY), against(POWER_REFERENCE_SMITH)
    rec = dict(case="langenbuch3d", refine=a.refine, h_cm=20.0 / a.refine, dt=a.dt,
               scheme=a.scheme, t_end=a.t_end, cells=int(np.prod(prob.grid.shape)),
               k0=float(r.k0), steps=len(t) - 1, inners=int(r.total_inner_iterations),
               seconds=seconds, t_peak=float(t[i]), p_peak=float(p[i]), p_end=float(p[-1]),
               peak_reference=dict(t=PEAK_REFERENCE[0], p=PEAK_REFERENCE[1]),
               top_reflector_rods=a.top_reflector_rods,
               quandry=quandry,
               quandry_source="garnet.benchmarks.langenbuch.POWER_REFERENCE_QUANDRY "
                              "(Smith 1979 Table 6-10, QUANDRY without cusping adjustment)",
               smith=smith,
               smith_source="garnet.benchmarks.langenbuch.POWER_REFERENCE_SMITH "
                            "(Smith 1979 Table 6-13, Richardson-extrapolated CUBBOX)",
               times=t.tolist(), power=p.tolist(), provenance=provenance(a.device))
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"RESULT refine={a.refine} dt={a.dt:g} k0={rec['k0']:.7f} peak {rec['p_peak']:.5f} "
          f"at {rec['t_peak']:.2f} s, P(60)={rec['p_end']:.5f}, {rec['steps']} steps, "
          f"{rec['inners']} inners, {seconds:.1f} s", flush=True)
    for tq, (pg, pq, rel) in smith.items():
        print(f"  t={tq:>3} s  P={pg:.5f}  Smith ref. {pq:.4f}  {100 * rel:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
