"""LRA-2D coupled adaptive-BDF benchmark (CPU): run the example, store JSON with provenance.

    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_cases.py            # refine 4 (paper mesh)
    OMP_NUM_THREADS=1 PYTHONPATH=../../.. python run_cases.py --refine 2 # cost probe

Runs, unchanged,

    examples/lra2d_bdf_benchmark.py --refine R --cherezov-controls --include-history

(h0 1e-6 s, RTOL 1e-5, automatic BDF1-5, implicit adiabatic/Doppler feedback,
assembly thermal zones, axial buckling, separate rods-out eigenvalue) and writes
data/lra2d-refine<R>.json = the example's payload + provenance + wall time.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "common"))
import vvtools as vv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine", type=int, default=4)
    args = ap.parse_args()
    R = vv.Report(__file__)
    cmd = [sys.executable, str(REPO / "examples" / "lra2d_bdf_benchmark.py"), "--refine", str(args.refine),
           "--cherezov-controls", "--include-history", "--quiet"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "lra.json"
        env = dict(os.environ, PYTHONPATH=str(REPO))
        with vv.Timer() as t:
            subprocess.run(cmd + ["--output", str(out)], check=True, cwd=REPO, env=env)
        payload = json.loads(out.read_text())
    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (f"plus uncommitted garnet/ changes: {', '.join(dirty)}"
                                                          if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7) capped to 3 cores and shared with other work; one "
                         "compute process; wall times indicative, step/iteration counts portable")
    prov["command"] = "PYTHONPATH=. " + " ".join(["python"] + cmd[1:]).replace(str(REPO) + "/", "")
    payload["provenance"] = prov
    payload["process_wall_seconds"] = t.s
    R.save_json(f"lra2d-refine{args.refine}.json", payload)
    g = payload["garnet"]
    print(f"refine {args.refine}: {t.s:.1f} s wall, march {g['solve_seconds']:.1f} s, "
          f"{g['steps']}/{g['rejected_steps']} steps, k_in {g['rods_in']:.8f} k_out {g['rods_out']:.8f}")


if __name__ == "__main__":
    main()
