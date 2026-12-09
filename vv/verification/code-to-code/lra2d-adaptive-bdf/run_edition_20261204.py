"""2026-12-04 edition of the adaptive-BDF LRA report: rerun its CPU cases on current code.

    OMP_NUM_THREADS=2 PYTHONPATH=../../../.. python run_edition_20261204.py [name ...]

The August/October records in data/ used the joined ("concatenated")
predictor error norm. Adaptive BDF now defaults to the blockwise norm (audit
O11), so every CPU case is rerun here with the DEFAULT norm (no norm option
passed) and written to data-2026-12-04/<name>.json, next to the old files,
which are kept unchanged. Each case runs examples/lra2d_bdf_benchmark.py's
own main() in-process with the arguments listed in CASES (same arguments as
the stored case blocks: refine, h0 1e-6 s, max order 5, implicit feedback,
assembly or cell thermal zones, rtol, automatic order, rejection policy) plus
--include-history; provenance, the argument list and the wall time are added
to the payload.

Cases whose name ends in "-concatenated" pass error_norm="concatenated"
through a wrapper of run_lra2d_cpu (current code, old norm) to separate the
norm change from the other code changes since August.

Existing outputs are skipped (rerun by deleting the file). Names may be
given to run a subset. One line per case on stdout.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = HERE / "data-2026-12-04"
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(REPO))
import vvtools as vv  # noqa: E402

_spec = importlib.util.spec_from_file_location("lra2d_bdf_benchmark", REPO / "examples" / "lra2d_bdf_benchmark.py")
EX = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EX)
_RUN = EX.run_lra2d_cpu

BASE = ["--dt", "1e-6", "--implicit-feedback", "--adaptive-max-dt", "0.1", "--include-history", "--quiet"]


def bdf(refine, zones, rtol, *extra):
    return ["--refine", str(refine), "--order", "5", "--automatic-order", "--thermal-zones", zones,
            "--adaptive-rtol", rtol, *BASE, *extra]


def be(refine, zones, rtol, *extra):
    return ["--refine", str(refine), "--order", "1", "--thermal-zones", zones, "--adaptive-rtol", rtol,
            *BASE, *extra]


ERR = ["--adaptive-rejection-strategy", "error", "--adaptive-reject-max-factor", "0.5"]
STATIC = ["--include-static-endpoints"]
CASES = {
    # assembly-zone tolerance ladder and matched BE (old bdf5-rtol-*, backward-euler-rtol-1e-4, summary ladder)
    "bdf5-rtol-1e-3": bdf(4, "assembly", "1e-3"),
    "bdf5-rtol-1e-4": bdf(4, "assembly", "1e-4"),
    "bdf5-rtol-1e-5": bdf(4, "assembly", "1e-5"),
    "bdf5-rtol-1e-6": bdf(4, "assembly", "1e-6"),
    "backward-euler-rtol-1e-4": be(4, "assembly", "1e-4"),
    # cell-local model: temporal reference, matched pair, spatial ladder
    "bdf5-cell-refine4-rtol-1e-6": bdf(4, "cell", "1e-6"),
    "bdf5-cell-refine4-rtol-1e-3": bdf(4, "cell", "1e-3"),
    "backward-euler-cell-refine4-rtol-1e-4": be(4, "cell", "1e-4"),
    "bdf5-cell-refine4-rtol-1e-5": bdf(4, "cell", "1e-5", *STATIC),
    "bdf5-cell-refine1-rtol-1e-5": bdf(1, "cell", "1e-5", *STATIC),
    "bdf5-cell-refine2-rtol-1e-5": bdf(2, "cell", "1e-5", *STATIC),
    "bdf5-cell-refine8-rtol-1e-5": bdf(8, "cell", "1e-5"),
    "bdf5-cell-refine15-rtol-1e-5": bdf(15, "cell", "1e-5", *STATIC),
    # rejection policy (error-scaled retry, cap 0.5) against factor two
    "bdf5-cell-refine4-rtol-1e-3-errscaled": bdf(4, "cell", "1e-3", *ERR),
    "bdf5-cell-refine4-rtol-1e-5-errscaled": bdf(4, "cell", "1e-5", *ERR),
    # same code, old norm: attribution of the change
    "bdf5-cell-refine4-rtol-1e-3-concatenated": bdf(4, "cell", "1e-3"),
    "backward-euler-cell-refine4-rtol-1e-4-concatenated": be(4, "cell", "1e-4"),
}
# Added after the first pass: with the blockwise norm BDF5 at rtol 1e-3 hits the first peak to
# ~0.02 %, far below any affordable BE run, so the matched comparison also uses looser BDF5
# tolerances and more BE tolerances on the cell model.
for _r in ("3e-4", "2e-4", "5e-5", "3e-5", "1e-3", "5e-6"):
    CASES[f"backward-euler-cell-refine4-rtol-{_r}"] = be(4, "cell", _r)
for _r in ("1e-2", "3e-3", "3e-2"):
    CASES[f"bdf5-cell-refine4-rtol-{_r}"] = bdf(4, "cell", _r)
# 1 cm temporal check: the 1 cm rtol-1e-5 first peak moved +0.94 % against the old record while
# the 3.75 cm one moved +0.07 %; a tight 1 cm run tells which is temporally converged.
CASES["bdf5-cell-refine15-rtol-1e-6"] = bdf(15, "cell", "1e-6")
# timing repeats (counts are deterministic; best of three for the wall-time comparisons)
for _n in ("bdf5-cell-refine4-rtol-1e-3", "bdf5-cell-refine4-rtol-1e-3-errscaled"):
    for _k in (2, 3):
        CASES[f"{_n}-repeat{_k}"] = CASES[_n]


def provenance():
    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (
        f"plus uncommitted garnet/ changes by other work (not on this code path): {', '.join(dirty)}"
        if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7), OMP_NUM_THREADS=2 pinned to cores 0-5 under nice, shared "
                         "with other agents; one compute process; wall times indicative, counts portable")
    return prov


def run_case(name):
    out = OUT / f"{name}.json"
    if out.exists():
        print(f"skip {name} (exists)", flush=True)
        return
    norm = "concatenated" if name.endswith("-concatenated") else None

    def wrapped(*a, adaptive_bdf=None, **k):
        if norm and adaptive_bdf is not None:
            adaptive_bdf = dict(adaptive_bdf, error_norm=norm)
        return _RUN(*a, adaptive_bdf=adaptive_bdf, **k)

    EX.run_lra2d_cpu = wrapped
    argv = CASES[name] + ["--output", str(out)]
    sys.argv = ["lra2d_bdf_benchmark.py", *argv]
    t0 = time.perf_counter()
    try:
        EX.main()
    finally:
        EX.run_lra2d_cpu = _RUN
    wall = time.perf_counter() - t0
    payload = json.loads(out.read_text())
    payload["provenance"] = provenance()
    payload["provenance"]["command"] = ("PYTHONPATH=. python examples/lra2d_bdf_benchmark.py "
                                        + " ".join(a for a in CASES[name]))
    payload["provenance"]["error_norm"] = norm or "default (blockwise)"
    payload["process_wall_seconds"] = wall
    out.write_text(json.dumps(payload, indent=1) + "\n")
    g = payload["garnet"]
    print(f"done {name}: wall {wall:.1f}s march {g['solve_seconds']:.1f}s steps {g['steps']}/{g['rejected_steps']} "
          f"inner {g['inner_iterations']} P1 {g['first_peak_power_w_cm3']:.2f} at {g['first_peak_time_s']:.5f}",
          flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(CASES)
    for n in names:
        if n not in CASES:
            raise SystemExit(f"unknown case {n}")
    for n in names:
        run_case(n)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
