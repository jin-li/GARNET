"""LRA-2D static-convergence ladder (rods in / rods out) on current code.

    OMP_NUM_THREADS=2 PYTHONPATH=../../.. python run_static.py

Reproduces the README's "Static convergence" table (18 August 2026): raw
rods-in and rods-out eigenvalues of the corrected LRA-2D (original ANL-7416
reflector absorptions, axial buckling 1e-4 cm-2) on the cell-centred FV mesh
at refine 1, 2, 4, 8, 15 cells per 15 cm assembly, solved exactly as
garnet.benchmarks.lra.lra2d_static_keff does (DiffusionEigenSolver, CPU,
tol_k 2e-9, tol_source 2e-8), but keeping the iteration counts and solve
time. Writes data/lra2d-static-ladder.json.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "common"))
sys.path.insert(0, str(REPO))
import vvtools as vv  # noqa: E402

from garnet.benchmarks.lra import build_lra2d  # noqa: E402
from garnet.solver import DiffusionEigenSolver  # noqa: E402

REFINES = (1, 2, 4, 8, 15)
TOL = {"tol_k": 2e-9, "tol_source": 2e-8}   # lra2d_static_keff's defaults


def main():
    rows = []
    for refine in REFINES:
        for control in ("in", "out"):
            problem = build_lra2d(refine=refine, control=control, axial_buckling=True)
            materials, material_map = problem.problem_at(0.0)
            r = DiffusionEigenSolver(problem.grid, materials, material_map, bc=problem.bc,
                                     device="cpu").solve(**TOL)
            assert r.converged, (refine, control)
            rows.append(dict(refine=refine, cell_cm=15.0 / refine, control=control,
                             cells=int(problem.grid.shape[0] * problem.grid.shape[1]),
                             k_eff=float(r.k_eff), outer_iterations=int(r.outer_iterations),
                             inner_iterations=int(r.inner_iterations), solve_seconds=float(r.solve_seconds)))
            print(f"refine {refine:2d} rods {control:3s} k={r.k_eff:.8f} outers={r.outer_iterations:4d} "
                  f"inners={r.inner_iterations:6d} t={r.solve_seconds:6.2f}s", flush=True)
    prov = vv.provenance()
    dirty = subprocess.run(["git", "-c", f"safe.directory={REPO}", "status", "--porcelain", "--", "garnet"],
                           cwd=REPO, capture_output=True, text=True).stdout.split("\n")
    dirty = [ln[3:] for ln in dirty if ln.strip()]
    prov["code_state"] = (f"commit {prov['commit']}, " + (
        f"plus uncommitted garnet/ changes by other work (not on this code path): {', '.join(dirty)}"
        if dirty else "garnet/ clean"))
    prov["host_note"] = ("WSL2 laptop (i5-1145G7), OMP_NUM_THREADS=2 pinned to cores 0-5 under nice, shared "
                         "with other agents; one compute process; wall times indicative, counts portable")
    vv.Report(__file__).save_json("lra2d-static-ladder.json", dict(
        provenance=prov,
        setup=dict(solver="DiffusionEigenSolver (cell-centred FV, CPU)", tolerances=TOL, axial_buckling=True,
                   refines=list(REFINES), note="as garnet.benchmarks.lra.lra2d_static_keff"),
        references={"anl_original": {"in": 0.99633, "out": 1.01546},
                    "dif3d_fine_mesh_rods_in": 0.996325,
                    "cherezov_femcore": {"in": 0.99639, "out": 1.01550}},
        rows=rows))


if __name__ == "__main__":
    main()
