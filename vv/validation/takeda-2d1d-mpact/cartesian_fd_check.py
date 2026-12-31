"""Quarter-core Takeda model 1, case 2, on GARNET's Cartesian finite-difference
solvers: the layer-thickness sequence with the radial mesh fixed (diffusion and
SP3), radial refinement at fixed dz, and the angular-closure ladder SP3 ... SDP3.
CPU, a few minutes in total. Writes data/cartesian_fd.json.

    PYTHONPATH=../../.. python cartesian_fd_check.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

import garnet.solver as S
from garnet.benchmarks.takeda import REFERENCE_K, takeda1_materials
from garnet.grid import Grid

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
PURE = takeda1_materials()
MATS = [PURE["core"], PURE["reflector"], PURE["rod"], PURE["void"]]
BC = (("reflective", "vacuum"),) * 3          # quarter core, vacuum outer faces


def build(h, dz, case=2):
    nx, nz = int(round(25 / h)), int(round(25 / dz))
    xc, zc = (np.arange(nx) + 0.5) * h, (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(xc, xc, zc, indexing="ij")
    m = np.ones(X.shape, int)                                   # reflector
    m[(X < 15) & (Y < 15) & (Z < 15)] = 0                       # core
    m[(X > 15) & (X < 20) & (Y < 5)] = 2 if case == 2 else 3    # rod / void channel
    return Grid((nx, nx, nz), (25.0, 25.0, 25.0)), m


def solve(name, h, dz):
    g, m = build(h, dz)
    t = time.perf_counter()
    r = getattr(S, name)(g, MATS, material_map=m, bc=BC, device="cpu").solve(
        tol_k=1e-9, tol_source=1e-8)
    rec = dict(solver=name, h=h, dz=dz, k=float(r.k_eff),
               dk_pcm=(float(r.k_eff) - REFERENCE_K[2]) * 1e5,
               converged=bool(r.converged), seconds=time.perf_counter() - t)
    print(json.dumps(rec), flush=True)
    return rec


def main():
    out = []
    for name in ("DiffusionEigenSolver", "SP3UEigenSolver"):
        out += [solve(name, 1.25, dz) for dz in (5, 2.5, 1.25, 0.625, 0.3125)]
        out += [solve(name, h, 1.25) for h in (5, 2.5, 0.625)]
    for name in ("SDP1UEigenSolver", "SP5EigenSolver", "SDP2EigenSolver",
                 "SP7EigenSolver", "SDP3EigenSolver"):
        out += [solve(name, 1.25, dz) for dz in (1.25, 0.625)]
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "cartesian_fd.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
