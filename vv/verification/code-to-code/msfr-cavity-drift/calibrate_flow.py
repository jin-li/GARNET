"""Recompute the calibrated flow copy, garnet/benchmarks/data/msfr_cavity_flow.json
(about 5 min on one CPU; not part of `make data`).

    PYTHONPATH=../../../.. python calibrate_flow.py [--out PATH]

Unknowns: the K x K coefficients a_kl of garnet.benchmarks.msfr_cavity.CavityFlow
(lid power p = 16). Residuals, by nonlinear least squares (scipy trf):

* the step 0.1 velocity centerlines (u_x, u_y on AA' and BB') against the
  participants' mean, per lid speed;
* the step 0.3 temperature centerlines, T - 900 K relative to its maximum,
  without the two points at each wall (extrapolated). Step 0.3 has no
  conduction (Pr = 3e5): rho c_p u.grad T = Q - gamma (T - 900 K) is solved by
  GARNET's precursor transport with decay gamma / rho c_p, Q the diffusion
  step 0.2 power density, 100 x 100 cells;
* a smoothness penalty sqrt(w) (k^2 + l^2) a_kl, w = 1e-9: without it the
  fit meets the data with high-order ripples that the real flow (Re = 40)
  does not have (the report's maps).

Start: the linear fit to the velocity centerlines alone. Step 1.1 (the drift)
is not used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))

from garnet.benchmarks import msfr_cavity as mc      # noqa: E402


def residuals(params, flow, phi, T_ref, smooth):
    flow.a = params.reshape(flow.K, flow.K)
    res = []
    for line, (s, ux, uy) in mc.reference_velocity().items():
        x, y = (s, np.full_like(s, 100.0)) if line == "AA" else (np.full_like(s, 100.0), s)
        u, v = flow.velocity(x, y)
        res += [(u - ux) / mc.LID_SPEED, (v - uy) / mc.LID_SPEED]
    T = mc.temperature(flow, phi.shape[1], phi)
    for line in ("AA", "BB"):
        rise = mc.centerline(T, line) - 900.0
        res.append((rise - T_ref[line])[2:-2] / T_ref[line].max())
    k = np.arange(flow.K)
    res.append(np.sqrt(smooth) * ((k[:, None] ** 2 + k[None, :] ** 2) * flow.a).ravel())
    return np.concatenate(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--cells", type=int, default=100)
    ap.add_argument("--smooth", type=float, default=1e-9)
    ap.add_argument("--out", default=str(mc.DATA / "msfr_cavity_flow.json"))
    a = ap.parse_args()
    _, phi, _ = mc.solve("diffusion", a.cells)
    ref = mc.reference_profiles()
    T_ref = {line: ref[f"T_{line}"][1].mean(axis=1) - 900.0 for line in ("AA", "BB")}
    flow = mc.CavityFlow.fitted_to_centerlines(K=a.K, lid_power=16)
    sol = least_squares(residuals, flow.a.ravel(), args=(flow, phi, T_ref, a.smooth),
                        method="trf", x_scale="jac", max_nfev=60, verbose=1)
    flow.a = sol.x.reshape(a.K, a.K)
    disc = {}
    for line, (s, ux, uy) in mc.reference_velocity().items():
        x, y = (s, np.full_like(s, 100.0)) if line == "AA" else (np.full_like(s, 100.0), s)
        u, v = flow.velocity(x, y)
        disc[f"ux_{line}"] = 100 * mc.discrepancy(u, ux)
        disc[f"uy_{line}"] = 100 * mc.discrepancy(v, uy)
    T = mc.temperature(flow, a.cells, phi)
    for line in ("AA", "BB"):
        disc[f"T_{line}"] = 100 * mc.discrepancy(mc.centerline(T, line) - 900.0, T_ref[line])
    print({k: round(v, 3) for k, v in disc.items()})
    old = json.loads((mc.DATA / "msfr_cavity_flow.json").read_text())
    record = dict(description=old["description"], K=a.K, p=16, smooth=a.smooth,
                  calibration_cells=a.cells, discrepancy_percent=disc, a=sol.x.tolist())
    Path(a.out).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
