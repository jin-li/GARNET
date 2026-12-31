"""CNRS MSFR cavity benchmark, steady state: compute every number of the
report and write data/*.json (+ data/fields.npz for the maps).

    PYTHONPATH=../../../.. python run_cases.py        # about 6 min on one CPU

The case is garnet.benchmarks.msfr_cavity. Steps 0.2 (static fuel) and 1.1
(circulating fuel) with diffusion, SP3 and S_N (3 polar x 8 azimuthal) on 50,
100 and 200 cells per side; the step 0.1 velocity and step 0.3 temperature
of the flow copy; the copy family that matches the velocity centerlines
alone; the adjoint-weighted beta_eff (diffusion, SP3).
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
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))

from garnet.benchmarks import msfr_cavity as mc      # noqa: E402

MESHES = (50, 100, 200)
METHODS = ("diffusion", "sp3", "sn")


def provenance() -> dict:
    """As vvtools.provenance (which needs matplotlib), plus the dirty flag."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                  timeout=120).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    import scipy
    return dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
                commit=git("rev-parse", "--short", "HEAD"),
                branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                host=platform.node(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                threads=os.environ.get("OMP_NUM_THREADS", "default"))


def profiles_of(flux, prec):
    fission, delayed = mc.physical_rates(flux, prec)
    return dict(fiss_AA=mc.centerline(fission, "AA"), DNP_AA=mc.centerline(delayed, "AA"),
                DNP_BB=mc.centerline(delayed, "BB"))


def compare(profile, name, ref):
    _, table = ref[name]
    return dict(mean=100 * mc.discrepancy(profile, table.mean(axis=1)),
                per_code={c: 100 * mc.discrepancy(profile, table[:, j])
                          for j, c in enumerate(mc.CODES)})


def flow_record(flow, label, static_flux, ref):
    """The copy's step 0.1 velocity and step 0.3 temperature against the codes."""
    out = dict(label=label, velocity={}, temperature={})
    for line, (s, ux, uy) in mc.reference_velocity().items():
        x, y = (s, np.full_like(s, 100.0)) if line == "AA" else (np.full_like(s, 100.0), s)
        u, v = flow.velocity(x, y)
        out["velocity"][line] = dict(ux=u.tolist(), uy=v.tolist(),
                                     disc_ux=100 * mc.discrepancy(u, ux),
                                     disc_uy=100 * mc.discrepancy(v, uy))
    T = mc.temperature(flow, 100, static_flux)
    for line in ("AA", "BB"):
        _, table = ref[f"T_{line}"]
        prof = mc.centerline(T, line)
        out["temperature"][line] = dict(T=prof.tolist(), disc_rise=100 * mc.discrepancy(
            prof - 900.0, table.mean(axis=1) - 900.0))
    return out, T


def main():
    t_all = time.perf_counter()
    ref = mc.reference_profiles()
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    calibrated = mc.CavityFlow.calibrated()

    # the codes among themselves (the benchmark's own spread)
    spread = {}
    for name, (_, table) in ref.items():
        avg = table.mean(axis=1)
        base = avg - 900.0 if name.startswith("T_") else avg
        spread[name] = [100 * mc.discrepancy((table[:, j] - 900.0) if name.startswith("T_")
                                             else table[:, j], base) for j in range(table.shape[1])]

    # steps 0.2 and 1.1
    steps = []
    for method in METHODS:
        for cells in MESHES:
            t0 = time.perf_counter()
            k_s, phi_s, c_s = mc.solve(method, cells)
            k_c, phi_c, c_c = mc.solve(method, cells, calibrated)
            rec = dict(method=method, cells=cells, k_static=k_s, k_circ=k_c,
                       rho_static=mc.reactivity(k_s),
                       drho=mc.reactivity(k_c) - mc.reactivity(k_s),
                       seconds=time.perf_counter() - t0)
            static_p, circ_p = profiles_of(phi_s, c_s), profiles_of(phi_c, c_c)
            rec["fiss_AA"] = compare(static_p["fiss_AA"], "fiss_dens_AA", ref)
            for line in ("AA", "BB"):
                rec[f"DNP_{line}"] = compare(circ_p[f"DNP_{line}"], f"DNP_{line}", ref)
            if cells == max(MESHES):
                rec["profiles"] = dict(fiss_AA=static_p["fiss_AA"].tolist(),
                                       DNP_AA=circ_p["DNP_AA"].tolist(),
                                       DNP_BB=circ_p["DNP_BB"].tolist(),
                                       DNP_AA_static=profiles_of(phi_s, c_s)["DNP_AA"].tolist())
            if method in ("diffusion", "sp3"):
                adj = mc.adjoint(method, cells)
                F = np.tensordot(mc.NU * mc.SIGMA_F, phi_c, axes=1) / k_c
                local = np.array([b / l * F for b, l in zip(mc.BETA, mc.DECAY)])
                b_s = mc.beta_effective(adj, phi_s, c_s, k_s)
                b_c = mc.beta_effective(adj, phi_c, c_c, k_c)
                b_l = mc.beta_effective(adj, phi_c, local, k_c)
                rec.update(beta_eff_static=b_s, beta_eff_circ=b_c,
                           drho_identity=1e5 * (b_c - b_l) / k_c,
                           beta_physical_circ=float(np.tensordot(mc.DECAY, c_c, axes=1).sum()
                                                    / F.sum()))
            steps.append(rec)
            print(f"{method:9s} {cells:3d}: rho {rec['rho_static']:7.1f}  drho {rec['drho']:7.2f}"
                  f"  DNP {rec['DNP_AA']['mean']:.2f}/{rec['DNP_BB']['mean']:.2f} %"
                  f"  ({rec['seconds']:.0f} s)", flush=True)

    # the flow copy: calibrated, and copies fitted to the velocity centerlines alone
    _, phi100, _ = mc.solve("diffusion", 100)
    k100 = next(r["k_static"] for r in steps if r["method"] == "diffusion" and r["cells"] == 100)
    flows, T_cal = [], None
    rec, T_cal = flow_record(calibrated, "calibrated", phi100, ref)
    rec["drho_100"] = next(r["drho"] for r in steps if r["method"] == "diffusion" and r["cells"] == 100)
    flows.append(rec)
    for p in (6, 8, 10, 12, 16, 24):
        copy = mc.CavityFlow.fitted_to_centerlines(K=10, lid_power=p)
        rec, _ = flow_record(copy, f"centerlines, p = {p}", phi100, ref)
        k_c, _, _ = mc.solve("diffusion", 100, copy)
        rec.update(lid_power=p, drho_100=mc.reactivity(k_c) - mc.reactivity(k100))
        flows.append(rec)
        print(f"copy p={p:2d}: T rise {rec['temperature']['AA']['disc_rise']:.1f}/"
              f"{rec['temperature']['BB']['disc_rise']:.1f} %  drho {rec['drho_100']:.2f}", flush=True)

    # maps of the calibrated copy (speed, temperature) at 200 x 200
    g = mc.grid(200)
    ux, uy, _ = calibrated.face_velocity(g)
    speed = np.hypot(0.5 * (ux[1:, :, 0] + ux[:-1, :, 0]), 0.5 * (uy[:, 1:, 0] + uy[:, :-1, 0]))
    _, phi200, _ = mc.solve("diffusion", 200)
    np.savez_compressed(data / "fields.npz", speed=(speed / 100.0).astype(np.float32),
                        temperature=mc.temperature(calibrated, 200, phi200).astype(np.float32))

    record = dict(provenance=provenance(),
                  note=("computed on the uncommitted feature/precursor-drift working tree "
                        "(base 199dac6); the case and data are those committed with it"),
                  reference_reactivity=mc.REFERENCE_REACTIVITY, moltres=mc.MOLTRES_REACTIVITY,
                  spread=spread, steps=steps, flows=flows,
                  seconds=time.perf_counter() - t_all)
    (data / "cases.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"done in {record['seconds']:.0f} s")


if __name__ == "__main__":
    main()
