"""One NEACRP fuel assembly coupled with GARNET's own thermal-hydraulic solver.

Experimental interface (docs/th_coupling.md). The neutronics is one unrodded
fuel assembly of the public NEACRP rod-ejection benchmark (case A2, position
(0, 1) of the quarter-core map) with its axial reflectors, reflective on its
four sides, at the rated power of one assembly (2775 MW / 157), on 2 x 2 x 57
cells. The thermal side is one channel of 264 rods on the benchmark's 16 fuel
layers, solved by the ``internal`` adapter. The data are those shipped in
``garnet/benchmarks/data/neacrp_pwr.json`` (transcribed from the MIT-licensed
code KOMODO); no private data are used.

The script makes the host calls of test problem TP1 with the internal solver
(``garnet.benchmarks.th_four_solvers``):

1. the coupled steady state with the critical boron search
   (``coupled_steady``, the host's default tolerances, at most 50 iterations);
2. a transient in implicit windows of 50 ms (``coupled_transient``) after the
   boron is changed by -22.81 ppm at t = 0 (about +0.25 dollar with the
   thermal fields frozen), for 0.5 s by default.

It prints the values that vv/verification/th-coupling/four-solvers.md records
for the run ``internal`` beside its own.

    python examples/th_coupled_assembly.py [t_end_in_s]
"""

import sys
import time

import numpy as np

from garnet.benchmarks.neacrp import build_neacrp_assembly
from garnet.benchmarks.neacrp_coupled import edits
from garnet.benchmarks.th_four_solvers import BORON_STEP_PPM, transient_stepper
from garnet.th import ChannelMap, apply_feedback, coupled_steady, coupled_transient
from garnet.th.adapters import make

FIELDS = ("fuel_temperature", "coolant_temperature", "coolant_density")
WINDOW = 0.05          # s
#: run "internal" of vv/verification/th-coupling/four-solvers.md
RECORD = dict(boron_ppm=446.3638, iterations=15, doppler_K=808.823, outlet_K=597.2608,
              power={0.1: 1.330829, 0.5: 1.248334, 1.0: 1.182090, 2.0: 1.126080})


def run(t_end=0.5, window=WINDOW):
    t0 = time.perf_counter()
    model = build_neacrp_assembly("A2", position=(0, 1), refine=1, nz=57)
    problem = model.thermal_problem()                  # SI units, one channel
    thermal = make("internal", problem)                # the adapter, by name
    # neutronics cells (cm) to thermal cells (m); the fuel starts 30 cm above the bottom
    cmap = ChannelMap.from_grid(model.grid, model.channel, problem.z_faces,
                                z_offset=model.heated_bottom)
    fill = {name: np.nan for name in FIELDS}           # cells without a channel
    neutronics = model.critical_boron_stepper()

    # 1. steady state: fixed point on the three thermal fields, boron through the monitor
    steady = coupled_steady(neutronics, thermal, cmap, fill=fill, max_iterations=50,
                            monitor=lambda n, t: dict(boron=float(n.boron)))
    s = edits(model, thermal, cmap, steady.power_density)
    out = dict(converged=steady.converged, iterations=steady.iterations,
               boron_ppm=steady.history[-1].monitor["boron"], k_eff=steady.k_eff,
               residual=steady.residual, balance=thermal.balance(),
               doppler_K=s["doppler_K"], centre_max_K=s["centre_max_K"],
               outlet_K=s["outlet_K"])

    # 2. transient: feedback to the transient stepper, initialise it, switch the thermal side
    stepper = transient_stepper(model, boron_step=BORON_STEP_PPM)
    apply_feedback(stepper, steady.response, cmap, fill)
    stepper.initialize(window)
    thermal.start_transient(time=0.0)

    def power(n, t):
        return dict(power=edits(model, t, cmap, n.power_density())["power_fraction"])

    p0 = power(stepper, thermal)["power"]
    tr = coupled_transient(stepper, thermal, cmap, fill=fill, window=window, t_end=t_end,
                           scheme="implicit", monitor=power)
    out.update(times=tr.times, relative_power=np.array([w.monitor["power"] / p0
                                                        for w in tr.windows]),
               passes=tr.iterations, all_windows_converged=tr.converged,
               seconds=time.perf_counter() - t0)
    return out


def main(argv):
    t_end = float(argv[1]) if len(argv) > 1 else 0.5
    out = run(t_end)
    print(f"steady: converged {out['converged']} in {out['iterations']} iterations "
          f"(record {RECORD['iterations']})")
    print(f"  critical boron {out['boron_ppm']:.4f} ppm (record {RECORD['boron_ppm']}), "
          f"k = {out['k_eff']:.8f}")
    print("  residual " + ", ".join(f"{k} {v:.2e}" for k, v in out["residual"].items()))
    print(f"  energy balance {out['balance']:.1e}")
    print(f"  Doppler temperature {out['doppler_K']:.3f} K (record {RECORD['doppler_K']}), "
          f"highest centre {out['centre_max_K']:.1f} K, outlet {out['outlet_K']:.4f} K "
          f"(record {RECORD['outlet_K']})")
    print(f"transient: boron {BORON_STEP_PPM} ppm at t = 0, implicit windows of "
          f"{WINDOW * 1e3:g} ms, every window converged: {out['all_windows_converged']}")
    for t, p, n in zip(out["times"], out["relative_power"], out["passes"]):
        ref = RECORD["power"].get(round(float(t), 6))
        note = "" if ref is None else f"   (record {ref:.6f})"
        print(f"  t = {t:5.2f} s  P/P0 = {p:.6f}  passes {n}{note}")
    print(f"wall time {out['seconds']:.1f} s")


if __name__ == "__main__":
    main(sys.argv)
