"""preCICE participant for the S_N <-> conduction coupling tests.

    python participant.py neutronics CONFIG OUT.npz                 # steady
    python participant.py thermal    CONFIG OUT.npz
    python participant.py neutronics CONFIG OUT.npz transient WINDOW
    python participant.py thermal    CONFIG OUT.npz transient WINDOW

Both roles build the identical problem (garnet.benchmarks.sn_thermal_toy) and
the identical vertex set, so preCICE's nearest-neighbour mapping is the
identity and the data cross bit-exact. Both run the same participant loop,
garnet.coupling_backends.PreciceAdapter, on a stepper:

* steady: pseudo-time steppers (garnet.steady_steppers) -- the S_N
  eigenvalue solve (writes Power, W/cm^3, reads Temperature) and the steady
  conduction solve (writes Temperature, reads Power);
* transient: the S_N transient (SNTransientStepper, one backward-Euler step
  per window of width WINDOW) and transient conduction, both from the
  coupled steady state (computed identically in both processes), with the
  toy's reactivity insertion at t > 0.

The coupling scheme -- implicit or explicit windows -- is entirely the
configuration's (make_config.py).

OUT.npz: every solve's output (thermal: the temperature at the vertices;
neutronics: k (steady) or the power (transient)), the final fields, the
pseudo / physical time and step count (after the rollbacks), the iterations
of each window, and for the transient neutronics the power trace.
"""

import os
import sys

import numpy as np
import precice

import garnet.benchmarks.sn_thermal_toy as toy
from garnet.coupling_backends import PreciceAdapter
from garnet.steady_steppers import power_density_field, temperature_field

role, config, out = sys.argv[1], sys.argv[2], sys.argv[3]
transient = len(sys.argv) > 4 and sys.argv[4] == "transient"
#: GARNET_TEST_DEVICE=gpu: the solves on the device (as the in-process tests)
problem = toy.build(device=os.environ.get("GARNET_TEST_DEVICE", "cpu"))
fmap = problem.field_map()

if transient:
    window = float(sys.argv[5])
    t0 = problem.steady_temperature()
    if role == "neutronics":
        stepper = problem.sn_transient_stepper(t0)
        stepper.initialize(window)
        writer = problem.transient_power_density
    else:
        stepper = problem.conduction_transient_stepper(t0)
        writer = temperature_field
elif role == "neutronics":
    stepper, writer = problem.sn_stepper(), power_density_field
else:
    stepper, writer = problem.conduction_stepper(), temperature_field

if role == "neutronics":
    name, mesh = "Neutronics", "Neutronics-Mesh"
    reads, writes = {"Temperature": "temperature"}, {"Power": writer}
else:
    name, mesh = "Thermal", "Thermal-Mesh"
    reads, writes = {"Power": "power"}, {"Temperature": writer}

log = []                                     # every solve, rolled-back ones included
advance = stepper.advance


def logged(dt):
    info = advance(dt)
    if role == "thermal":
        log.append(fmap.gather(stepper.temperature))
    else:
        log.append(stepper.power if transient else stepper.k_eff)
    return info


stepper.advance = logged
participant = precice.Participant(name, config, 0, 1)
adapter = PreciceAdapter(participant, stepper, mesh, fmap, reads=reads, writes=writes)
windows = adapter.run()

extra = {}
if role == "neutronics" and transient:
    r = stepper.result()
    extra = dict(times=r.times, power=r.power)
elif role == "neutronics":
    extra = dict(k=stepper.k_eff)
np.savez(out, log=np.array(log), final=np.asarray(writer(stepper)), time=stepper.time,
         steps=stepper.step_count, window_iterations=[w.iterations for w in windows],
         **extra)
print(f"[{name}] {len(log)} solves, {len(windows)} windows "
      f"({[w.iterations for w in windows][:5]}...), time {stepper.time:g}", flush=True)
