"""preCICE participant for the steady S_N <-> conduction coupling test.

    python participant.py neutronics CONFIG OUT.npz
    python participant.py thermal    CONFIG OUT.npz

Both roles build the identical problem (garnet.benchmarks.sn_thermal_toy) and
the identical vertex set, so preCICE's nearest-neighbour mapping is the
identity and the data cross bit-exact. Both run the same participant loop,
garnet.coupling_backends.PreciceAdapter, on a pseudo-time stepper
(garnet.steady_steppers): the S_N eigenvalue solve (writes Power, W/cm^3,
reads Temperature) and the conduction solve (writes Temperature, reads
Power). The coupling scheme -- one implicit window or many explicit windows
-- is entirely the configuration's.

OUT.npz: every solve's output (thermal: the temperature at the vertices;
neutronics: k), the final fields, the pseudo time and the step count (after
the rollbacks), and the iterations of each window.
"""

import sys

import numpy as np
import precice

from garnet.benchmarks import sn_thermal_toy as toy
from garnet.coupling_backends import PreciceAdapter
from garnet.steady_steppers import power_density_field, temperature_field

role, config, out = sys.argv[1], sys.argv[2], sys.argv[3]
problem = toy.build()
fmap = problem.field_map()

if role == "neutronics":
    name, mesh = "Neutronics", "Neutronics-Mesh"
    stepper = problem.sn_stepper()
    reads, writes = {"Temperature": "temperature"}, {"Power": power_density_field}
else:
    name, mesh = "Thermal", "Thermal-Mesh"
    stepper = problem.conduction_stepper()
    reads, writes = {"Power": "power"}, {"Temperature": temperature_field}

log = []                                     # every solve, rolled-back ones included
advance = stepper.advance


def logged(dt):
    info = advance(dt)
    log.append(stepper.k_eff if role == "neutronics" else fmap.gather(stepper.temperature))
    return info


stepper.advance = logged
participant = precice.Participant(name, config, 0, 1)
adapter = PreciceAdapter(participant, stepper, mesh, fmap, reads=reads, writes=writes)
windows = adapter.run()

final = (power_density_field(stepper) if role == "neutronics" else stepper.temperature)
np.savez(out, log=np.array(log), final=np.asarray(final), time=stepper.time,
         steps=stepper.step_count, window_iterations=[w.iterations for w in windows],
         k=stepper.k_eff if role == "neutronics" else np.nan)
print(f"[{name}] {len(log)} solves, {len(windows)} windows "
      f"({[w.iterations for w in windows][:5]}...), pseudo time {stepper.time:g}", flush=True)
