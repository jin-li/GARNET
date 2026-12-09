"""TWIGL ramp transient with the model API, against Hageman and Yasinsky.

The two-group seed-blanket quarter core (80 x 80 cm, one delayed family). The
central seed's thermal absorption falls by 11.667 % over 0.2 s;
``transient(..., materials_at=..., time=TimeControl(...))`` marches the power
from the critical-adjusted steady state.

V&V record: vv/verification/code-to-code/twigl-langenbuch (data/twigl.json,
"model_api": 40 x 40 cells, backward Euler, dt 5 ms: k0 = 0.913100,
P(0.1 s) = 1.3088, P(0.5 s) = 2.1097; published 0.91321, 1.31, 2.11).
The step transient and the mesh ladder: examples/twigl_benchmark.py.

    python examples/api/twigl_ramp.py [cells_per_8cm]
"""

import sys

import numpy as np

from garnet import Kinetics, Material, Model, TimeControl

SEED = dict(diffusion=1 / (3 * np.array([0.238095, 0.83333])), sigma_a=[0.010, 0.150],
            nu_sigma_f=[0.007, 0.200], sigma_s=[[0.0, 0.01], [0.0, 0.0]], chi=[1, 0])
BLANKET = dict(diffusion=1 / (3 * np.array([0.25641, 0.66667])), sigma_a=[0.008, 0.050],
               nu_sigma_f=[0.003, 0.060], sigma_s=[[0.0, 0.01], [0.0, 0.0]], chi=[1, 0])
KINETICS = Kinetics(velocities=[1.0e7, 2.0e5], beta=[0.0075], decay=[0.08])


def absorption_factor(t):
    """Thermal absorption of the central seed relative to t = 0 (the ramp)."""
    return 1.0 - 0.11667 * min(max(t, 0.0), 0.2)


def run(r=4, t_end=0.5, dt=0.005):
    blanket, seed = Material(name="blanket", **BLANKET), Material(name="seed", **SEED)
    model = (Model(size=(80, 80), cells=(10 * r, 10 * r)).fill(blanket)
             .add_box(seed, x=(0, 24), y=(24, 56)).add_box(seed, x=(24, 56), y=(0, 24))
             .add_box(Material(name="seed-c", **SEED), x=(24, 56), y=(24, 56))
             .set_boundary(x=("reflective", "zero-flux"), y=("reflective", "zero-flux"))
             .set_kinetics(KINETICS))

    def materials_at(t):
        f = round(absorption_factor(t), 12)
        return [blanket, seed, Material(name="pert", **{**SEED, "sigma_a": [0.010, 0.150 * f]})]

    res = model.transient(t_end=t_end, dt=dt, materials_at=materials_at,
                          time=TimeControl(scheme="backward-euler"))
    times = np.asarray(res.times)
    power = {t: float(res.power[np.argmin(np.abs(times - t))]) for t in (0.1, 0.5) if t <= t_end}
    return dict(k0=float(res.k0), power=power)


if __name__ == "__main__":
    out = run(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    print(f"k0 = {out['k0']:.5f} (published 0.91321); ramp P(0.1 s) = {out['power'][0.1]:.3f} "
          f"(published 1.31), P(0.5 s) = {out['power'][0.5]:.3f} (published 2.11)")
