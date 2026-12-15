"""Moving precursors in a liquid-fuel core: the drift's reactivity loss and a
fuel-pump coast-down (docs/precursor_drift.md).

    python examples/msr_pump_coastdown.py
    python examples/msr_pump_coastdown.py --device gpu

An r-z core of fuel salt and graphite, homogenized, with a graphite reflector
around it. The salt flows up through the core and returns through an external
loop of fixed volume (plug flow). When the pump coasts down, the flow and the
loop delay change with time. Fewer precursors are then swept out of the core,
and the power rises with nothing else changed. There is no temperature
feedback here, so nothing stops the rise: the reactivity the drift gave back
(about half of beta) gives a period of several seconds.

Lengths are cm, velocities cm/s. These are demonstration cross sections (in
the style of the MSRE: a 6-family U-235 delayed-neutron set, a core transit of
about 8 s and a loop transit of about 16 s), not an MSRE model.
"""

import argparse

import numpy as np

from garnet import CylindricalModel, ExternalLoop, Kinetics, Material, PrecursorFlow, TimeControl

BETA = [0.00021, 0.00141, 0.00127, 0.00255, 0.00074, 0.00027]
DECAY = [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="cpu")
    parser.add_argument("--t-end", type=float, default=30.0)
    args = parser.parse_args()

    salt = Material(name="salt", diffusion=[1.4, 0.95], sigma_a=[0.0012, 0.0085],
                    nu_sigma_f=[0.00126, 0.01466], sigma_s=[[0.0, 0.0028], [0.0, 0.0]],
                    chi=[1.0, 0.0])
    graphite = Material(name="graphite", diffusion=[1.3, 0.9], sigma_a=[0.0002, 0.0003],
                        nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0035], [0.0, 0.0]])
    radius, reflector, height = 70.0, 15.0, 160.0
    core = (CylindricalModel(radius=radius + reflector, height=height, cells=(17, 32))
            .fill(graphite).add_region(salt, r=(0, radius), z=(0, height))
            .set_boundary(r="vacuum", z="vacuum")
            .set_kinetics(Kinetics(velocities=[2e7, 2.5e5], beta=BETA, decay=DECAY,
                                   chi_delayed=[1.0, 0.0])))
    grid = core.grid

    # Upward flow in the salt cells, 20 cm/s at full flow (an 8 s core transit).
    r = grid.cell_centers(0)
    fuel = np.zeros(grid.shape, bool)
    fuel[r < radius] = True
    full = np.zeros((3,) + grid.shape)
    full[2][fuel] = 20.0
    q_full = PrecursorFlow(grid, full).q_out              # cm^3/s at full flow
    loop = ExternalLoop(volume=16.0 * q_full)             # 16 s at full flow
    flows = {}

    def flow_at(t):
        """Exponential coast-down (3 s) to 5 % natural circulation. One object
        per distinct field: the sweep order is cached on it."""
        share = 1.0 if t <= 0.0 else max(np.exp(-t / 3.0), 0.05)
        key = round(share, 12)
        if key not in flows:
            flows[key] = PrecursorFlow(grid, share * full, fluid=fuel, loop=loop)
        return flows[key]

    still = core.steady(device=args.device)
    run = core.transient(t_end=args.t_end, dt=0.5, device=args.device,
                         time=TimeControl(scheme="bdf2"), tol_step=1e-8,
                         solver_kwargs=dict(precursor_flow=flow_at))
    loss = 1e5 * (still.k_eff - run.k0) / still.k_eff
    print(f"k at rest {still.k_eff:.6f}, with the fuel flowing {run.k0:.6f}: "
          f"the drift costs {loss:.0f} pcm")
    print(" t (s)   flow    P/P0   loop return (family 1: inlet / outlet)")
    for t in (0.0, 2.0, 5.0, 10.0, 20.0, args.t_end):
        i = int(np.argmin(np.abs(run.times - t)))
        share = 1.0 if run.times[i] <= 0 else max(np.exp(-run.times[i] / 3.0), 0.05)
        c_in, c_out = run.precursor_inlet[i][0], run.precursor_outlet[i][0]
        print(f"{run.times[i]:6.1f}  {share:5.2f}  {run.power[i]:7.4f}   {c_in / c_out:.3f}")


if __name__ == "__main__":
    main()
