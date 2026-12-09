"""Quickstart: build a small reflected PWR quarter core, solve it, edit it, run a transient.

    python examples/quickstart.py            # GPU if CuPy finds one, else CPU
    python examples/quickstart.py --device cpu

Two-group data are those of the 2-D IAEA benchmark (ANL-7416 Suppl. 2), with
its axial buckling folded into the absorption; the core layout below is a
simplified one, so k_eff is not the benchmark value. Runs in a few seconds on
a laptop CPU.
"""

import argparse

import numpy as np

from garnet import Kinetics, Material, Model

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
device = parser.parse_args().device  # "auto": GPU if CuPy finds one, else CPU

# 1. Materials: two-group constants (cm, 1/cm), scattering is from -> to.
B2 = 0.8e-4  # axial buckling of the 2-D IAEA problem, applied as D * B2


def two_group(name, d, sa, nsf2, s12):
    d = np.array(d)
    return Material(name=name, diffusion=d, sigma_a=np.array(sa) + d * B2,
                    nu_sigma_f=[0.0, nsf2], sigma_s=[[0.0, s12], [0.0, 0.0]])


outer = two_group("outer fuel", [1.5, 0.4], [0.010, 0.080], 0.135, 0.02)
inner = outer.replace(name="inner fuel", sigma_a=outer.sigma_a + [0.0, 0.005])
rodded = outer.replace(name="rodded fuel", sigma_a=outer.sigma_a + [0.0, 0.050])
reflector = two_group("reflector", [2.0, 0.3], [0.0, 0.010], 0.0, 0.04)

# 2. Geometry: quarter core, 170 x 170 cm in 5 cm cells, painted box by box
#    (later boxes overwrite earlier ones). Reflective on the symmetry planes.
core = (Model(size=(170, 170), cells=(34, 34))
        .fill(reflector)
        .add_box(outer, x=(0, 130), y=(0, 110))
        .add_box(outer, x=(0, 110), y=(0, 130))
        .add_box(inner, x=(0, 90), y=(0, 90))
        .add_box(rodded, x=(0, 10), y=(0, 10))      # centre rod (a quarter of it)
        .add_box(rodded, x=(70, 90), y=(0, 10))     # rod bank on the axes
        .add_box(rodded, x=(0, 10), y=(70, 90))
        .add_box(rodded, x=(50, 70), y=(50, 70))    # diagonal rod
        .set_boundary("vacuum", x=("reflective", "vacuum"), y=("reflective", "vacuum")))

# 3. Steady state: printing the result gives k, the neutron balance and
#    per-material power. Arrays are plain NumPy.
steady = core.steady(device=device)
print(steady)
q = steady.power_density(total_power=1e6)           # W/cm3 for 1 MW in this 1 cm slice
fuel = q > 0
print(f"power peaking (5 cm cells): {q.max() / q[fuel].mean():.3f}")

# 4. Same core with SP3 transport, and the adjoint (importance) solution.
sp3 = core.steady(method="sp3", device=device)
adjoint = core.steady(adjoint=True, device=device)
print(f"diffusion k = {steady.k_eff:.6f}, SP3 k = {sp3.k_eff:.6f} "
      f"({1e5 * (sp3.k_eff - steady.k_eff):+.1f} pcm), adjoint k = {adjoint.k_eff:.6f}")

# 5. Edit by name: pull every rod (rodded fuel becomes outer fuel). The
#    geometry is shared; only the material changes.
rods_out = core.with_materials({"rodded fuel": outer.replace(name="rodded fuel")})
k_out = rods_out.steady(device=device).k_eff
worth = 1e5 * (1 / steady.k_eff - 1 / k_out)
print(f"bank worth: {worth:.0f} pcm")

# 6. Kinetics and a transient: withdraw 10 % of the bank worth over 0.5 s,
#    starting from the critical (k-scaled) steady state.
core.set_kinetics(Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08]))
ramp = lambda t: min(t / 0.5, 1.0)


def materials_at(t):
    extra = (1 - 0.1 * ramp(t)) * (rodded.sigma_a - outer.sigma_a)
    return {"rodded fuel": rodded.replace(sigma_a=outer.sigma_a + extra)}


tr = core.transient(t_end=2.0, dt=0.02, materials_at=materials_at,
                    initial_steady=steady, device=device)
print(tr)
print(f"P(0.5 s) = {tr.power_at(0.5):.3f} P0, P(2 s) = {tr.final_power:.3f} P0")
