"""GARNET's rod-and-channel solver (garnet.th.channel) against closed forms,
conservation identities, observed orders of convergence, and an independent
solver of the same model.

Steady state: the energy balance; the film, cladding, gap and pellet
temperature differences in closed form; the conductivity integral of a
temperature-dependent law; the order in the cell height; zero power; what
happens outside the single-phase model. Transient: a steady state is a fixed
point; the new state of a step satisfies the step's linear equations to
rounding and the implicit Euler equations to second order in the change; a
rod of one heat capacity against the exponential; the slowest radial mode of
the pellet against the Bessel eigenvalue; the energy accounting; the speed of
a temperature front. Code to code: the Rattle thermal engine
(its Python reference), which evaluates the same discrete equations from
tables. Timings are printed and not asserted.

The film coefficient the closed forms need is evaluated here from the
functions of garnet.th.water that follow the IAPWS releases term by term
(``region1``, ``viscosity``, ``conductivity``), not from the one-pressure
evaluation the solver uses.

The numbers a test prints (``pytest -rP``) are the ones recorded in
vv/verification/th-coupling/internal.md.
"""

import math
import os
import sys
import time

import numpy as np
import pytest

from garnet.th import Rod, Solid, Table, ThermalProblem, ThermalSolveError
from garnet.th import water as W
from garnet.th.channel import ChannelSolver, Law
from garnet.th.problem import evaluate

# A pin cell of a 17x17 pressurised-water assembly (textbook values): rod
# 9.5 mm, cladding 0.57 mm, pellet 8.19 mm, pitch 12.6 mm, heated height
# 3.658 m, 15.5 MPa, inlet 565.15 K, 3700 kg/(m^2 s), 17.86 kW/m on average.
PELLET_RADIUS, GAP, CLAD = 4.095e-3, 0.085e-3, 0.57e-3
PITCH, HEIGHT = 12.6e-3, 3.658
PRESSURE, INLET, MASS_FLUX, Q_MEAN = 15.5e6, 565.15, 3700.0, 17.86e3
GAP_CONDUCTANCE = 5678.0
K_FUEL, K_CLAD = 3.0, 16.0
C_FUEL, C_CLAD = 10415.0 * 320.0, 6560.0 * 330.0           # J/(m^3 K)
T_SAT = float(W.saturation_temperature(PRESSURE))


def k_law(t):
    """The temperature-dependent fuel conductivity of the tests, W/(m K)."""
    return 1.05 + 2150.0 / (t - 73.15)


def k_law_integral(t0, t1):
    return 1.05 * (t1 - t0) + 2150.0 * np.log((t1 - 73.15) / (t0 - 73.15))


def table_solids(n=1025):
    """Fuel and cladding with laws that depend on temperature."""
    fuel = Solid(Table.from_function(k_law, 280.0, 3200.0, n),
                 Table.from_function(lambda t: 10412.0 * (162.3 + 0.3038 * t - 2.391e-4 * t ** 2
                                                          + 6.404e-8 * t ** 3), 280.0, 3200.0, n))
    clad = Solid(Table.from_function(lambda t: 7.51 + 2.09e-2 * t - 1.45e-5 * t ** 2
                                     + 7.67e-9 * t ** 3, 280.0, 1800.0, 513),
                 Table.from_function(lambda t: 6600.0 * (252.0 + 0.11474 * t), 280.0, 1800.0, 513))
    return fuel, clad


def pin(nz=16, channels=1, *, fuel=K_FUEL, clad=K_CLAD, fuel_capacity=C_FUEL,
        clad_capacity=C_CLAD, gap_conductance=GAP_CONDUCTANCE, fuel_rings=10, clad_rings=2,
        direct_fraction=0.0, n_rods=1.0, area_factor=1.0, mass_flux=MASS_FLUX, inlet=INLET,
        z_faces=None, pressure=PRESSURE, names=()):
    """Channels of the pin cell. ``fuel`` and ``clad`` are a conductivity
    (with the capacities given) or a :class:`Solid`. ``area_factor`` scales
    the flow area of a channel and leaves its hydraulic diameter."""
    fuel = fuel if isinstance(fuel, Solid) else Solid(fuel, fuel_capacity)
    clad = clad if isinstance(clad, Solid) else Solid(clad, clad_capacity)
    rod = Rod(PELLET_RADIUS, GAP, CLAD, fuel, clad, gap_conductance,
              direct_fraction=direct_fraction, fuel_rings=fuel_rings, clad_rings=clad_rings)
    cell = PITCH ** 2 - math.pi * rod.clad_outer_radius ** 2
    ones = np.ones(channels)
    area = cell * area_factor * ones
    return ThermalProblem(
        z_faces=np.linspace(0.0, HEIGHT, nz + 1) if z_faces is None else z_faces,
        n_rods=n_rods * ones, flow_area=area,
        hydraulic_diameter=4.0 * cell / (2.0 * math.pi * rod.clad_outer_radius) * ones,
        mass_flow=mass_flux * area, inlet_temperature=inlet * ones, pressure=pressure, rod=rod,
        names=names)


def cosine(z, q_mean=Q_MEAN, extrapolation=0.40):
    """``(q'(z), integral of q' from 0 to z)`` of the chopped cosine
    ``A cos(pi (z - L/2) / Le)`` with mean ``q_mean`` over the height, W/m."""
    le = HEIGHT + extrapolation
    half = math.sin(math.pi * HEIGHT / (2.0 * le))
    a = q_mean * HEIGHT / (2.0 * le / math.pi * half)
    x = math.pi * (np.asarray(z, dtype=float) - 0.5 * HEIGHT) / le
    return a * np.cos(x), a * le / math.pi * (np.sin(x) + half)


def cosine_cells(problem, q_mean=Q_MEAN):
    """W in each cell: the exact integrals of the cosine, for every rod."""
    return np.outer(problem.n_rods, np.diff(cosine(problem.z_faces, q_mean)[1]))


def film(problem, h, mass_flow=None):
    """``(film coefficient, bulk temperature, density)`` at the enthalpy ``h``
    (channels first): Dittus-Boelter with the properties from the functions
    of garnet.th.water that follow the releases term by term."""
    p = problem.pressure
    t = W.temperature_ph(p, h)
    w = W.region1(p, t)
    rho = 1.0 / w["v"]
    mu = W.viscosity(rho, t)
    lam = W.conductivity(rho, t) + W.conductivity_enhancement(rho, t, w["cp"], w["cv"],
                                                              w["drho_dp"], mu)
    column = (slice(None),) + (None,) * (np.ndim(h) - 1)
    mdot = problem.mass_flow if mass_flow is None else np.asarray(mass_flow)
    d_h = problem.hydraulic_diameter[column]
    re = (mdot / problem.flow_area)[column] * d_h / mu
    return 0.023 * re ** 0.8 * (w["cp"] * mu / lam) ** 0.4 * lam / d_h, t, rho


def order(errors):
    """Observed orders between successive halvings."""
    return [math.log2(a / b) for a, b in zip(errors[:-1], errors[1:])]


TEMPERATURES = ("coolant_temperature", "clad_temperature_outer", "clad_temperature_inner",
                "fuel_temperature_surface", "fuel_temperature_centre",
                "fuel_temperature_average", "fuel_temperature", "outlet_temperature")


def largest_change(a, b, names=TEMPERATURES):
    return max(float(np.max(np.abs(a[name] - b[name]))) for name in names)


# ======================================================================================
# material laws
# ======================================================================================
def _uneven_table(rng, n, narrowest=None):
    steps = rng.uniform(1.0, 30.0, n - 1)
    if narrowest is not None:
        steps[n // 3] = narrowest
    x = 300.0 + np.concatenate(([0.0], np.cumsum(steps)))
    return Table(x, rng.uniform(1.5, 6.0, n))


@pytest.mark.parametrize("narrowest", (None, 1.0e-3))
def test_law_of_a_table_is_its_value_its_exact_integral_and_the_inverse(narrowest):
    """An interval of 1e-3 K makes the table too uneven for the bucket
    look-up, which then searches; both give the table."""
    rng = np.random.default_rng(3)
    table = _uneven_table(rng, 40, narrowest)
    law = Law(table)
    assert (law._by_temperature.table is None) == (narrowest is not None)
    lo, hi = table.x[0], table.x[-1]
    t = np.concatenate((rng.uniform(lo - 50.0, hi + 50.0, 4000), table.x,
                        np.nextafter(table.x, 0.0), np.nextafter(table.x, 1e9)))
    # a temperature within rounding of a knot may be given either interval
    steepest = float(np.max(np.abs(np.diff(table.y) / np.diff(table.x))))
    slack = 1e-12 + steepest * 1e-11
    assert np.max(np.abs(law.value(t) - table(t))) < slack
    # the integral: the trapezoidal rule over the knots is exact for the table
    base = float(law.integral(np.array([lo]))[0])
    for value in rng.uniform(lo - 50.0, hi + 50.0, 200):
        knots = table.x[(table.x > lo) & (table.x < value)]
        points = np.concatenate(([lo], knots, [value]))
        exact = float(np.sum(0.5 * (table(points[1:]) + table(points[:-1])) * np.diff(points)))
        got = float(law.integral(np.array([value]))[0]) - base
        assert abs(got - exact) < 1e-12 * max(abs(exact), 1.0e3)
    back, k = law.inverse(law.integral(t))
    assert np.max(np.abs(back - t)) < 1e-11
    assert np.max(np.abs(k - table(t))) < slack
    shaped = t[:3996].reshape(3, 4, 333)
    assert law.inverse(law.integral(shaped))[0].shape == shaped.shape


def test_law_of_a_constant():
    law = Law(3.0)
    t = np.array([300.0, 1200.0])
    assert law.value(t) == 3.0
    assert np.array_equal(law.integral(t), 3.0 * t)
    back, k = law.inverse(law.integral(t))
    assert np.array_equal(back, t) and k == 3.0


# ======================================================================================
# steady state
# ======================================================================================
def _varied(rng, nz=24, direct_fraction=0.026, **kw):
    """Five channels that differ in everything, on uneven cells."""
    z = np.concatenate(([0.0], np.cumsum(rng.uniform(0.05, 0.25, nz))))
    problem = pin(channels=5, z_faces=z, n_rods=np.array([1.0, 2.5, 264.0, 0.25, 17.0]),
                  area_factor=np.array([1.0, 2.4, 270.0, 0.3, 15.0]),
                  mass_flux=np.array([3700.0, 3300.0, 3900.0, 3000.0, 4100.0]),
                  inlet=np.array([565.15, 560.0, 555.0, 568.0, 550.0]),
                  direct_fraction=direct_fraction, **kw)
    return problem


def test_steady_energy_balance_holds_to_rounding_for_any_power_shape():
    rng = np.random.default_rng(7)
    fuel, clad = table_solids()
    problem = _varied(rng, fuel=fuel, clad=clad)
    power = rng.uniform(0.0, 2.0, problem.shape) * 12.0e3 * np.outer(problem.n_rods, problem.dz)
    power[1, 5:9] = 0.0
    state, out = ChannelSolver(problem).steady(power)
    carried = problem.mass_flow * out["outlet_enthalpy_rise"]
    worst = float(np.max(np.abs(carried / power.sum(axis=1) - 1.0)))
    print(f"steady balance, largest relative defect of a channel: {worst:.1e}")
    assert worst < 1e-12
    assert abs(carried.sum() / power.sum() - 1.0) < 1e-12
    # cell by cell, on the scale of a channel's mean cell power
    faces = state["enthalpy"]                              # (cells + 1, channels)
    cell = problem.mass_flow[None, :] * np.diff(faces, axis=0)
    assert np.max(np.abs(cell - power.T) / power.mean(axis=1)) < 1e-11
    assert np.max(np.abs(out["outlet_temperature"]
                         - W.temperature_ph(PRESSURE, faces[-1]))) < 1e-10


@pytest.mark.parametrize("fuel_rings, clad_rings", ((1, 1), (4, 3), (10, 2)))
def test_steady_temperature_differences_equal_their_closed_forms(fuel_rings, clad_rings):
    """Constant conductivities: exact for any number of rings."""
    rng = np.random.default_rng(11)
    problem = _varied(rng, fuel_rings=fuel_rings, clad_rings=clad_rings)
    rod = problem.rod
    power = rng.uniform(0.3, 1.7, problem.shape) * 12.0e3 * np.outer(problem.n_rods, problem.dz)
    out = ChannelSolver(problem).steady(power)[1]
    q = power * (1.0 - rod.direct_fraction) / np.outer(problem.n_rods, problem.dz)
    h_in = W.enthalpy(PRESSURE, problem.inlet_temperature)
    mdot = problem.mass_flow[:, None]
    h_mean = h_in[:, None] + (np.cumsum(power, axis=1) - 0.5 * power) / mdot
    htc, t_bulk, rho = film(problem, h_mean)
    r_in, r_out = rod.clad_inner_radius, rod.clad_outer_radius
    tb, tco, tci = (out[n] for n in ("coolant_temperature", "clad_temperature_outer",
                                     "clad_temperature_inner"))
    tfs, tcl, tav = (out[n] for n in ("fuel_temperature_surface", "fuel_temperature_centre",
                                      "fuel_temperature_average"))
    relative = dict(
        film=(tco - tb) * (2.0 * np.pi * r_out * htc) / q,
        cladding=(tci - tco) * (2.0 * np.pi * K_CLAD) / (q * math.log(r_out / r_in)),
        gap=(tfs - tci) * (2.0 * np.pi * rod.fuel_radius * rod.gap_conductance) / q,
        pellet=(tcl - tfs) * (4.0 * np.pi * K_FUEL) / q,
        average=(tav - tfs) * (8.0 * np.pi * K_FUEL) / q,
    )
    worst = {name: float(np.max(np.abs(v - 1.0))) for name, v in relative.items()}
    print(f"rings ({fuel_rings}, {clad_rings}):",
          ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    assert max(worst.values()) < 1e-10, worst
    assert np.max(np.abs(tb - t_bulk)) < 1e-10
    assert np.max(np.abs(out["coolant_density"] / rho - 1.0)) < 1e-12
    assert np.max(np.abs(out["heat_transfer_coefficient"] / htc - 1.0)) < 1e-12
    a = rod.doppler_weight
    assert np.max(np.abs(out["fuel_temperature"] - ((1.0 - a) * tcl + a * tfs))) < 1e-10


def _hot_channels(fuel, fuel_rings=10, nz=16):
    problem = pin(nz=nz, channels=3, fuel=fuel, fuel_rings=fuel_rings)
    power = cosine_cells(problem) * np.array([[0.4], [1.0], [1.3]])
    return problem, power, ChannelSolver(problem).steady(power)[1]


def _table_integral(table, t0, t1):
    """The integral of a piecewise-linear table by the trapezoidal rule over
    its knots, which is exact for it."""
    total = np.empty_like(t0)
    for i, (a, b) in enumerate(zip(t0.ravel(), t1.ravel())):
        points = np.concatenate(([a], table.x[(table.x > a) & (table.x < b)], [b]))
        total.flat[i] = np.sum(0.5 * (table(points[1:]) + table(points[:-1])) * np.diff(points))
    return total


def test_centre_temperature_satisfies_the_conductivity_integral():
    """integral of k dT from the surface to the centre = q' / (4 pi), for the
    conductivity 1.05 + 2150 / (T - 73.15)."""
    integrate = pytest.importorskip("scipy.integrate")
    # (a) the law as the problem defines it, a piecewise-linear table: to rounding
    defect = {}
    for n in (257, 1025):
        table = Table.from_function(k_law, 280.0, 3200.0, n)
        problem, power, out = _hot_channels(Solid(table, C_FUEL))
        q = power / np.outer(problem.n_rods, problem.dz)
        ts, tc = out["fuel_temperature_surface"], out["fuel_temperature_centre"]
        assert tc.max() > 1800.0 and ts.min() < 620.0
        exact = _table_integral(table, ts, tc)
        assert np.max(np.abs(exact * 4.0 * np.pi / q - 1.0)) < 1e-12
        # against the function the table samples: the table's interpolation error
        defect[n] = float(np.max(np.abs(k_law_integral(ts, tc) * 4.0 * np.pi / q - 1.0)))
    ratio = defect[257] / defect[1025]
    print(f"conductivity integral against the function: {defect[257]:.2e} (257 points), "
          f"{defect[1025]:.2e} (1025 points), ratio {ratio:.1f}")
    assert defect[1025] < 1e-5 and 15.0 < ratio < 17.0     # second order in the spacing
    # (b) a table fine enough to be the function: an adaptive quadrature of k
    table = Table.from_function(k_law, 280.0, 3200.0, 200001)
    problem, power, out = _hot_channels(Solid(table, C_FUEL))
    q = power / np.outer(problem.n_rods, problem.dz)
    ts, tc = out["fuel_temperature_surface"], out["fuel_temperature_centre"]
    worst = 0.0
    for a, b, qi in zip(ts.ravel(), tc.ravel(), q.ravel()):
        integral = integrate.quad(k_law, a, b, epsabs=0.0, epsrel=1e-13)[0]
        worst = max(worst, abs(integral * 4.0 * math.pi / qi - 1.0))
    print(f"conductivity integral by adaptive quadrature, 200001-point table: {worst:.1e}")
    assert worst < 1e-9


def test_average_fuel_temperature_is_second_order_in_the_ring_width():
    """Temperature-dependent conductivity: the nodal values are exact and
    the average is a trapezoidal rule in r^2. Reference: T(r) from the
    conductivity integral by root finding, averaged by Gauss-Legendre."""
    optimize = pytest.importorskip("scipy.optimize")
    table = Table.from_function(k_law, 280.0, 3200.0, 200001)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    u = 0.5 * (nodes + 1.0)                                # r^2 / R^2
    errors = []
    for rings in (4, 8, 16, 32):
        problem, power, out = _hot_channels(Solid(table, C_FUEL), fuel_rings=rings, nz=4)
        q = power / np.outer(problem.n_rods, problem.dz)
        ts = out["fuel_temperature_surface"]
        exact = np.empty_like(ts)
        for i, (a, qi) in enumerate(zip(ts.ravel(), q.ravel())):
            profile = [optimize.brentq(
                lambda t: k_law_integral(a, t) - qi / (4.0 * math.pi) * (1.0 - x),
                a - 1.0, 3200.0, xtol=1e-11, rtol=1e-14) for x in u]
            exact.flat[i] = 0.5 * float(np.dot(weights, profile))
        errors.append(float(np.max(np.abs(out["fuel_temperature_average"] - exact))))
    orders = order(errors)
    print("average fuel temperature, errors (K) for 4, 8, 16, 32 rings:",
          ", ".join(f"{e:.3e}" for e in errors), "orders", ", ".join(f"{o:.2f}" for o in orders))
    assert all(1.9 < o < 2.1 for o in orders)
    assert errors[1] < 1.0


def _profile_errors(nz, omega):
    problem = pin(nz=nz)
    rod = problem.rod
    out = ChannelSolver(problem, omega=omega).steady(cosine_cells(problem))[1]
    z = problem.z_centres
    q, below = cosine(z)
    h = float(W.enthalpy(PRESSURE, INLET)) + below / problem.mass_flow[0]
    htc, t_bulk, _ = film(problem, h[None, :])
    r_in, r_out = rod.clad_inner_radius, rod.clad_outer_radius
    centre = t_bulk[0] + q * (1.0 / (2.0 * np.pi * r_out * htc[0])
                              + math.log(r_out / r_in) / (2.0 * np.pi * K_CLAD)
                              + 1.0 / (2.0 * np.pi * rod.fuel_radius * rod.gap_conductance)
                              + 1.0 / (4.0 * np.pi * K_FUEL))
    return (float(np.max(np.abs(out["coolant_temperature"][0] - t_bulk[0]))),
            float(np.max(np.abs(out["fuel_temperature_centre"][0] - centre))))


def test_steady_profiles_are_second_order_in_the_cell_height():
    """Against the solution of the continuous problem at the cell centres
    (cosine power, exact cell integrals)."""
    meshes = (8, 16, 32, 64)
    coolant, centre = zip(*(_profile_errors(nz, 0.5) for nz in meshes))
    o_coolant, o_centre = order(coolant), order(centre)
    print("coolant temperature, errors (K) for 8, 16, 32, 64 cells:",
          ", ".join(f"{e:.3e}" for e in coolant), "orders", ", ".join(f"{o:.3f}" for o in o_coolant))
    print("centre temperature, errors (K):",
          ", ".join(f"{e:.3e}" for e in centre), "orders", ", ".join(f"{o:.3f}" for o in o_centre))
    assert all(1.95 < o < 2.05 for o in o_coolant[1:]) and o_coolant[0] > 1.9
    assert all(1.95 < o < 2.05 for o in o_centre[1:]) and o_centre[0] > 1.9
    # the weight 1 (properties at the upper face) is first order: the test can tell
    upwind = order([_profile_errors(nz, 1.0)[0] for nz in meshes])
    print("with omega = 1:", ", ".join(f"{o:.3f}" for o in upwind))
    assert all(0.9 < o < 1.1 for o in upwind)


def test_zero_power_gives_the_inlet_temperature_everywhere():
    fuel, clad = table_solids()
    problem = _varied(np.random.default_rng(5), fuel=fuel, clad=clad)
    state, out = ChannelSolver(problem).steady(np.zeros(problem.shape))
    inlet = problem.inlet_temperature
    worst = max(float(np.max(np.abs(out[name].T - inlet))) for name in TEMPERATURES)
    print(f"zero power: largest departure from the inlet temperature {worst:.1e} K")
    assert worst < 1e-10
    assert np.array_equal(out["outlet_enthalpy_rise"], np.zeros(5))
    rho = W.density(PRESSURE, inlet)
    assert np.max(np.abs(out["coolant_density"].T / rho - 1.0)) < 1e-12
    assert state["diagnostics"]["wall_above_saturation"] == 0


def test_bulk_saturation_is_refused_with_the_channel_and_the_cell():
    problem = pin(nz=16, channels=3, names=("A", "B", "C"))
    power = cosine_cells(problem) * np.array([[1.0], [2.5], [0.5]])
    h_sat = float(W.enthalpy(PRESSURE, T_SAT))
    faces = float(W.enthalpy(PRESSURE, INLET)) + np.cumsum(power[1]) / problem.mass_flow[1]
    cell = int(np.argmax(faces >= h_sat))
    assert 0 < cell < 15
    solver = ChannelSolver(problem)
    with pytest.raises(ThermalSolveError,
                       match=rf"channel 1 \('B'\), cell {cell}: .*reaches saturation"):
        solver.steady(power)
    # just below saturation at the outlet it is solved
    scale = (h_sat - float(W.enthalpy(PRESSURE, INLET))) * problem.mass_flow[1] / power[1].sum()
    ok = power.copy()
    ok[1] *= scale * (1.0 - 1e-9)
    assert solver.steady(ok)[1]["outlet_temperature"][1] < T_SAT
    ok[1] = power[1] * scale * (1.0 + 1e-9)
    with pytest.raises(ThermalSolveError, match=r"channel 1 \('B'\), cell 15: "):
        solver.steady(ok)
    # a transient step that would boil is refused in the same way
    state = solver.steady(0.5 * power)[0]
    with pytest.raises(ThermalSolveError, match=r"channel 1 \('B'\), cell \d+: .*saturation"):
        for _ in range(400):
            state = solver.step(state, 1.2 * power, 0.05)[0]
    # an inlet outside the liquid range names the channel
    with pytest.raises(ThermalSolveError, match=r"channel 2 \('C'\): inlet temperature"):
        solver.steady(0.5 * power, inlet_temperature=np.array([565.15, 565.15, T_SAT + 1.0]))
    # above the pressure at which region 1 ends at 623.15 K, the end of the region
    high = pin(nz=16, channels=1, pressure=17.5e6)
    with pytest.raises(ThermalSolveError, match=r"channel 0, cell \d+: .*end of IF97 region 1"):
        ChannelSolver(high).steady(2.0 * cosine_cells(high))


def test_wall_above_saturation_is_solved_counted_and_reported():
    problem = pin(nz=32, channels=3)
    power = cosine_cells(problem) * np.array([[0.7], [1.0], [1.3]])
    state, out = ChannelSolver(problem).steady(power)
    wall = out["clad_temperature_outer"]
    count = int(np.count_nonzero(wall > T_SAT))
    diagnostics = state["diagnostics"]
    print(f"wall above saturation in {count} cells, superheat "
          f"{diagnostics['wall_superheat']:.3f} K")
    assert count > 0 and np.all(wall[:2] < T_SAT)          # the hottest channel only
    assert np.all(out["coolant_temperature"] < T_SAT)
    assert diagnostics["wall_above_saturation"] == count
    assert diagnostics["wall_superheat"] == pytest.approx(float(wall.max()) - T_SAT, abs=1e-12)
    # the film is the single-phase one there as well
    q = power / np.outer(problem.n_rods, problem.dz)
    htc = out["heat_transfer_coefficient"]
    assert np.max(np.abs((wall - out["coolant_temperature"])
                         * 2.0 * np.pi * problem.rod.clad_outer_radius * htc / q - 1.0)) < 1e-10
    re = problem.mass_flow[0] * problem.hydraulic_diameter[0] / problem.flow_area[0]
    assert 4.0e5 < diagnostics["reynolds_min"] < 5.5e5 and re > 0.0


def test_solver_refuses_what_it_cannot_take():
    problem = pin(nz=4, channels=2)
    solver = ChannelSolver(problem)
    power = cosine_cells(problem)
    with pytest.raises(ValueError, match="power has shape"):
        solver.steady(power.T)
    with pytest.raises(ValueError, match="mass_flow must be finite and positive"):
        solver.steady(power, mass_flow=np.array([0.3, 0.0]))
    with pytest.raises(ValueError, match="dt must be positive"):
        solver.step(solver.steady(power)[0], power, 0.0)
    with pytest.raises(ValueError, match="omega must lie"):
        ChannelSolver(problem, omega=0.0)
    other = ChannelSolver(pin(nz=5, channels=2))
    with pytest.raises(ValueError, match="state does not belong"):
        other.step(solver.steady(power)[0], cosine_cells(other.problem), 0.1)
    # a film law or a water formulation the solver does not have; the thermal problem
    # admits no other yet, so one is forced into a copy
    for name in ("heat_transfer", "water"):
        unknown = pin(nz=4, channels=2)
        object.__setattr__(unknown, name, "another")
        with pytest.raises(ValueError, match="Dittus-Boelter film and IF97 water only"):
            ChannelSolver(unknown)


# ======================================================================================
# transient
# ======================================================================================
@pytest.mark.parametrize("solids", ("constant", "tables"))
@pytest.mark.parametrize("dt", (1.0e-3, 0.1, 10.0))
def test_a_steady_state_is_a_fixed_point_of_the_step(solids, dt):
    fuel, clad = table_solids() if solids == "tables" else (K_FUEL, K_CLAD)
    problem = pin(nz=32, channels=3, fuel=fuel, clad=clad, direct_fraction=0.026)
    solver = ChannelSolver(problem)
    power = cosine_cells(problem) * np.array([[0.6], [1.0], [1.25]])
    state, first = solver.steady(power)
    start = state
    for _ in range(100):
        state, out = solver.step(state, power, dt)
    drift = largest_change(out, first)
    print(f"fixed point, {solids}, dt = {dt:g} s: {drift:.1e} K after 100 steps")
    assert drift < 1e-10
    assert np.max(np.abs(out["coolant_density"] - first["coolant_density"])) < 1e-10
    assert np.max(np.abs(state["enthalpy"] / start["enthalpy"] - 1.0)) < 1e-13
    assert np.max(np.abs(out["outlet_enthalpy_rise"] / first["outlet_enthalpy_rise"] - 1.0)) < 1e-12


@pytest.mark.parametrize("block_cells", (1, 15, 33))
def test_blocks_of_axial_levels_do_not_change_the_solution(block_cells):
    """A large core is solved in blocks of levels (one level a block for tens
    of thousands of channels), and the increment of a block's lowest face
    comes from the block below. Here three channels in 32, 7 and 3 blocks
    against one block."""
    fuel, clad = table_solids()
    problem = pin(nz=32, channels=3, fuel=fuel, clad=clad, direct_fraction=0.026)
    whole = ChannelSolver(problem)
    split = ChannelSolver(problem, block_cells=block_cells)
    assert len(whole._blocks) == 1
    assert len(split._blocks) == {1: 32, 15: 7, 33: 3}[block_cells]
    power = cosine_cells(problem) * np.array([[0.6], [1.0], [1.25]])
    a, out_a = whole.steady(power)
    b, out_b = split.steady(power)
    assert largest_change(out_a, out_b) < 1e-11
    worst = 0.0
    for n in range(1, 21):
        t = 0.05 * n
        inputs = (1.3 * power, 0.05, problem.mass_flow * (1.0 - 0.1 * t),
                  problem.inlet_temperature + 2.0 * t)
        a, out_a = whole.step(a, *inputs)
        b, out_b = split.step(b, *inputs)
        worst = max(worst, largest_change(out_a, out_b))
    print(f"{len(split._blocks)} blocks against one: {worst:.1e} K over 20 steps")
    assert worst < 1e-10
    assert np.max(np.abs(out_a["coolant_density"] - out_b["coolant_density"])) < 1e-10
    assert a["diagnostics"]["wall_above_saturation"] == b["diagnostics"]["wall_above_saturation"]
    assert a["diagnostics"]["reynolds_min"] == pytest.approx(b["diagnostics"]["reynolds_min"],
                                                             rel=1e-12)
    assert np.max(np.abs(whole.stored_energy(a) / split.stored_energy(b) - 1.0)) < 1e-12
    assert out_a["fuel_temperature_centre"].max() > out_b["fuel_temperature_centre"].min() + 300.0


def integral_of(law, t):
    """The integral of a material law over temperature from the first point
    of its table (from 0 K for a constant) to ``t``, exactly: the trapezoids
    up to a knot and a parabola from there; constant outside the table."""
    t = np.asarray(t, dtype=float)
    if not isinstance(law, Table):
        return float(law) * t
    x, y = law.x, law.y
    total = np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))))
    i = np.clip(np.searchsorted(x, t) - 1, 0, x.size - 2)
    d = np.clip(t, x[0], x[-1]) - x[i]
    inside = total[i] + d * (y[i] + 0.5 * (y[i + 1] - y[i]) / (x[i + 1] - x[i]) * d)
    return inside + y[0] * np.minimum(t - x[0], 0.0) + y[-1] * np.maximum(t - x[-1], 0.0)


def _step_residuals(problem, solver, old, new, power, dt, mass_flow, linearised=False):
    """What a step from ``old`` to ``new`` leaves of its equations, written
    out here from their definition (module docstring of garnet.th.channel):
    the largest residual of the rows of the rod (relative to the largest
    linear power) and of the coolant cells (relative to the largest cell
    power), grouped by what closes a row.

    ``linearised=False``: the implicit Euler equations of the model, with the
    film coefficient (at the new mass flow) and the coolant mass of the old
    state and everything else at the new state. ``linearised=True``: the
    linear equations the step is defined by, in the increments of the
    conductivity integrals and of the face enthalpies, with conductivities
    and heat capacities of the solids, the coolant's heat capacity, the film
    coefficient and the coolant mass at the old state.

    The laws are integrated by ``integral_of`` and evaluated by the thermal
    problem's own ``evaluate``; the water comes from ``film``."""
    rod, p = problem.rod, problem.pressure
    nf, nc = rod.fuel_rings, rod.clad_rings
    radius, r_in, r_out = rod.fuel_radius, rod.clad_inner_radius, rod.clad_outer_radius
    w, wt = solver.omega, solver.omega_t
    r = radius * np.arange(nf + 1) / nf
    faces = 0.5 * (r[1:] + r[:-1])
    gf = 2.0 * np.pi * faces / np.diff(r)
    vf = np.pi * np.diff(np.concatenate(([0.0], faces, [radius])) ** 2)
    rc = r_in + (r_out - r_in) * np.arange(nc + 1) / nc
    gc = 2.0 * np.pi / np.log(rc[1:] / rc[:-1])
    vc = np.pi * np.diff(np.concatenate(([r_in], 0.5 * (rc[1:] + rc[:-1]), [r_out])) ** 2)
    ggap = 2.0 * np.pi * radius * rod.gap_conductance
    cells = np.outer(problem.n_rods, problem.dz)           # rod length in a cell, m
    q = power * (1.0 - rod.direct_fraction) / cells
    (tf0, tc0), (tf1, tc1) = solver.node_temperatures(old), solver.node_temperatures(new)
    h0, h1 = old["enthalpy"].T, new["enthalpy"].T          # (channels, faces)
    at = lambda h, weight: h[:, :-1] + weight * (h[:, 1:] - h[:, :-1])
    k_f, c_f = rod.fuel.conductivity, rod.fuel.volumetric_heat_capacity
    k_c, c_c = rod.clad.conductivity, rod.clad.volumetric_heat_capacity
    theta_f0, theta_f1 = integral_of(k_f, tf0), integral_of(k_f, tf1)
    theta_c0, theta_c1 = integral_of(k_c, tc0), integral_of(k_c, tc1)
    htc, bulk0, _ = film(problem, at(h0, w), mass_flow)    # old state, new mass flow
    if linearised:
        t_fuel = tf0 + (theta_f1 - theta_f0) / evaluate(k_f, tf0)
        t_clad = tc0 + (theta_c1 - theta_c0) / evaluate(k_c, tc0)
        bulk = bulk0 + (at(h1, w) - at(h0, w)) / W.heat_capacity(p, bulk0)
        stored_f = vf / dt * evaluate(c_f, tf0) * (t_fuel - tf0)
        stored_c = vc / dt * evaluate(c_c, tc0) * (t_clad - tc0)
    else:
        t_fuel, t_clad = tf1, tc1
        bulk = W.temperature_ph(p, at(h1, w))
        stored_f = vf / dt * (integral_of(c_f, tf1) - integral_of(c_f, tf0))
        stored_c = vc / dt * (integral_of(c_c, tc1) - integral_of(c_c, tc0))
    # heat through the faces of the nodes, W/m, outward
    through_f = gf * (theta_f1[..., :-1] - theta_f1[..., 1:])
    through_gap = (ggap * (t_fuel[..., nf] - t_clad[..., 0]))[..., None]
    through_c = gc * (theta_c1[..., :-1] - theta_c1[..., 1:])
    through_film = (htc * 2.0 * np.pi * r_out * (t_clad[..., nc] - bulk))[..., None]
    fuel = (stored_f + np.concatenate((through_f, through_gap), axis=-1)
            - np.concatenate((np.zeros_like(through_gap), through_f), axis=-1)
            - q[..., None] * vf / (np.pi * radius ** 2))
    clad = (stored_c + np.concatenate((through_c, through_film), axis=-1)
            - np.concatenate((through_gap, through_c), axis=-1))
    # coolant, W in a cell: it stores the change of the enthalpy at the weight omega_t
    rho = W.density(p, W.temperature_ph(p, at(h0, wt)))
    mass = rho * problem.flow_area[:, None] * problem.dz[None, :] / dt
    coolant = (mass * (at(h1, wt) - at(h0, wt))
               + np.asarray(mass_flow)[:, None] * (h1[:, 1:] - h1[:, :-1])
               - rod.direct_fraction * power - cells * through_film[..., 0])

    def largest(rows):
        return float(np.abs(rows).max() / q.max())

    return dict(pellet=largest(fuel[..., :nf]),
                gap=largest(np.stack((fuel[..., nf], clad[..., 0]))),
                cladding=largest(clad[..., 1:nc]), film=largest(clad[..., nc]),
                coolant=float(np.abs(coolant).max() / power.max()))


@pytest.mark.parametrize("weights", ((0.5, 1.0), (0.7, 0.4)))
@pytest.mark.parametrize("solids", ("constant", "tables"))
def test_a_step_solves_its_linear_equations_to_rounding(solids, weights):
    """Every coefficient of the step, and its elimination: the new state
    satisfies the linearised implicit Euler equations to rounding, from a
    steady state and from the middle of a transient, for the default weights
    and for others, with the levels in blocks that do not divide the height
    (so that increments are passed from block to block)."""
    fuel, clad = table_solids() if solids == "tables" else (K_FUEL, K_CLAD)
    problem = pin(nz=12, channels=2, fuel=fuel, clad=clad, direct_fraction=0.026,
                  fuel_rings=6, clad_rings=3)
    solver = ChannelSolver(problem, omega=weights[0], omega_t=weights[1], block_cells=10)
    assert len(solver._blocks) == 3
    power = cosine_cells(problem) * np.array([[0.7], [1.2]])
    state = solver.steady(power)[0]
    worst, moved = {}, 0.0
    # power factor, time step (s), mass-flow factor, change of the inlet temperature (K)
    for factor, dt, flow, inlet in ((1.3, 0.05, 0.9, 3.0), (0.8, 0.02, 1.05, -1.0),
                                    (1.1, 0.5, 0.95, 2.0), (1.25, 20.0, 1.0, 0.0)):
        inputs = (factor * power, dt, flow * problem.mass_flow, problem.inlet_temperature + inlet)
        new = solver.step(state, *inputs)[0]
        left = _step_residuals(problem, solver, state, new, inputs[0], dt, inputs[2],
                               linearised=True)
        worst = {group: max(value, worst.get(group, 0.0)) for group, value in left.items()}
        moved = max(moved, float(np.max(np.abs(solver.node_temperatures(new)[0]
                                               - solver.node_temperatures(state)[0]))))
        state = new
    print(f"linear equations of a step, {solids}, omega = {weights[0]:g}, omega_t = "
          f"{weights[1]:g}:", ", ".join(f"{group} {value:.1e}" for group, value in worst.items()),
          f"(a step moved the fuel by up to {moved:.1f} K)")
    assert max(worst.values()) < 1e-11
    assert moved > 50.0


@pytest.mark.parametrize("solids", ("constant", "tables"))
def test_a_step_solves_the_implicit_euler_equations_to_second_order(solids):
    """One Newton linearisation about the old state: the residual of the
    equations at the new state is quadratic in the size of the change, and
    rounding where an equation is linear (the rod with constant properties).
    An error in a coefficient of the linear system, in its solution or in
    the passing of increments up the channel would leave a residual that is
    linear in the change. Power, mass flow and inlet temperature change
    together; the rows are grouped by what closes them."""
    fuel, clad = table_solids() if solids == "tables" else (K_FUEL, K_CLAD)
    problem = pin(nz=12, channels=2, fuel=fuel, clad=clad, direct_fraction=0.026,
                  fuel_rings=6, clad_rings=3)
    solver = ChannelSolver(problem)
    power = cosine_cells(problem) * np.array([[0.7], [1.2]])
    old = solver.steady(power)[0]
    at_rest = _step_residuals(problem, solver, old, old, power, 0.05, problem.mass_flow)
    assert max(at_rest.values()) < 1e-12
    sizes = (0.2, 0.1, 0.05, 0.025)
    runs = []
    for size in sizes:
        changed = (power * (1.0 + 0.3 * size), 0.05, problem.mass_flow * (1.0 - 0.1 * size),
                   problem.inlet_temperature + 3.0 * size)
        new = solver.step(old, *changed)[0]
        runs.append(_step_residuals(problem, solver, old, new, changed[0], 0.05, changed[2]))
    linear = ("pellet", "gap", "cladding") if solids == "constant" else ()
    for group in runs[0]:
        values = [run[group] for run in runs]
        orders = order(values)
        print(f"residual of a step, {solids}, {group:8s}:", ", ".join(f"{v:.2e}" for v in values),
              "" if group in linear else "orders " + ", ".join(f"{o:.2f}" for o in orders))
        if group in linear:
            assert max(values) < 1e-11
        else:
            assert all(1.9 < o < 2.1 for o in orders), group
            assert values[-1] > 1e-9                       # far above rounding


def _one_cell(**kw):
    """One cell whose rod does not heat the coolant (1e-12 of a rod): the
    coolant stays at the inlet state and the film coefficient is fixed."""
    return pin(nz=1, z_faces=np.array([0.0, 0.1]), n_rods=1.0e-12, **kw)


def test_a_rod_of_one_heat_capacity_follows_the_exponential():
    """Very large conductivities: the rod is one heat capacity C behind the
    film conductance G, and a power step gives
    T(t) = T_end + (T_start - T_end) exp(-t / tau) with tau = C / G. The
    implicit Euler solution is T_end + (T_start - T_end) / (1 + dt / tau)^n."""
    problem = _one_cell(fuel=1.0e15, clad=1.0e15, gap_conductance=1.0e18)
    rod = problem.rod
    solver = ChannelSolver(problem)
    htc = float(film(problem, W.enthalpy(PRESSURE, problem.inlet_temperature)[:, None])[0][0, 0])
    conductance = 2.0 * math.pi * rod.clad_outer_radius * htc            # W/(m K)
    capacity = (math.pi * rod.fuel_radius ** 2 * C_FUEL + math.pi
                * (rod.clad_outer_radius ** 2 - rod.clad_inner_radius ** 2) * C_CLAD)
    tau = capacity / conductance
    q0, q1 = 10.0e3, 25.0e3
    scale = problem.dz[0] * problem.n_rods[0]
    start, out = solver.steady(np.array([[q0 * scale]]))
    t_start = INLET + q0 / conductance
    t_end = INLET + q1 / conductance
    assert out["fuel_temperature_centre"][0, 0] == pytest.approx(t_start, abs=1e-9)
    t_final = 2.0 * tau
    errors, closed = [], []
    for steps in (16, 32, 64, 128):
        dt = t_final / steps
        state, worst = start, 0.0
        for n in range(1, steps + 1):
            state, out = solver.step(state, np.array([[q1 * scale]]), dt)
            discrete = t_end + (t_start - t_end) / (1.0 + dt / tau) ** n
            for name in ("fuel_temperature_centre", "fuel_temperature_surface",
                         "clad_temperature_outer", "fuel_temperature_average"):
                worst = max(worst, abs(out[name][0, 0] - discrete))
        closed.append(worst)
        assert worst < 1e-9, worst                          # the scheme's own closed form
        assert abs(out["coolant_temperature"][0, 0] - INLET) < 1e-9
        exact = t_end + (t_start - t_end) * math.exp(-t_final / tau)
        errors.append(abs(out["fuel_temperature_centre"][0, 0] - exact))
    orders = order(errors)
    print(f"lumped rod: tau = {tau:.5f} s; errors (K) at 2 tau for 16, 32, 64, 128 steps:",
          ", ".join(f"{e:.4e}" for e in errors), "orders", ", ".join(f"{o:.3f}" for o in orders),
          f"; against the implicit Euler closed form {max(closed):.1e} K")
    assert all(0.95 < o < 1.05 for o in orders)


def test_slowest_radial_mode_of_the_pellet_decays_at_the_bessel_rate():
    """A pellet of constant properties behind a film (cladding and gap
    without resistance or heat capacity): the slowest mode is
    J0(beta r / R) exp(-alpha beta^2 t / R^2) with beta J1(beta) = Bi J0(beta).
    The decay factor of a step gives the rate of the radial discretisation
    exactly (implicit Euler: 1 / (1 + rate dt)); it is second order in the
    ring width."""
    special = pytest.importorskip("scipy.special")
    optimize = pytest.importorskip("scipy.optimize")
    errors, rates = [], []
    for rings in (8, 16, 32):
        problem = _one_cell(fuel=K_FUEL, clad=1.0e12, clad_capacity=1.0e-3,
                            gap_conductance=1.0e15, fuel_rings=rings)
        rod = problem.rod
        solver = ChannelSolver(problem)
        htc = float(film(problem, W.enthalpy(PRESSURE, problem.inlet_temperature)[:, None])[0][0, 0])
        biot = rod.clad_outer_radius * htc / K_FUEL
        beta = optimize.brentq(lambda b: b * special.j1(b) - biot * special.j0(b), 1.0, 2.4048,
                               xtol=1e-15)
        exact = (K_FUEL / C_FUEL) * beta ** 2 / rod.fuel_radius ** 2
        state = solver.steady(np.array([[20.0e3 * problem.dz[0] * problem.n_rods[0]]]))[0]
        dt, zero = 0.1, np.zeros((1, 1))
        for _ in range(220):                               # 22 s: about 6.7 time constants
            state, out = solver.step(state, zero, dt)
        before = out["fuel_temperature_centre"][0, 0] - INLET
        after = solver.step(state, zero, dt)[1]["fuel_temperature_centre"][0, 0] - INLET
        assert 1e-3 < after < before
        rates.append((before / after - 1.0) / dt)
        errors.append(abs(rates[-1] / exact - 1.0))
    orders = order(errors)
    print(f"radial mode: exact rate {exact:.6f} 1/s (Biot number {biot:.2f}); relative errors "
          "for 8, 16, 32 rings:", ", ".join(f"{e:.3e}" for e in errors),
          "orders", ", ".join(f"{o:.3f}" for o in orders))
    assert all(1.9 < o < 2.1 for o in orders)
    assert errors[-1] < 1e-3


def _driven():
    """Three channels with tabulated solids and the inputs of a transient in
    which the power, the mass flow and the inlet temperature all change:
    ``(problem, solver, power of the start, inputs at time t)``."""
    fuel, clad = table_solids()
    problem = pin(nz=16, channels=3, fuel=fuel, clad=clad, direct_fraction=0.026)
    shape = cosine_cells(problem) * np.array([[0.6], [1.0], [1.2]])

    def inputs(t):
        return (shape * (1.4 - 0.3 * math.sin(2.0 * t)),
                problem.mass_flow * (1.0 - 0.1 * min(t, 1.0)),
                problem.inlet_temperature + 3.0 * min(t / 0.5, 1.0))

    return problem, ChannelSolver(problem), shape, inputs


def test_a_nonlinear_transient_converges_at_first_order_in_the_time_step():
    """The fields after 2 s of the driven transient with 40, 80, 160 and 320
    steps (the ramps of the inputs end on a step of each): the differences
    between successive runs halve. One linearisation a step with lagged
    coefficients is first order in the time step."""
    problem, solver, shape, inputs = _driven()
    start, first = solver.steady(shape)
    runs = []
    for steps in (40, 80, 160, 320):
        state, dt = start, 2.0 / steps
        for n in range(1, steps + 1):
            power, mdot, inlet = inputs(n * dt)
            state, out = solver.step(state, power, dt, mass_flow=mdot, inlet_temperature=inlet)
        runs.append(out)
    for name in ("fuel_temperature_centre", "fuel_temperature", "clad_temperature_outer",
                 "coolant_temperature"):
        steps = [float(np.max(np.abs(a[name] - b[name]))) for a, b in zip(runs[:-1], runs[1:])]
        moved = float(np.max(np.abs(runs[-1][name] - first[name])))
        orders = order(steps)
        print(f"time step, {name}: differences (K) between 40, 80, 160, 320 steps",
              ", ".join(f"{d:.3e}" for d in steps), "orders", ", ".join(f"{o:.3f}" for o in orders),
              f"(moved by {moved:.1f} K)")
        assert all(0.9 < o < 1.1 for o in orders), name
        assert moved > 100.0 * steps[-1]


def _accounting(steps, t_final=2.0):
    """Relative defect of (stored + removed - generated) over the driven
    transient."""
    problem, solver, shape, inputs = _driven()
    state = solver.steady(shape)[0]
    stored = solver.stored_energy(state)
    dt = t_final / steps
    removed = generated = 0.0
    for n in range(1, steps + 1):
        power, mdot, inlet = inputs(n * dt)
        state, out = solver.step(state, power, dt, mass_flow=mdot, inlet_temperature=inlet)
        removed = removed + dt * mdot * out["outlet_enthalpy_rise"]
        generated = generated + dt * power.sum(axis=1)
    change = solver.stored_energy(state) - stored
    return float(np.max(np.abs(change + removed - generated) / generated)), \
        float(np.max(np.abs(change) / generated))


def test_energy_accounting_of_a_transient_closes_at_first_order_in_the_time_step():
    runs = [_accounting(steps) for steps in (25, 50, 100, 200, 400)]
    defects = [r[0] for r in runs]
    orders = order(defects)
    print("energy accounting, (stored + removed - generated) / generated for 25 to 400 steps:",
          ", ".join(f"{d:.3e}" for d in defects), "orders", ", ".join(f"{o:.3f}" for o in orders),
          f"(the stored energy changes by {runs[-1][1]:.3f} of the generated)")
    assert runs[-1][1] > 0.05                              # the transient stores something
    assert all(0.9 < o < 1.1 for o in orders[1:]) and orders[0] > 0.8
    assert defects[-1] < 2e-4


RISE = 0.1                                                # K, the step of the inlet temperature


def _front(nz, dt, t_final, omega_t=1.0, rise=RISE):
    """The profile of a step of the inlet temperature after ``t_final``:
    ``(fraction of the step at the upper faces, problem)``. No power and
    1e-12 of a rod, so the rod's heat capacity does not hold the front."""
    problem = pin(nz=nz, n_rods=1.0e-12)
    solver = ChannelSolver(problem, omega_t=omega_t)
    zero = np.zeros(problem.shape)
    state = solver.steady(zero)[0]
    old = state["enthalpy"][0, 0]
    for _ in range(int(round(t_final / dt))):
        state = solver.step(state, zero, dt, inlet_temperature=np.array([INLET + rise]))[0]
    faces = state["enthalpy"][:, 0]
    return (faces[1:] - old) / (faces[0] - old), problem


def _half_height(fraction, problem):
    k = int(np.argmax(fraction < 0.5))
    z = problem.z_faces[1:]
    return z[k - 1] + (fraction[k - 1] - 0.5) / (fraction[k - 1] - fraction[k]) * (z[k] - z[k - 1])


def test_a_step_of_the_inlet_temperature_travels_at_the_coolant_velocity():
    rho_old = float(W.density(PRESSURE, INLET))
    rho_new = float(W.density(PRESSURE, INLET + RISE))
    velocity = MASS_FLUX / rho_old
    print(f"coolant velocity {velocity:.4f} m/s")
    # (a) the amount of new coolant in the channel: mass flux times time, exactly
    for t_final in (0.2, 0.4):
        fraction, problem = _front(128, 2.0e-3, t_final)
        position = float(np.sum(problem.dz * fraction))
        assert MASS_FLUX * t_final / rho_old * (1.0 - 1e-9) < position \
            < MASS_FLUX * t_final / rho_new * (1.0 + 1e-9)
        assert abs(position / (velocity * t_final) - 1.0) < 3e-4
        assert fraction.min() > -1e-12 and fraction.max() < 1.0 + 1e-12   # no overshoot
        assert np.all(np.diff(fraction) < 1e-12)                           # monotone
        print(f"  t = {t_final} s: front at {position:.5f} m, velocity x time "
              f"{velocity * t_final:.5f} m")
    # (b) the half height of the front: its speed, and its place under refinement
    speeds, offsets = [], []
    for nz, dt in ((64, 4.0e-3), (128, 2.0e-3), (256, 1.0e-3)):
        places = []
        for t_final in (0.2, 0.4):
            fraction, problem = _front(nz, dt, t_final)
            places.append(_half_height(fraction, problem))
        speeds.append((places[1] - places[0]) / 0.2)
        offsets.append(abs(places[1] - velocity * 0.4))
    print("  half-height speed (m/s) for 64, 128, 256 cells:",
          ", ".join(f"{s:.4f}" for s in speeds),
          "; distance of the half height from velocity x time at 0.4 s (m):",
          ", ".join(f"{o:.4f}" for o in offsets))
    assert all(abs(s / velocity - 1.0) < 1e-3 for s in speeds)
    assert offsets[0] > 1.7 * offsets[1] > 1.7 ** 2 * offsets[2]           # first order
    # (c) with the storage weight 1/2 the front overshoots at a small Courant number
    fraction, _ = _front(128, 2.0e-4, 0.1, omega_t=0.5)
    assert fraction.max() > 1.0 + 1e-3 or fraction.min() < -1e-3


# ======================================================================================
# code to code: the Rattle thermal engine (its Python reference)
# ======================================================================================
def _twin_folder() -> str:
    """The engine's front end: ``GARNET_TH_TWIN``, else ``RATTLE_TH_KERNEL`` + ``/twin``,
    else an empty string (the tests that need it are skipped)."""
    given = os.environ.get("GARNET_TH_TWIN", "").strip()
    if given:
        return given
    kernel = os.environ.get("RATTLE_TH_KERNEL", "").strip()
    return os.path.join(kernel, "twin") if kernel else ""


TWIN = _twin_folder()
ENGINE_OUTPUTS = dict(tb="coolant_temperature", rho="coolant_density",
                      htc="heat_transfer_coefficient", tco="clad_temperature_outer",
                      tci="clad_temperature_inner", tfs="fuel_temperature_surface",
                      tcl="fuel_temperature_centre", tdop="fuel_temperature")


@pytest.fixture(scope="module")
def twin():
    """The engine's front end: it builds the tables (water from ``iapws``),
    writes the engine's input and runs the engine in process."""
    if not TWIN:
        pytest.skip("the independent engine is not located: set GARNET_TH_TWIN (its front "
                    "end's folder) or RATTLE_TH_KERNEL (the folder that holds twin/)")
    if not os.path.isfile(os.path.join(TWIN, "frontend.py")):
        pytest.skip(f"the independent engine is not at {TWIN}")
    pytest.importorskip("iapws")
    if TWIN not in sys.path:
        sys.path.insert(0, TWIN)
    import frontend
    return frontend


def _pair(fe, variant, n_water, n_solid, n_law=16385, nz=32, nf=8, nc=2):
    """The engine's reference pin cell and the same problem for this solver.

    The gap conductance of the thermal problem acts on the pellet surface;
    the engine's front end puts it at the mean gap radius unless told.
    ``const``: constant solids, no direct heating. ``base``: Fink's UO2 and
    MATPRO Zircaloy laws, 2.6 % of the power released in the coolant; the
    engine interpolates the conductivity integral linearly in ``n_solid``
    points, this solver integrates a piecewise-linear table of ``n_law``."""
    ref = fe.REF
    r_out = ref["d_rod"] / 2.0
    r_in = r_out - ref["t_clad"]
    radius = ref["d_pellet"] / 2.0
    case = fe.reference_case(variant, omega=0.5, n_water=n_water, n_re=n_water,
                             n_solid=n_solid, nz=nz, nf=nf, nc=nc)
    case.rod = fe.rod_coefficients(radius, r_in, r_out, nf, nc, ref["h_gap"], r_gap=radius)
    if variant == "const":
        c = fe.CONST_SOLIDS
        fuel = Solid(c["k_f"], c["rho_f"] * c["cp_f"])
        clad = Solid(c["k_c"], c["rho_c"] * c["cp_c"])
    else:
        fuel = Solid(Table.from_function(fe.k_uo2, 250.0, 3100.0, n_law),
                     Table.from_function(fe.rhocp_uo2, 250.0, 3100.0, n_law))
        clad = Solid(Table.from_function(fe.k_zry, 250.0, 1800.0, n_law),
                     Table(np.array(fe._ZRY_CP_T), fe.ZRY_RHO * np.array(fe._ZRY_CP)))
    rod = Rod(radius, r_in - radius, ref["t_clad"], fuel, clad, ref["h_gap"],
              doppler_weight=ref["a_dopp"],
              direct_fraction=ref["f_dir"] if variant == "base" else 0.0,
              fuel_rings=nf, clad_rings=nc)
    area = ref["pitch"] ** 2 - math.pi * r_out ** 2
    problem = ThermalProblem(
        z_faces=np.linspace(0.0, ref["length"], nz + 1), n_rods=[1.0], flow_area=[area],
        hydraulic_diameter=[4.0 * area / (math.pi * ref["d_rod"])],
        mass_flow=[ref["G"] * area], inlet_temperature=[ref["t_in"]],
        pressure=ref["p_mpa"] * 1.0e6, rod=rod)
    power = np.array([[dz * (a + b) for dz, a, b in zip(case.dz, case.q_rod[0], case.q_dir[0])]])
    return case, problem, power


def _differences(solver, state, out, channel):
    """Largest differences of this solver's outputs from the engine's."""
    d = {key: float(np.max(np.abs(channel[key] - out[name][0])))
         for key, name in ENGINE_OUTPUTS.items()}
    # the engine's average weighs the nodes by their volumes
    nodes = solver.node_temperatures(state)[0][0]          # (cells, nodes)
    d["tavg"] = float(np.max(np.abs(channel["tavg"] - nodes @ solver.pnode)))
    d["hf"] = float(np.max(np.abs(channel["hf"] - state["enthalpy"][:, 0])))
    return d


def _steady_differences(fe, variant, n_water, n_solid):
    case, problem, power = _pair(fe, variant, n_water, n_solid)
    status, clamped, channels, _ = fe.run_case(case)
    assert status == 0 and tuple(clamped) == (0, 0, 0)
    solver = ChannelSolver(problem)
    state, out = solver.steady(power)
    return _differences(solver, state, out, channels[0]), out


def _show(title, d):
    print(f"{title}:", ", ".join(f"{k} {v:.2e}" for k, v in d.items()))


#: Largest differences from the engine measured on 2026-12-25 with its tables
#: at their limit of 4096 points: K; kg/m^3 for rho, W/(m^2 K) for htc, J/kg
#: for hf. The tests allow MARGIN times these. The steady face enthalpies are
#: the same running sums in both solvers and differ by rounding (7e-10 J/kg).
MARGIN = 4.0
MEASURED = {
    "steady, constant solids": dict(
        tb=4.41e-6, rho=1.08e-5, htc=3.54e-3, tco=4.52e-6, tci=4.52e-6, tfs=4.52e-6,
        tcl=4.52e-6, tdop=4.52e-6, tavg=4.52e-6),
    "transient, constant solids": dict(
        tb=7.37e-6, rho=2.35e-5, htc=5.14e-3, tco=1.07e-4, tci=7.89e-5, tfs=3.20e-5,
        tcl=5.14e-6, tdop=2.27e-5, tavg=1.13e-5, hf=3.04e-2),
    "steady, laws": dict(
        tb=4.41e-6, rho=1.08e-5, htc=3.54e-3, tco=4.52e-6, tci=1.28e-5, tfs=1.28e-5,
        tcl=9.11e-5, tdop=3.29e-5, tavg=4.95e-5),
    "transient, laws": dict(
        tb=1.51e-5, rho=5.83e-5, htc=5.65e-3, tco=1.75e-4, tci=2.98e-4, tfs=1.45e-3,
        tcl=4.18e-3, tdop=1.55e-3, tavg=1.73e-3, hf=1.06e-1),
}
STEADY_ENTHALPY = 1e-8                                    # J/kg


def _within(title, d):
    print(f"{title}:", ", ".join(f"{k} {v:.2e}" for k, v in d.items()))
    for key, measured in MEASURED[title].items():
        assert d[key] < MARGIN * measured, (title, key, d[key])
    if title.startswith("steady"):
        assert d["hf"] < STEADY_ENTHALPY


def test_steady_state_agrees_with_the_independent_engine(twin):
    """Constant solids. The engine interpolates the water properties and the
    Reynolds power in tables; here they are functions. The differences fall
    with the square of the table spacing and at 4096 points (the engine's
    limit) are a few micro-kelvin."""
    coarse, _ = _steady_differences(twin, "const", 1025, 257)
    fine, out = _steady_differences(twin, "const", 4096, 257)
    _show("steady, constant solids, tables of 1025 points", coarse)
    _within("steady, constant solids", fine)
    for key in ("tb", "rho", "htc", "tco", "tcl"):
        assert 12.0 < coarse[key] / fine[key] < 20.0, key  # 16 at second order
    # the two averages: the engine's volume weights against the trapezoidal
    # rule in r^2, which is exact here; they differ by (T_centre - T_surface) / (4 nf^2)
    rise = out["fuel_temperature_centre"][0] - out["fuel_temperature_surface"][0]
    mid = 0.5 * (out["fuel_temperature_centre"][0] + out["fuel_temperature_surface"][0])
    assert np.max(np.abs(out["fuel_temperature_average"][0] - mid)) < 1e-9
    print(f"  the volume-weighted average of the engine is low by up to {rise.max() / 256.0:.3f} K"
          " (8 rings)")


def _transient_differences(fe, variant, n_water, n_solid, steps=60, dt=0.05):
    """Power times 1.5 at once, the mass flow down by 10 % and the inlet up
    by 3 K over the first second; the largest differences over all steps."""
    case, problem, power = _pair(fe, variant, n_water, n_solid)
    ref = fe.REF
    status, _, channels, _ = fe.run_case(case)
    assert status == 0
    solver = ChannelSolver(problem)
    state, out = solver.steady(power)
    mdot0 = case.channels[0]["mdot"]

    def flow(t):
        return mdot0 * (1.0 - 0.1 * min(t, 1.0))

    def inlet(t):
        return ref["t_in"] + 3.0 * min(t, 1.0)

    def boundary(t, case0):
        c = case0.copy()
        c.q_rod = [[1.5 * q for q in case0.q_rod[0]]]
        c.q_dir = [[1.5 * q for q in case0.q_dir[0]]]
        c.channels = [dict(case0.channels[0], mdot=flow(t),
                           h_in=fe.h_water(ref["p_mpa"], inlet(t)))]
        return c

    history, clamps = [], {}
    fe.drive(case, fe.state_of(channels), dt, steps, boundary,
             lambda t, chans: history.append(chans), clamps)
    assert tuple(clamps["clamped"]) == (0, 0, 0)
    worst = {}
    for n in range(1, steps + 1):
        t = n * dt
        state, out = solver.step(state, 1.5 * power, dt, mass_flow=np.array([flow(t)]),
                                 inlet_temperature=np.array([inlet(t)]))
        d = _differences(solver, state, out, history[n][0])
        worst = {k: max(v, worst.get(k, 0.0)) for k, v in d.items()}
    moved = float(out["fuel_temperature_centre"].max()
                  - solver.steady(power)[1]["fuel_temperature_centre"].max())
    return worst, moved


def test_transient_agrees_with_the_independent_engine(twin):
    """Constant solids, 60 steps of 0.05 s with all three inputs changing.
    Both solvers take the same step (same weights, same linearisation), so
    they differ by the engine's tables only: at second order in the spacing
    where a table gives a value, and at first order where its slope is used
    (the lagged heat capacity of the coolant is the slope of the engine's
    temperature table), which is what the cladding surface shows."""
    coarse, _ = _transient_differences(twin, "const", 1025, 257)
    fine, moved = _transient_differences(twin, "const", 4096, 257)
    _show("transient, constant solids, tables of 1025 points", coarse)
    _within("transient, constant solids", fine)
    print(f"  (the peak centre temperature moved by {moved:.1f} K)")
    assert moved > 150.0
    assert 10.0 < coarse["tb"] / fine["tb"] < 20.0
    assert 3.0 < coarse["tco"] / fine["tco"] < 5.0


def test_temperature_dependent_solids_agree_with_the_independent_engine(twin):
    """Fink's UO2 and MATPRO Zircaloy laws, 2.6 % direct heating. The engine
    interpolates the conductivity integral linearly between its points (the
    conductivity is then constant between them), this solver takes the
    conductivity as piecewise linear: the steady rod temperatures agree to
    the square of the engine's spacing, and a transient, in which the lagged
    conductivity enters, to the spacing itself."""
    coarse, _ = _steady_differences(twin, "base", 4096, 1025)
    fine, _ = _steady_differences(twin, "base", 4096, 4096)
    _show("steady, laws, 1025 solid points", coarse)
    _within("steady, laws", fine)
    assert 12.0 < coarse["tcl"] / fine["tcl"] < 20.0
    t_coarse, _ = _transient_differences(twin, "base", 4096, 1025, steps=40)
    t_fine, moved = _transient_differences(twin, "base", 4096, 4096, steps=40)
    _show("transient, laws, 1025 solid points", t_coarse)
    _within("transient, laws", t_fine)
    print(f"  (the peak centre temperature moved by {moved:.1f} K)")
    assert moved > 100.0
    assert 3.0 < t_coarse["tcl"] / t_fine["tcl"] < 6.0


# ======================================================================================
# timings (printed, not asserted)
# ======================================================================================
def _timings(channels, repeats):
    lines = []
    for label, (fuel, clad) in (("constant solids", (K_FUEL, K_CLAD)),
                                ("tabulated solids", table_solids())):
        problem = pin(nz=32, channels=channels, fuel=fuel, clad=clad)
        solver = ChannelSolver(problem)
        power = cosine_cells(problem)
        best = [math.inf, math.inf]
        for _ in range(repeats):
            t0 = time.perf_counter()
            state, out = solver.steady(power)
            t1 = time.perf_counter()
            solver.step(state, 1.1 * power, 0.05)
            t2 = time.perf_counter()
            best = [min(best[0], t1 - t0), min(best[1], t2 - t1)]
        cells = channels * 32
        lines.append(f"{channels} channels x 32 cells, {label}: steady {best[0] * 1e3:.2f} ms "
                     f"({best[0] / cells * 1e9:.0f} ns a cell), transient step "
                     f"{best[1] * 1e3:.2f} ms ({best[1] / cells * 1e9:.0f} ns a cell)")
        assert np.all(np.isfinite(out["fuel_temperature"]))
    return lines


def test_timing_of_193_channels():
    print("\n".join(_timings(193, 20)))


@pytest.mark.slow
def test_timing_of_50000_channels():
    print("\n".join(_timings(50000, 3)))


def test_the_engine_folder_comes_from_the_environment_only(monkeypatch):
    monkeypatch.delenv("GARNET_TH_TWIN", raising=False)
    monkeypatch.delenv("RATTLE_TH_KERNEL", raising=False)
    assert _twin_folder() == ""
    monkeypatch.setenv("RATTLE_TH_KERNEL", "/some/kernel")
    assert _twin_folder() == os.path.join("/some/kernel", "twin")
    monkeypatch.setenv("GARNET_TH_TWIN", "/else/where")
    assert _twin_folder() == "/else/where"
