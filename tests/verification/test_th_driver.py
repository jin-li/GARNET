"""The in-process host of the thermal-hydraulic coupling (garnet.th.driver;
docs/th_coupling.md, section 5).

Part 1, mock solvers whose coupled problem has a closed form. The neutronics
mock gives the cell-local power density

    q = q0 * (1 - g_f (Tf - Tf0) - g_c (Tc - Tc0) + g_rho (rho - rho0))

and the thermal mock ``Tf = Tin + a_f P``, ``Tc = Tin + a_c P``,
``rho = rho_in - b P`` in each cell. With one neutronics cell of volume V for
each TH cell the coupled map is affine with a rank-one Jacobian in each cell,
whose only non-zero eigenvalue is

    lambda = -V q0 (g_f a_f + g_c a_c + g_rho b)

(-0.5 for q0 = 100 W/cm^3 with the numbers below), eigenvector
``(a_f, a_c, -b)``. Under relaxation ``omega`` the error along it is
multiplied by ``1 - omega + omega * lambda`` in each iteration, and the fixed
point is ``P* = V q0 / (1 - lambda)``. Checked:

* the measured residual ratio equals the predicted factor, and the number of
  iterations equals the count the factor predicts, per-field tolerances
  included; a map with lambda = -1.5 diverges at omega = 1 (flagged, not
  raised) and converges at the predicted 0.75 with omega = 0.7;
* the fixed point does not depend on omega, on the starting field or on
  Anderson acceleration, and equals the closed form; on axial meshes that
  do not match it equals a direct linear solve of the system assembled from
  the map, and the asymptotic contraction is the spectral radius of that
  system;
* Anderson reaches the same fixed point in fewer iterations;
* the result is an evaluated state: k, power density and power are those
  of the returned ``fields``, bit for bit, and not those of ``response``.

Transient: the neutronics mock is an amplitude with feedback reactivity,
``n+ = n / (1 - w rho(fields) / Lambda)`` over a window ``w``; the thermal
mock is ``C dT/dt = P - H (T - Tin)`` by backward Euler. Checked against
recursions written here: the explicit host is the staggered recursion (window
start fields; power at the window end, or the mean of start and end), the
implicit host is the monolithic backward-Euler step (a scalar root, brentq);
the two differ at first order in the window (halving). Negative controls: a
neutronics mock whose restore leaves the amplitude where it is, and a thermal
mock whose restore leaves the temperature, each fail the implicit check; a
restore that does nothing at all is refused by the rollback controller.

Part 2, real solvers, each test with two thermal participants: the Rattle
engine (skipped without it; RATTLE_TH_KERNEL) and GARNET's own solver
(garnet.th.adapters.internal), with the same tolerances. GARNET's two-group
diffusion eigenvalue solver, four assemblies with axial reflectors and cross
sections that depend on the three fields, coupled with the thermal
participant on an axial mesh that does not match. It converges; the
state is the same from two starting fields, two relaxation factors and with
Anderson; the mapped power is the requested power; the participant's energy
balance is within its tolerance; the iteration contracts as the Jacobian of
the map says (finite differences of the two solvers, without the host). The
transient host with the participant as the thermal side of the mock
amplitude: rollback inside implicit windows, and the first-order gap between
the two schemes. And with real solvers on both sides, GARNET's transient
diffusion solver and the participant: the null transient holds the coupled
steady state, and after a change of the absorption the two schemes differ at
first order in the window.

Measured 2026-12-25 (CPU; vv/verification/th-coupling/core.md).
Mock, steady: contraction factors 0.5, 0.1, 0.35 predicted, measured within
0, 5e-12, 2e-11; fixed point within 9e-10 K of the closed form for three
relaxation factors and two starts; non-matching meshes within 1e-9 K of the
linear solve, residual ratio 0.916520252308 against the spectral radius
0.916520252307; Anderson(6) 18 iterations against 356 (16 against 316 on the
non-matching meshes).
Mock, transient: explicit host against the recursion 9e-15 (amplitude) and
1.4e-12 K; implicit against the monolithic step 3.4e-12 and 7.3e-10 K in 7
to 9 passes; gap between the schemes over 2 s at 10 to 160 windows: ratios
2.04, 2.03, 2.03, 2.02 (amplitude) and 1.74, 1.85, 1.92, 1.96 (temperature);
broken rollbacks miss the monolithic step by 4.0 and 0.33 in the amplitude.
Diffusion with Rattle: 11 iterations to the default tolerances, k from
1.261015 at the zero-power fields to 1.239101; with tolerances of 1e-5 K 17
iterations (9 with Anderson), k = 1.239101377 in all five runs, fields within
6.7e-6 K. Jacobian of rank 31 (the 32nd eigenvalue 5.7e-5), spectral radius
0.32508 (a complex pair, period 5.8 iterations) against a measured
contraction of 0.32400; relaxed by 0.7 and 0.5 the measured factor is within
1.5 % of 1 - omega. Transient with Rattle over 4 s at 8 to 64 windows: gap
ratios 1.77, 1.87, 1.94 (amplitude) and 1.63, 1.78, 1.88 (peak fuel
temperature). Diffusion kinetics with Rattle: null transient, power within
3.9e-11 and fields within 1.6e-8 K over 0.2 s; thermal absorption -0.3 %,
1 s in 8, 16, 32 windows: power to 1.249 of the initial power (32 implicit
windows), gap ratios 1.94, 1.98 (power) and 2.03, 2.01 (peak fuel
temperature).
With the internal participant (measured 2026-12-25 afternoon): the same
iteration counts (17, 9 with Anderson), k = 1.239101419 (4.2e-8 above
Rattle's), fields of the five runs within 6.7e-6 K; spectral radius 0.32512
against a measured 0.32415; transient gap ratios 1.77, 1.87, 1.94 and 1.63,
1.78, 1.88; diffusion kinetics: null transient within 9.6e-11 (power) and
1.8e-8 K, gap ratios 1.94, 1.98 and 2.03, 2.01.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq

from garnet.grid import Grid
from garnet.rollback import StateCheckpointMixin
from garnet.th.driver import DEFAULT_TOLERANCES, coupled_steady, coupled_transient
from garnet.th.mapping import ChannelMap
from garnet.th.participant import FEEDBACK_FIELDS, ThermalParticipant, ThermalSolveError
from garnet.th.problem import Rod, Solid, ThermalProblem

FUEL, COOLANT, DENSITY = FEEDBACK_FIELDS

# ---- the mock coupled problem ---------------------------------------------------------
T_IN, RHO_IN = 560.0, 740.0                  # K, kg/m^3
A_F, A_C, B = 2.0e-3, 1.0e-4, 5.0e-4         # K/W, K/W, kg/m^3/W: the thermal mock
G_F, G_C, G_RHO = 5.0e-4, 5.0e-3, 2.0e-3     # 1/K, 1/K, m^3/kg: the neutronics mock
SLOPE = G_F * A_F + G_C * A_C + G_RHO * B    # 2.5e-6 1/W
VOLUME = 10.0 * 10.0 * 20.0                  # cm^3: one neutronics cell
ZERO_POWER = {FUEL: T_IN, COOLANT: T_IN, DENSITY: RHO_IN}
K_SLOPE = {FUEL: -1.0e-5, COOLANT: -2.0e-5, DENSITY: 3.0e-4}      # the mock's k(fields)
FILL = {FUEL: 555.0, COOLANT: 550.0, DENSITY: 760.0}
TIGHT = {FUEL: 1e-9, COOLANT: 1e-10, DENSITY: 1e-9}


class MockEigen:
    """Steady neutronics with named inputs: q and k are closed functions of
    the three cell fields."""

    def __init__(self, q0):
        self.q0 = np.asarray(q0, dtype=float)
        self.inputs: dict = {}
        self.time, self.solves = 0.0, 0

    def set_input(self, name, values):
        assert name in FEEDBACK_FIELDS
        self.inputs[name] = np.array(values, dtype=float)

    def q_of(self, cells) -> np.ndarray:
        u = (G_F * (cells[FUEL] - T_IN) + G_C * (cells[COOLANT] - T_IN)
             - G_RHO * (cells[DENSITY] - RHO_IN))
        return self.q0 * (1.0 - u)

    @staticmethod
    def k_of(cells) -> float:
        return 1.0 + sum(K_SLOPE[name] * float(np.mean(cells[name] - ZERO_POWER[name]))
                         for name in FEEDBACK_FIELDS)

    def advance(self, dt):
        self._q = self.q_of(self.inputs)
        self.k_eff = self.k_of(self.inputs)
        self.time += dt
        self.solves += 1
        return SimpleNamespace(k_eff=self.k_eff)

    def power_density(self):
        return self._q


class MockChannels(ThermalParticipant):
    """Cell-local thermal mock. Steady: T = Tin + a_f P. Transient: the fuel
    temperature follows ``C dT/dt = P - H (T - Tin)`` (backward Euler) with
    ``H = 1 / a_f``; coolant temperature and density are algebraic in it, so
    that a transient at rest is the steady state."""

    name = "mock"
    heat_capacity = 1000.0              # J/K of a cell: time constant C a_f = 2 s
    fail_above = None                   # W: refuse a larger total power (a failure to test)

    def _outputs_of(self, t, inputs):
        rise = t - inputs["inlet_temperature"][:, None]
        return {FUEL: t, COOLANT: inputs["inlet_temperature"][:, None] + (A_C / A_F) * rise,
                DENSITY: RHO_IN - (B / A_F) * rise,
                "outlet_enthalpy_rise": (rise / A_F).sum(axis=1) / inputs["mass_flow"]}

    def _solve_steady(self, inputs):
        t = inputs["inlet_temperature"][:, None] + A_F * inputs["power"]
        return {"t": t}, self._outputs_of(t, inputs)

    def _step(self, state, inputs, dt):
        if self.fail_above is not None and inputs["power"].sum() > self.fail_above:
            raise ThermalSolveError("mock: the power is above the limit of this test")
        c, h = self.heat_capacity, 1.0 / A_F
        t = (c * state["t"] / dt + inputs["power"]
             + h * inputs["inlet_temperature"][:, None]) / (c / dt + h)
        return {"t": t}, self._outputs_of(t, inputs)


def mock_problem(n_channels, z_faces):
    rod = Rod(fuel_radius=4.1e-3, gap_width=7e-5, clad_thickness=5.7e-4,
              fuel=Solid(3.0, 3.0e6), clad=Solid(16.0, 2.0e6), gap_conductance=1.0e4)
    full = np.ones(n_channels)
    return ThermalProblem(z_faces=z_faces, n_rods=264.0 * full, flow_area=0.0235 * full,
                          hydraulic_diameter=0.0119 * full, mass_flow=82.0 * full,
                          inlet_temperature=T_IN * full, pressure=15.5e6, rod=rod)


def matched(shape=(2, 2, 6)):
    """One neutronics cell of VOLUME for each TH cell."""
    nx, ny, nz = shape
    grid = Grid(shape=shape, size=(10.0 * nx, 10.0 * ny, 20.0 * nz))
    z_faces = 0.2 * np.arange(nz + 1)
    cmap = ChannelMap.from_grid(grid, np.arange(nx * ny).reshape(nx, ny), z_faces)
    assert np.all(cmap.mapped_volume == VOLUME)
    return grid, cmap, mock_problem(nx * ny, z_faces)


def start_fields(shape, seed=None):
    x = {name: np.full(shape, ZERO_POWER[name]) for name in FEEDBACK_FIELDS}
    if seed is not None:
        rng = np.random.default_rng(seed)
        x[FUEL] = x[FUEL] + 600.0 * rng.random(shape)
        x[COOLANT] = x[COOLANT] + 40.0 * rng.random(shape)
        x[DENSITY] = x[DENSITY] - 150.0 * rng.random(shape)
    return x


def ratios(result, name):
    r = np.array(result.residual_history[name])
    return r[1:] / r[:-1]


# ---- steady state, mock solvers ----------------------------------------------------------
@pytest.mark.parametrize("omega, factor", [(1.0, 0.5), (0.6, 0.1), (0.9, 0.35)])
def test_measured_contraction_equals_the_predicted_factor(omega, factor):
    grid, cmap, problem = matched()
    lam = -VOLUME * 100.0 * SLOPE
    assert lam == pytest.approx(-0.5, rel=1e-14)
    assert abs(1.0 - omega + omega * lam) == pytest.approx(factor, rel=1e-12)
    result = coupled_steady(MockEigen(np.full(grid.shape, 100.0)), MockChannels(problem), cmap,
                            fill=FILL, relaxation=omega, max_iterations=200)
    assert result.converged
    # starting from the zero-power state the error lies along the eigenvector:
    # every ratio is the factor, from the first iteration on, for every field
    for name in FEEDBACK_FIELDS:
        measured = ratios(result, name)
        assert measured.size >= 4
        assert np.max(np.abs(measured - factor)) <= 1e-9, (name, measured)
    # and the number of iterations is the one the factor predicts: the first
    # residual is the response to the zero-power fields, a * V q0
    first = {FUEL: A_F * VOLUME * 100.0, COOLANT: A_C * VOLUME * 100.0,
             DENSITY: B * VOLUME * 100.0}
    for name in FEEDBACK_FIELDS:
        assert result.history[0].residual[name] == pytest.approx(first[name], rel=1e-12)
    predicted = max(1 + math.ceil(math.log(first[name] / DEFAULT_TOLERANCES[name])
                                  / math.log(1.0 / factor)) for name in FEEDBACK_FIELDS)
    assert result.iterations == predicted
    # the closed-form fixed point, within the tolerance over (1 - factor)
    p_star = VOLUME * 100.0 / (1.0 - lam)
    for name, slope in ((FUEL, A_F), (COOLANT, A_C), (DENSITY, -B)):
        exact = ZERO_POWER[name] + slope * p_star
        assert np.max(np.abs(result.fields[name] - exact)) <= 2.0 * DEFAULT_TOLERANCES[name]


def test_the_tolerance_of_each_field_decides():
    """Loosen two tolerances and tighten the third: the iteration count is the
    one predicted for the third alone."""
    grid, cmap, problem = matched()
    first = {FUEL: A_F * VOLUME * 100.0, COOLANT: A_C * VOLUME * 100.0,
             DENSITY: B * VOLUME * 100.0}
    counts = {}
    for name in FEEDBACK_FIELDS:
        tol = {other: 1e6 for other in FEEDBACK_FIELDS}
        tol[name] = 1e-6
        result = coupled_steady(MockEigen(np.full(grid.shape, 100.0)), MockChannels(problem),
                                cmap, fill=FILL, tolerances=tol, max_iterations=200)
        counts[name] = result.iterations
        assert result.converged
        assert result.iterations == 1 + math.ceil(math.log(first[name] / 1e-6) / math.log(2.0))
        assert result.residual[name] <= 1e-6
    assert counts[FUEL] > counts[DENSITY] > counts[COOLANT]


def test_a_divergent_map_is_flagged_and_relaxation_cures_it():
    grid, cmap, problem = matched()
    q0 = np.full(grid.shape, 300.0)                   # lambda = -1.5
    p_star = VOLUME * 300.0 / 2.5
    # start 100 W from the fixed point, along the eigenvector (the mock is
    # linear: far from the fixed point a divergent iteration asks the thermal
    # solver for a negative power, which the participant refuses)
    near = {FUEL: np.full(cmap.th_shape, T_IN + A_F * (p_star + 100.0)),
            COOLANT: np.full(cmap.th_shape, T_IN + A_C * (p_star + 100.0)),
            DENSITY: np.full(cmap.th_shape, RHO_IN - B * (p_star + 100.0))}
    bad = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL, x0=near,
                         max_iterations=12)
    assert not bad.converged and bad.iterations == 12
    for name in FEEDBACK_FIELDS:
        assert np.max(np.abs(ratios(bad, name) - 1.5)) <= 1e-9
    assert bad.residual[FUEL] == pytest.approx(A_F * 100.0 * 2.5 * 1.5 ** 11, rel=1e-9)
    assert "NOT CONVERGED" in repr(bad)
    # the same start with omega = 0.7: |1 - 0.7 - 0.7 * 1.5| = 0.75
    good = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL, x0=near,
                          relaxation=0.7, max_iterations=200)
    assert good.converged
    assert np.max(np.abs(ratios(good, FUEL) - 0.75)) <= 1e-9
    assert np.max(np.abs(good.fields[FUEL] - (T_IN + A_F * p_star))) <= 0.02
    # and from the zero-power state with omega = 0.5: |1 - 0.5 - 0.5 * 1.5| = 0.25
    cold = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                          relaxation=0.5, max_iterations=200)
    assert cold.converged
    assert np.max(np.abs(ratios(cold, FUEL) - 0.25)) <= 1e-9
    assert np.max(np.abs(cold.fields[FUEL] - (T_IN + A_F * p_star))) <= 0.02


def shaped_q0(grid):
    """A power shape with a spread of eigenvalues: lambda from -0.93 to -0.14
    on the eight axial cells of the matched case."""
    nx, ny, nz = grid.shape
    axial = np.cos(np.pi * (np.arange(nz) + 0.5 - 0.5 * nz) / (nz + 1.0))
    radial = np.linspace(0.45, 1.0, nx * ny).reshape(nx, ny)
    return 188.0 * radial[:, :, None] * axial[None, None, :]


def test_fixed_point_is_independent_of_relaxation_and_starting_field():
    grid, cmap, problem = matched((2, 2, 8))
    q0 = shaped_q0(grid)
    lam = -VOLUME * q0 * SLOPE
    assert -0.95 < lam.min() < -0.9 and lam.max() > -0.15
    p_star = (VOLUME * q0 / (1.0 - lam)).reshape(cmap.th_shape)
    exact = {FUEL: T_IN + A_F * p_star, COOLANT: T_IN + A_C * p_star,
             DENSITY: RHO_IN - B * p_star}
    worst = 0.0
    for omega in (1.0, 0.7, 0.5):
        for seed in (None, 3):
            result = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                                    x0=start_fields(cmap.th_shape, seed), relaxation=omega,
                                    tolerances=TIGHT, max_iterations=2000)
            assert result.converged, (omega, seed)
            for name in FEEDBACK_FIELDS:
                gap = np.max(np.abs(result.fields[name] - exact[name]))
                # |x - x*| <= |residual| / (1 - |lambda|), here below 17 tolerances
                assert gap <= 20.0 * TIGHT[name], (omega, seed, name, gap)
                worst = max(worst, gap / TIGHT[name])
            assert np.max(np.abs(result.power - p_star)) <= 1e-6
    assert worst > 0.0


def unmatched():
    """Axial meshes that do not match, a channel of two radial cells, a
    radial cell without a channel, and neutronics cells above and below the
    TH mesh."""
    grid = Grid(shape=(2, 2, 9), size=(20.0, 20.0, 180.0))
    z_faces = np.array([0.0, 0.21, 0.52, 0.80, 1.07, 1.30])        # 20 cm .. 150 cm
    cmap = ChannelMap.from_grid(grid, np.array([[0, 1], [1, -1]]), z_faces, z_offset=20.0)
    return grid, cmap, mock_problem(2, z_faces)


def assembled(cmap, q0):
    """The coupled mock problem as matrices, from the map applied to unit
    fields: P = W D (1 - SLOPE M P) at the fixed point."""
    n_th, n_cell = int(np.prod(cmap.th_shape)), int(np.prod(cmap.cell_shape))
    w = np.zeros((n_th, n_cell))
    for j in range(n_cell):
        unit = np.zeros(n_cell)
        unit[j] = 1.0
        w[:, j] = cmap.to_channels(unit.reshape(cmap.cell_shape)).ravel()
    m = np.zeros((n_cell, n_th))
    for i in range(n_th):
        unit = np.zeros(n_th)
        unit[i] = 1.0
        m[:, i] = cmap.to_cells(unit.reshape(cmap.th_shape), fill=0.0).ravel()
    wd = w * q0.ravel()[None, :]
    jacobian = -SLOPE * wd @ m                       # of P -> P, and of the fields
    p_star = np.linalg.solve(np.eye(n_th) - jacobian, wd @ np.ones(n_cell))
    return jacobian, p_star.reshape(cmap.th_shape)


def test_non_matching_meshes_reach_the_fixed_point_of_the_assembled_system():
    grid, cmap, problem = unmatched()
    q0 = 0.5 * shaped_q0(grid)
    jacobian, p_star = assembled(cmap, q0)
    eigenvalues = np.linalg.eigvals(jacobian)
    radius = float(np.max(np.abs(eigenvalues)))
    assert 0.5 < radius < 0.95
    exact = {FUEL: T_IN + A_F * p_star, COOLANT: T_IN + A_C * p_star,
             DENSITY: RHO_IN - B * p_star}
    runs = []
    for omega, depth, seed in ((1.0, 0, None), (0.6, 0, 5), (1.0, 6, None), (0.8, 4, 5)):
        result = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                                x0=start_fields(cmap.th_shape, seed), relaxation=omega,
                                anderson_depth=depth, tolerances=TIGHT, max_iterations=2000)
        assert result.converged, (omega, depth, seed)
        for name in FEEDBACK_FIELDS:
            gap = np.max(np.abs(result.fields[name] - exact[name]))
            assert gap <= 50.0 * TIGHT[name], (omega, depth, seed, name, gap)
        # all the heat of the mapped cells arrives, none of the heat outside them
        q = result.power_density
        assert result.power.sum() == pytest.approx(cmap.mapped_power(q), rel=1e-14)
        assert result.history[-1].unmapped_power == pytest.approx(cmap.unmapped_power(q),
                                                                  rel=1e-14)
        assert result.history[-1].unmapped_power > 0.2 * result.power.sum()
        runs.append(result)
    # plain iteration: the residual ratio tends to the spectral radius (read at
    # iteration 100, residual 0.1 K: later the rounding of the fields, 1e-13 K,
    # shows in the ratio of residuals of 1e-9 K)
    measured = ratios(runs[0], FUEL)
    assert runs[0].iterations > 200
    assert measured[100] == pytest.approx(radius, rel=1e-8), (measured[95:105], radius)
    # Anderson: the same fixed point in fewer iterations
    assert runs[2].iterations < 0.5 * runs[0].iterations, (runs[2].iterations,
                                                             runs[0].iterations)
    assert runs[3].iterations < runs[1].iterations


def test_anderson_reaches_the_same_fixed_point_in_fewer_iterations():
    grid, cmap, problem = matched((2, 2, 8))
    q0 = shaped_q0(grid)
    lam = -VOLUME * q0 * SLOPE
    p_star = (VOLUME * q0 / (1.0 - lam)).reshape(cmap.th_shape)
    plain = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                           tolerances=TIGHT, max_iterations=2000)
    fast = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                          tolerances=TIGHT, anderson_depth=6, max_iterations=2000)
    assert plain.converged and fast.converged
    # plain iteration contracts at the largest |lambda| = 0.93: hundreds of iterations
    assert plain.iterations > 300
    assert fast.iterations < plain.iterations / 5, (fast.iterations, plain.iterations)
    for result in (plain, fast):
        assert np.max(np.abs(result.fields[FUEL] - (T_IN + A_F * p_star))) <= 20.0 * TIGHT[FUEL]
        assert np.max(np.abs(result.fields[DENSITY] - (RHO_IN - B * p_star))) \
            <= 20.0 * TIGHT[DENSITY]


@pytest.mark.parametrize("depth", [0, 5])
def test_the_result_is_an_evaluated_state(depth):
    """k, power density and power belong to ``fields``; ``response`` is what
    the thermal solver made of that power, and the participant holds it."""
    grid, cmap, problem = unmatched()
    q0 = 0.5 * shaped_q0(grid)
    neutronics, thermal = MockEigen(q0), MockChannels(problem)
    loose = {FUEL: 2.0, COOLANT: 0.1, DENSITY: 0.5}
    result = coupled_steady(neutronics, thermal, cmap, fill=FILL, tolerances=loose,
                            relaxation=0.8, anderson_depth=depth,
                            x0=start_fields(cmap.th_shape, 7))
    assert result.converged and result.iterations > 2
    cells = {name: cmap.to_cells(result.fields[name], FILL[name]) for name in FEEDBACK_FIELDS}
    assert result.k_eff == MockEigen.k_of(cells)                              # bit for bit
    assert np.array_equal(result.power_density, neutronics.q_of(cells))
    assert np.array_equal(result.power, cmap.to_channels(result.power_density))
    assert result.k_eff == result.history[-1].k_eff == result.k_history[-1]
    # the response is G(fields), within the tolerances of fields and not equal to them
    check = MockChannels(problem)
    check.set_input("power", result.power)
    check.advance(1.0)
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(result.response[name], check.output(name))
        assert np.array_equal(result.response[name], thermal.output(name))
        gap = np.max(np.abs(result.response[name] - result.fields[name]))
        assert gap == result.residual[name] and 0.0 < gap <= loose[name]
    # k of the response is another number: the state is not a mixture of the two
    response_cells = {name: cmap.to_cells(result.response[name], FILL[name])
                      for name in FEEDBACK_FIELDS}
    assert abs(MockEigen.k_of(response_cells) - result.k_eff) > 1e-7
    # the result does not alias the solvers: another solve leaves it alone
    kept = {name: result.fields[name].copy() for name in FEEDBACK_FIELDS}
    kept_response = {name: result.response[name].copy() for name in FEEDBACK_FIELDS}
    thermal.set_input("power", 0.5 * result.power)
    thermal.advance(1.0)
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(result.fields[name], kept[name])
        assert np.array_equal(result.response[name], kept_response[name])


def test_fill_values_reach_the_cells_without_a_channel():
    grid, cmap, problem = unmatched()
    neutronics = MockEigen(0.5 * shaped_q0(grid))
    fill = dict(FILL)
    fill[COOLANT] = 500.0 + np.arange(grid.n_cells).reshape(grid.shape)   # a fill field
    result = coupled_steady(neutronics, MockChannels(problem), cmap, fill=fill,
                            anderson_depth=6)
    assert result.converged
    outside = ~cmap.mapped
    assert outside.sum() == 9 + 3 * 2            # no channel; below and above the TH mesh
    assert np.all(neutronics.inputs[FUEL][outside] == FILL[FUEL])
    assert np.all(neutronics.inputs[DENSITY][outside] == FILL[DENSITY])
    assert np.array_equal(neutronics.inputs[COOLANT][outside], fill[COOLANT][outside])
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(neutronics.inputs[name],
                              cmap.to_cells(result.fields[name], fill[name]))
    # a cell half outside the TH mesh takes the TH value, not a blend with the fill
    assert neutronics.inputs[FUEL][0, 0, 7] == result.fields[FUEL][0, 4]


def test_the_default_start_is_the_participants_state():
    grid, cmap, problem = matched()
    q0 = np.full(grid.shape, 100.0)
    # no solution yet: the zero-power response (one more thermal solve)
    thermal = MockChannels(problem)
    first = coupled_steady(MockEigen(q0), thermal, cmap, fill=FILL)
    assert thermal.step_count == first.iterations + 1
    assert first.history[0].residual[FUEL] == pytest.approx(A_F * VOLUME * 100.0, rel=1e-12)
    # with a solution: continue from it; the converged state needs one iteration
    again = coupled_steady(MockEigen(q0), thermal, cmap, fill=FILL)
    assert again.iterations == 1 and again.converged
    assert thermal.step_count == first.iterations + 2
    assert np.array_equal(again.fields[FUEL], first.response[FUEL])


def test_the_host_refuses_an_inconsistent_set_up():
    grid, cmap, problem = matched()
    q0 = np.full(grid.shape, 100.0)
    with pytest.raises(KeyError, match="fill needs a value"):
        coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill={FUEL: 900.0})
    with pytest.raises(KeyError, match="no field"):
        coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                       tolerances={"fuel": 1.0})
    with pytest.raises(ValueError, match="the thermal problem"):
        coupled_steady(MockEigen(q0), MockChannels(mock_problem(3, problem.z_faces)), cmap,
                       fill=FILL)
    with pytest.raises(ValueError, match="relaxation"):
        coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL, relaxation=0.0)
    with pytest.raises(ValueError, match="shape"):
        coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                       x0=start_fields((2, 2)))
    silent = SimpleNamespace(set_input=lambda name, values: None, advance=lambda dt: None)
    with pytest.raises(TypeError, match="power_density"):
        coupled_steady(silent, MockChannels(problem), cmap, fill=FILL)
    thermal = MockChannels(problem)
    thermal.set_input("power", np.zeros(problem.shape))
    thermal.advance(1.0)
    thermal.start_transient()
    with pytest.raises(RuntimeError, match="steady mode"):
        coupled_steady(MockEigen(q0), thermal, cmap, fill=FILL)
    # a caller-supplied reader replaces the stepper's own
    halved = coupled_steady(MockEigen(q0), MockChannels(problem), cmap, fill=FILL,
                            power_density=lambda s: 0.5 * s.power_density())
    lam = -0.25
    assert np.max(np.abs(ratios(halved, FUEL) - 0.25)) <= 1e-9
    assert halved.power.sum() == pytest.approx(24 * VOLUME * 50.0 / (1.0 - lam), rel=1e-4)


# ---- transient, mock solvers -------------------------------------------------------------
GENERATION = 0.05                                    # s: the amplitude's time scale
INSERTED = 0.05                                      # reactivity step at t = 0
ALPHA = {FUEL: 3.0e-4, COOLANT: 2.0e-3, DENSITY: -4.0e-4}       # reactivity lost per unit
Q0 = 100.0                                           # W/cm^3 at amplitude 1
P0 = VOLUME * Q0                                     # W in each TH cell at amplitude 1
RISE0 = A_F * P0                                     # K: fuel above inlet at amplitude 1
HEAT_CAPACITY = MockChannels.heat_capacity


def reactivity_of_rise(rise):
    """The mock's reactivity when the fuel is ``rise`` above its initial
    temperature (coolant and density follow it algebraically)."""
    return INSERTED - (ALPHA[FUEL] + ALPHA[COOLANT] * A_C / A_F - ALPHA[DENSITY] * B / A_F) * rise


class MockKinetics(StateCheckpointMixin):
    """Transient neutronics: an amplitude ``n`` on a fixed power shape, with
    the reactivity a function of the mean cell fields, implicit Euler."""

    _STATE_KEYS = ("_t", "amplitude", "inputs")

    def __init__(self, cells_shape, reference, inserted=INSERTED, shape_q=None):
        self.xp = np
        self.shape_q = np.full(cells_shape, Q0) if shape_q is None else np.array(shape_q)
        self.reference = reference                   # field name -> initial mean value
        self.inserted = inserted
        self._t, self.amplitude = 0.0, 1.0
        self.inputs: dict = {}
        self.steps = 0

    @property
    def time(self):
        return self._t

    def set_input(self, name, values):
        self.inputs[name] = np.array(values, dtype=float)

    def reactivity(self):
        return self.inserted - sum(ALPHA[name] * (float(np.mean(self.inputs[name]))
                                                  - self.reference[name])
                                   for name in FEEDBACK_FIELDS)

    def advance(self, dt):
        self.amplitude = self.amplitude / (1.0 - dt * self.reactivity() / GENERATION)
        self._t += dt
        self.steps += 1
        return self.amplitude

    def power_density(self):
        return self.amplitude * self.shape_q


class AmplitudeNotRestored(MockKinetics):
    """Broken on purpose: the clock and the inputs return, the amplitude stays."""

    def restore_state(self, snapshot):
        self._t = snapshot["_t"]
        self.inputs = {k: v.copy() for k, v in snapshot["inputs"].items()}


class NothingRestored(MockKinetics):
    def restore_state(self, snapshot):
        pass


class TemperatureNotRestored(MockChannels):
    """Broken on purpose: everything returns but the solver state."""

    def restore_state(self, snapshot):
        state = self._state
        super().restore_state(snapshot)
        self._state = state


def transient_pair(kinetics=MockKinetics, channels=MockChannels):
    grid, cmap, problem = matched((2, 1, 3))
    thermal = channels(problem)
    thermal.set_input("power", np.full(problem.shape, P0))
    thermal.advance(1.0)
    thermal.start_transient()
    reference = {FUEL: T_IN + RISE0, COOLANT: T_IN + A_C * P0, DENSITY: RHO_IN - B * P0}
    for name in FEEDBACK_FIELDS:
        assert np.allclose(thermal.output(name), reference[name], rtol=1e-15)
    return kinetics(grid.shape, reference), thermal, cmap


def explicit_reference(n_windows, w, power="end", substeps=1, neutron_substeps=1):
    """The staggered recursion: amplitude with the window-start temperature
    (``neutron_substeps`` steps with the temperature held), then the
    temperature with the window's power (``substeps`` backward-Euler steps
    with the power held). Returns arrays of n and of the fuel rise."""
    n, rise, h = 1.0, 0.0, 1.0 / A_F
    out_n, out_rise = [], []
    for _ in range(n_windows):
        new = n
        for _ in range(neutron_substeps):
            new = new / (1.0 - w / neutron_substeps * reactivity_of_rise(rise) / GENERATION)
        p = P0 * new if power == "end" else 0.5 * (P0 * n + P0 * new)
        dt = w / substeps
        t = RISE0 + rise                              # above the inlet temperature
        for _ in range(substeps):
            t = (HEAT_CAPACITY * t / dt + p) / (HEAT_CAPACITY / dt + h)
        n, rise = new, t - RISE0
        out_n.append(n)
        out_rise.append(rise)
    return np.array(out_n), np.array(out_rise)


def implicit_reference(n_windows, w):
    """The monolithic backward-Euler step: amplitude and temperature at the
    window end solved together (a scalar root for the temperature)."""
    n, rise, h = 1.0, 0.0, 1.0 / A_F
    out_n, out_rise = [], []
    for _ in range(n_windows):
        def defect(r, n=n, rise=rise):
            new = n / (1.0 - w * reactivity_of_rise(r) / GENERATION)
            t = (HEAT_CAPACITY * (RISE0 + rise) / w + P0 * new) / (HEAT_CAPACITY / w + h)
            return t - RISE0 - r
        r = brentq(defect, rise - 50.0, rise + 400.0, xtol=1e-13, rtol=1e-15)
        n, rise = n / (1.0 - w * reactivity_of_rise(r) / GENERATION), r
        out_n.append(n)
        out_rise.append(rise)
    return np.array(out_n), np.array(out_rise)


def host_run(scheme, n_windows, w, kinetics=MockKinetics, channels=MockChannels, **kw):
    neutronics, thermal, cmap = transient_pair(kinetics, channels)
    result = coupled_transient(neutronics, thermal, cmap, fill=FILL, window=w,
                               n_windows=n_windows, scheme=scheme, tolerances=TIGHT, **kw)
    amplitude = result.total_power / (6 * P0)
    rise = result.peak_fuel_temperature - (T_IN + RISE0)
    return result, amplitude, rise, neutronics, thermal


@pytest.mark.parametrize("power, substeps, neutron_substeps",
                         [("end", 1, 1), ("mean", 1, 1), ("end", 4, 1), ("mean", 2, 3)])
def test_explicit_windows_are_the_staggered_recursion(power, substeps, neutron_substeps):
    w, n_windows = 0.1, 20
    result, amplitude, rise, neutronics, thermal = host_run(
        "explicit", n_windows, w, power=power,
        thermal_max_step=None if substeps == 1 else w / substeps,
        neutronics_max_step=None if neutron_substeps == 1 else w / neutron_substeps)
    ref_n, ref_rise = explicit_reference(n_windows, w, power, substeps, neutron_substeps)
    assert ref_n.max() > 1.4 and ref_rise[-1] > 50.0             # something happens
    assert np.max(np.abs(amplitude / ref_n - 1.0)) <= 1e-12
    assert np.max(np.abs(rise - ref_rise)) <= 1e-10
    assert np.allclose(result.times, w * np.arange(1, n_windows + 1), rtol=1e-12)
    assert np.all(result.iterations == 1) and result.converged
    assert neutronics.steps == n_windows * neutron_substeps
    assert neutronics.time == pytest.approx(n_windows * w)
    assert thermal.step_count == 1 + n_windows * substeps
    assert thermal.time == pytest.approx(1.0 + n_windows * w)
    # the record says which power the thermal step received
    received = np.array([win.thermal_power for win in result.windows]) / (6 * P0)
    start = np.concatenate([[1.0], ref_n[:-1]])
    expected = ref_n if power == "end" else 0.5 * (start + ref_n)
    assert np.max(np.abs(received / expected - 1.0)) <= 1e-12


def test_on_window_is_called_once_per_accepted_window_and_changes_nothing():
    w, n_windows = 0.1, 6
    seen = []

    class Watch(MockKinetics):
        def advance(self, dt, *a, **k):          # the windows already recorded at each advance
            seen.append(len(called))
            return super().advance(dt, *a, **k)

    called = []
    neutronics, thermal, cmap = transient_pair(Watch)
    with_cb = coupled_transient(neutronics, thermal, cmap, fill=FILL, window=w,
                                n_windows=n_windows, scheme="explicit", tolerances=TIGHT,
                                on_window=lambda win: called.append((win.time, win.iterations)))
    assert len(called) == n_windows
    assert [t for t, _ in called] == [pytest.approx(w * (i + 1)) for i in range(n_windows)]
    assert seen == list(range(n_windows))          # window i starts when i were reported
    plain, *_ = host_run("explicit", n_windows, w)
    assert np.array_equal(with_cb.total_power, plain.total_power)
    assert np.array_equal(with_cb.peak_fuel_temperature, plain.peak_fuel_temperature)
    assert np.array_equal(with_cb.times, plain.times)


def test_on_window_is_also_called_for_a_window_that_did_not_converge():
    seen = []
    neutronics, thermal, cmap = transient_pair()
    result = coupled_transient(
        neutronics, thermal, cmap, fill=FILL, window=0.1, n_windows=3, scheme="implicit",
        tolerances=TIGHT, max_iterations=1,
        on_window=lambda win: seen.append((win.time, win.converged, win.iterations)))
    assert not result.converged and len(result.windows) == 3
    assert [c for _, c, _ in seen] == [False, False, False]          # called, flagged
    assert [t for t, _, _ in seen] == [pytest.approx(0.1 * (i + 1)) for i in range(3)]
    assert all(n == 1 for _, _, n in seen)
    # the same windows given to the callback are the recorded ones
    assert [(w.time, w.converged) for w in result.windows] == [(t, c) for t, c, _ in seen]


def test_implicit_windows_are_the_monolithic_backward_euler_step():
    w, n_windows = 0.1, 20
    result, amplitude, rise, neutronics, thermal = host_run("implicit", n_windows, w)
    ref_n, ref_rise = implicit_reference(n_windows, w)
    assert result.converged
    assert np.max(np.abs(amplitude / ref_n - 1.0)) <= 1e-10
    assert np.max(np.abs(rise - ref_rise)) <= 1e-8
    assert np.all(result.iterations >= 3) and np.all(result.iterations <= 12)
    # every pass but the last was rolled back: the clocks moved one window at a time
    assert neutronics.time == pytest.approx(n_windows * w)
    assert neutronics.steps == result.iterations.sum()
    assert thermal.time == pytest.approx(1.0 + n_windows * w)
    assert thermal.step_count == 1 + n_windows
    # and it is not the explicit recursion
    explicit_n, _ = explicit_reference(n_windows, w)
    assert np.max(np.abs(amplitude / explicit_n - 1.0)) > 1e-2
    # Anderson and relaxation inside the window reach the same end state
    for kw in (dict(anderson_depth=4), dict(relaxation=0.8)):
        other, amplitude2, rise2, _, _ = host_run("implicit", n_windows, w, **kw)
        assert other.converged
        assert np.max(np.abs(amplitude2 / ref_n - 1.0)) <= 1e-10
        assert np.max(np.abs(rise2 - ref_rise)) <= 1e-8


def test_explicit_and_implicit_differ_at_first_order_in_the_window():
    t_end, gaps_n, gaps_t = 2.0, [], []
    for n_windows in (10, 20, 40, 80, 160):
        w = t_end / n_windows
        _, n_explicit, rise_explicit, _, _ = host_run("explicit", n_windows, w)
        _, n_implicit, rise_implicit, _, _ = host_run("implicit", n_windows, w)
        gaps_n.append(abs(n_explicit[-1] - n_implicit[-1]))
        gaps_t.append(abs(rise_explicit[-1] - rise_implicit[-1]))
    ratio_n = np.array(gaps_n[:-1]) / np.array(gaps_n[1:])
    ratio_t = np.array(gaps_t[:-1]) / np.array(gaps_t[1:])
    assert gaps_t[0] > 0.1                              # the lag is not small: kelvins
    # first order: halving the window halves the gap, the better the finer
    assert abs(ratio_n[-1] - 2.0) < 0.05 and abs(ratio_t[-1] - 2.0) < 0.05, (ratio_n, ratio_t)
    assert np.all(np.abs(ratio_n[1:] - 2.0) < 0.25) and np.all(np.abs(ratio_t[1:] - 2.0) < 0.25)
    assert abs(ratio_n[-1] - 2.0) < abs(ratio_n[0] - 2.0)


def implicit_gap(kinetics=MockKinetics, channels=MockChannels):
    w, n_windows = 0.1, 10
    _, amplitude, rise, _, _ = host_run("implicit", n_windows, w, kinetics, channels)
    ref_n, ref_rise = implicit_reference(n_windows, w)
    return float(np.max(np.abs(amplitude / ref_n - 1.0))), float(np.max(np.abs(rise - ref_rise)))


def test_a_broken_rollback_fails_the_implicit_test():
    """Negative controls. The check of the implicit test (host against the
    monolithic step) passes with rollbacks that work and fails when either
    solver's restore is broken."""
    gap_n, gap_t = implicit_gap()
    assert gap_n <= 1e-10 and gap_t <= 1e-8
    # the neutronics returns its clock but keeps its amplitude: every repeated
    # pass multiplies the amplitude once more
    gap_n, gap_t = implicit_gap(kinetics=AmplitudeNotRestored)
    assert gap_n > 0.05 and gap_t > 1.0, (gap_n, gap_t)
    # the thermal solver returns everything but its temperatures
    gap_n, gap_t = implicit_gap(channels=TemperatureNotRestored)
    assert gap_n > 1e-4 and gap_t > 0.1, (gap_n, gap_t)
    # a restore that does nothing leaves the clock at the window end: refused
    with pytest.raises(RuntimeError, match="not at the window start"):
        host_run("implicit", 3, 0.1, kinetics=NothingRestored)
    # the explicit scheme never rolls back: the broken solvers pass it unnoticed
    _, amplitude, _, _, _ = host_run("explicit", 10, 0.1, kinetics=AmplitudeNotRestored)
    assert np.max(np.abs(amplitude / explicit_reference(10, 0.1)[0] - 1.0)) <= 1e-12


def test_a_failed_window_leaves_both_solvers_at_its_start():
    w = 0.1
    ref_n, ref_rise = implicit_reference(6, w)
    limit = 6 * P0 * 0.5 * (ref_n[3] + ref_n[4])          # the fifth window exceeds it
    neutronics, thermal, cmap = transient_pair()
    thermal.fail_above = limit
    with pytest.raises(ThermalSolveError, match="above the limit"):
        coupled_transient(neutronics, thermal, cmap, fill=FILL, window=w, n_windows=6,
                          scheme="implicit", tolerances=TIGHT)
    # four windows were accepted; the fifth was rolled back on both sides
    assert neutronics.time == pytest.approx(4 * w)
    assert neutronics.amplitude == pytest.approx(ref_n[3], rel=1e-10)
    assert thermal.time == pytest.approx(1.0 + 4 * w)
    assert np.max(np.abs(thermal.output(FUEL) - (T_IN + RISE0 + ref_rise[3]))) <= 1e-8
    assert thermal.step_count == 1 + 4
    # and the march can go on from there
    thermal.fail_above = None
    rest = coupled_transient(neutronics, thermal, cmap, fill=FILL, window=w, n_windows=2,
                             scheme="implicit", tolerances=TIGHT)
    assert rest.total_power[-1] / (6 * P0) == pytest.approx(ref_n[5], rel=1e-10)
    assert rest.windows[0].t_start == pytest.approx(4 * w)


def test_the_transient_host_refuses_an_inconsistent_set_up():
    neutronics, thermal, cmap = transient_pair()
    common = dict(fill=FILL, window=0.1)
    with pytest.raises(ValueError, match="exactly one"):
        coupled_transient(neutronics, thermal, cmap, **common)
    with pytest.raises(ValueError, match="whole number of windows"):
        coupled_transient(neutronics, thermal, cmap, t_end=0.25, **common)
    with pytest.raises(ValueError, match="scheme"):
        coupled_transient(neutronics, thermal, cmap, n_windows=1, scheme="semi", **common)
    with pytest.raises(ValueError, match="power must be"):
        coupled_transient(neutronics, thermal, cmap, n_windows=1, power="start", **common)
    steady = MockChannels(thermal.problem)
    steady.set_input("power", np.full(thermal.problem.shape, P0))
    steady.advance(1.0)
    with pytest.raises(RuntimeError, match="start_transient"):
        coupled_transient(neutronics, steady, cmap, n_windows=1, **common)
    with pytest.raises(TypeError, match="Steppable"):
        coupled_transient(MockEigen(np.full(cmap.cell_shape, Q0)), thermal, cmap, n_windows=1,
                          power_density=lambda s: s.q0, **common)
    assert neutronics.time == 0.0 and thermal.step_count == 1          # nothing has moved
    result = coupled_transient(neutronics, thermal, cmap, t_end=0.3, **common)
    assert len(result.windows) == 3 and result.times[-1] == pytest.approx(0.3)
    assert result.scheme == "implicit" and result.power_rule == "end"
    # a window that cannot converge in the passes allowed is accepted and flagged
    neutronics, thermal, cmap = transient_pair()
    short = coupled_transient(neutronics, thermal, cmap, n_windows=2, max_iterations=2,
                              tolerances=TIGHT, **common)
    assert not short.converged and np.all(short.iterations == 2)
    assert "NOT every window converged" in repr(short)


# ---- part 2: GARNET's diffusion solver with a real thermal participant -------------------
TOTAL_POWER = 4 * 17.7e6                             # W: four assemblies
T_F0, T_C0, RHO0 = 900.0, 580.0, 710.0               # reference state of the cross sections
ENRICHMENT = np.array([[1.000, 0.985], [0.985, 0.970]])      # on nu Sigma_f of each assembly
REAL_BC = ("reflective", "reflective", "zero-flux")
ACCURATE = {"tol_k": 1e-12, "tol_source": 1e-11}     # eigenvalue solves, where it matters


def fuel_material(tf, tc, rho, factor, absorption=1.0):
    """Two-group constants of a PWR assembly (rounded textbook values) with a
    benchmark-style dependence on the three fields: Doppler on the fast
    absorption through sqrt(T_fuel), moderation and diffusion through the
    coolant density, thermal absorption and fission through its temperature.
    ``absorption`` scales the thermal absorption (the transient's event)."""
    from garnet.materials import Material
    r = rho / RHO0 - 1.0
    return Material(
        diffusion=[1.44 / (1.0 + 0.5 * r), 0.37 / (1.0 + 0.8 * r)],
        sigma_a=[0.0095 + 3.0e-5 * (math.sqrt(tf) - math.sqrt(T_F0)),
                 0.085 * absorption * (1.0 - 1.0e-4 * (tc - T_C0))],
        nu_sigma_f=[0.0062 * factor, 0.135 * factor * (1.0 - 2.0e-4 * (tc - T_C0))],
        sigma_s=[[0.0, 0.0177 * (1.0 + 0.9 * r)], [0.0, 0.0]], chi=[1.0, 0.0])


def reflector_material(rho):
    from garnet.materials import Material
    r = rho / RHO0
    return Material(diffusion=[1.3, 0.3 / r], sigma_a=[0.0005, 0.019 * r],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03 * r], [0.0, 0.0]],
                    chi=[1.0, 0.0])


def real_case():
    """Four assemblies (one radial cell and one channel each), 12 fuel cells
    and a reflector cell below and above; the TH mesh has 8 cells over the
    fuel, so every second of its faces lies in the middle of a neutronics
    cell."""
    from garnet.th import conformance as cf
    height, pitch = 367.3, 21.606                    # cm
    dz = height / 12
    grid = Grid(shape=(2, 2, 14), size=(2 * pitch, 2 * pitch, 14 * dz))
    one = cf.reference_problem(n_channels=1, n_cells=8)
    full = np.ones(4)
    problem = one.with_(n_rods=264.0 * full, flow_area=one.flow_area[0] * full,
                        hydraulic_diameter=one.hydraulic_diameter[0] * full,
                        mass_flow=82.12 * full, inlet_temperature=559.15 * full)
    cmap = ChannelMap.from_grid(grid, np.array([[0, 1], [2, 3]]), problem.z_faces, z_offset=dz)
    fill_density = np.full(grid.shape, 742.0)        # the bottom reflector: inlet water
    fill_density[:, :, -1] = 670.0                   # the top reflector: outlet water
    fill = {FUEL: 559.15, COOLANT: 559.15, DENSITY: fill_density}
    return grid, problem, cmap, fill


def real_materials(grid, inputs, absorption=1.0):
    """(materials, material_map) at the three fields on the cells: one
    material for each cell, reflectors in the first and the last layer."""
    nx, ny, nz = grid.shape
    tf, tc, rho = (inputs[name] for name in FEEDBACK_FIELDS)
    materials, material_map = [], np.empty(grid.shape, dtype=int)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                material_map[i, j, k] = len(materials)
                if k in (0, nz - 1):
                    materials.append(reflector_material(rho[i, j, k]))
                else:
                    materials.append(fuel_material(tf[i, j, k], tc[i, j, k], rho[i, j, k],
                                                   ENRICHMENT[i, j], absorption))
    return materials, material_map


def real_stepper(grid, eigen_kwargs=None):
    from garnet.solver import DiffusionEigenSolver
    from garnet.steady_steppers import EigenStepper

    def make_solver(materials, material_map):
        return DiffusionEigenSolver(grid, materials, material_map, bc=REAL_BC, device="cpu")

    return EigenStepper(lambda inputs: real_materials(grid, inputs), make_solver,
                        eigen_kwargs=eigen_kwargs, total_power=TOTAL_POWER,
                        cell_volume=grid.cell_volume)


def real_kinetics(grid, cells, window, drop=0.0):
    """GARNET's transient diffusion solver for the same four assemblies, as
    the transient host takes it: the stepper, initialized at the cell fields
    ``cells`` (its steady state at t = 0, made critical by its own k), and a
    reader of the power density in W/cm^3 (the fission-energy edit, scaled
    once at t = 0 to the total power). At t > 0 the thermal absorption of
    the fuel is lower by the fraction ``drop``."""
    from garnet import Kinetics
    from garnet.backend import asnumpy
    from garnet.diffusion_stepper import DiffusionTransientStepper
    from garnet.power import power_density
    from garnet.transient import TransientSolver
    held = {}

    def problem_at(t, inputs):               # the same objects while nothing changed
        key = (t > 0.0,) + tuple(inputs[name].tobytes() for name in FEEDBACK_FIELDS)
        if held.get("key") != key:
            held["key"] = key
            held["problem"] = real_materials(grid, inputs, 1.0 - drop if t > 0.0 else 1.0)
        return held["problem"]

    kinetics = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2])
    solver = TransientSolver(grid, None, kinetics, bc=REAL_BC, device="cpu")
    stepper = DiffusionTransientStepper(solver, tol_step=1e-8, step_solver="monolithic",
                                        steady_kwargs=ACCURATE)
    stepper.set_problem(problem_at, with_inputs=True)
    for name in FEEDBACK_FIELDS:
        stepper.set_input(name, cells[name])
    stepper.initialize(window)

    def edit():
        flux = np.array([asnumpy(group) for group in stepper.flux])
        return power_density(flux, *problem_at(stepper.time, stepper.inputs))

    scale = TOTAL_POWER / (edit().sum() * grid.cell_volume)
    return stepper, lambda _: scale * edit()


def rattle_engine():
    from garnet.th.adapters import rattle
    for engine in ("app", "python"):
        if rattle.available(engine)[0]:
            return engine
    pytest.skip("the Rattle thermal engine is not available: "
                + rattle.available("python")[1])


#: the thermal participants the real-case tests run with
SOLVERS = ("rattle", "internal")
_COUNTED = {}


def thermal_maker(solver):
    """``make(problem)``: a new participant of ``solver`` whose ``calls``
    counts its solver calls (the Rattle adapter counts its engine calls; the
    internal one is given a counter here). Skips without the Rattle engine."""
    if solver == "rattle":
        from garnet.th.adapters.rattle import RattleParticipant
        engine = rattle_engine()
        return lambda problem: RattleParticipant(problem, engine=engine)
    if "internal" not in _COUNTED:
        from garnet.th.adapters.internal import InternalParticipant

        class CountedInternal(InternalParticipant):
            calls = 0

            def _solve_steady(self, inputs):
                self.calls += 1
                return super()._solve_steady(inputs)

            def _step(self, state, inputs, dt):
                self.calls += 1
                return super()._step(state, inputs, dt)

        _COUNTED["internal"] = CountedInternal
    return _COUNTED["internal"]


def real_run(make, **kw):
    grid, problem, cmap, fill = real_case()
    neutronics, thermal = real_stepper(grid), make(problem)
    result = coupled_steady(neutronics, thermal, cmap, fill=fill, **kw)
    return result, neutronics, thermal, cmap, fill


@pytest.mark.parametrize("solver", SOLVERS)
def test_diffusion_with_a_th_solver_converges_to_an_evaluated_state(solver):
    make = thermal_maker(solver)
    result, neutronics, thermal, cmap, fill = real_run(make)
    print("\n", result, "\n k:", [f"{k:.6f}" for k in result.k_history],
          "\n fuel residual:", [f"{r:.2e}" for r in result.residual_history[FUEL]])
    assert result.converged and 4 <= result.iterations <= 30
    for name in FEEDBACK_FIELDS:
        assert result.residual[name] <= DEFAULT_TOLERANCES[name]
    # the mapped power is the requested total power: no fission outside the channels
    assert result.power.sum() == pytest.approx(TOTAL_POWER, rel=1e-12)
    for record in result.history:
        assert record.power == pytest.approx(TOTAL_POWER, rel=1e-12)
        assert abs(record.unmapped_power) <= 1e-9 * TOTAL_POWER
        assert abs(record.balance) <= thermal.balance_tolerance
        assert record.neutronics_seconds > 0.0 and record.thermal_seconds > 0.0
    assert abs(thermal.balance()) <= thermal.balance_tolerance
    carried = float(np.sum(thermal.inputs["mass_flow"] * thermal.output("outlet_enthalpy_rise")))
    assert carried == pytest.approx(TOTAL_POWER, rel=1e-12)
    # an evaluated state: k and flux are the stepper's last solve, made with the fields
    # of the result; a new stepper given those fields finds the same k
    assert result.k_eff == neutronics.k_eff and np.array_equal(result.flux, neutronics.flux)
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(neutronics.inputs[name],
                              cmap.to_cells(result.fields[name], fill[name]))
        assert np.array_equal(result.response[name], thermal.output(name))
    check = real_stepper(real_case()[0])
    for name in FEEDBACK_FIELDS:
        check.set_input(name, cmap.to_cells(result.fields[name], fill[name]))
    assert check.advance(1.0).k_eff == pytest.approx(result.k_eff, abs=1e-8)
    assert np.allclose(cmap.to_channels(check.power_density()), result.power, rtol=1e-6)
    # the feedback is not a detail: k falls by more than 1000 pcm from the zero-power
    # fields of the first iteration, and the fill values are where the reflectors are
    assert result.k_history[0] - result.k_eff > 0.010
    assert np.all(neutronics.inputs[DENSITY][:, :, 0] == 742.0)
    assert np.all(neutronics.inputs[DENSITY][:, :, -1] == 670.0)
    assert 800.0 < result.peak_fuel_temperature < 1200.0
    assert result.fields[COOLANT].max() < 610.0                  # liquid, 8 K below saturation


@pytest.mark.parametrize("solver", SOLVERS)
def test_diffusion_with_a_th_solver_same_state_from_two_starts_and_two_relaxations(solver):
    make = thermal_maker(solver)
    tight = {FUEL: 1e-5, COOLANT: 1e-6, DENSITY: 1e-5}
    shape = real_case()[1].shape
    hot = {FUEL: np.full(shape, 1300.0), COOLANT: np.full(shape, 600.0),
           DENSITY: np.full(shape, 680.0)}
    runs = {
        "plain": real_run(make, tolerances=tight)[0],
        "relaxed": real_run(make, tolerances=tight, relaxation=0.7)[0],
        "hot start": real_run(make, tolerances=tight, x0=hot)[0],
        "hot start, relaxed": real_run(make, tolerances=tight, x0=hot, relaxation=0.7)[0],
        "anderson": real_run(make, tolerances=tight, anderson_depth=5)[0],
    }
    base = runs["plain"]
    print()
    for label, run in runs.items():
        gaps = {name: float(np.max(np.abs(run.fields[name] - base.fields[name])))
                for name in FEEDBACK_FIELDS}
        print(f" {label:20s} {run.iterations:3d} iterations  k = {run.k_eff:.9f}  "
              f"gap to plain: " + "  ".join(f"{v:.2e}" for v in gaps.values()))
        assert run.converged, label
        # each run stops within tolerance / (1 - 0.33) of the fixed point (the contraction
        # is 0.33 or better: the next test), so two runs within 3 tolerances of each other
        for name in FEEDBACK_FIELDS:
            assert gaps[name] <= 3.0 * tight[name], (label, name, gaps[name])
        assert abs(run.k_eff - base.k_eff) < 2e-8, label
        assert run.power.sum() == pytest.approx(TOTAL_POWER, rel=1e-12)
        assert np.max(np.abs(run.power / base.power - 1.0)) < 1e-6
    assert runs["anderson"].iterations < runs["plain"].iterations


def real_map(neutronics, thermal, cmap, fill):
    """One pass of the iteration written without the host: the TH fields,
    stacked into one vector, in; the thermal solver's fields out."""
    shape = cmap.th_shape
    n = shape[0] * shape[1]

    def response(vector):
        for i, name in enumerate(FEEDBACK_FIELDS):
            field = vector[i * n:(i + 1) * n].reshape(shape)
            neutronics.set_input(name, cmap.to_cells(field, fill[name]))
        neutronics.advance(1.0)
        thermal.set_input("power", cmap.to_channels(neutronics.power_density()))
        thermal.advance(1.0)
        return np.concatenate([thermal.output(name).ravel() for name in FEEDBACK_FIELDS])

    return response


@pytest.mark.parametrize("solver", SOLVERS)
def test_diffusion_with_a_th_solver_contracts_as_the_linearized_map_says(solver):
    """The rate of the real iteration against the eigenvalues of the Jacobian
    of x -> G(x) at the fixed point, taken by finite differences from the two
    solvers without the host.

    The fields act only through the power of the 32 TH cells, whose sum is
    fixed: the Jacobian (96 x 96) has rank 31 at most. The plain iteration
    contracts by its spectral radius; that is a complex pair here, so the
    residual ratio swings with a period of 5.8 iterations and its geometric
    mean over two periods is the modulus. Under relaxation the zero
    eigenvalues become 1 - omega, larger than what the others become: the
    relaxed iteration contracts by 1 - omega.

    The eigenvalue solves are more accurate here than the stepper's default
    (tol_source 1e-11 for 1e-9). With the default the fuel residual follows
    these rates down to about 5e-7 K and then falls at the rate of the
    warm-started eigenvalue solve itself, 0.97 an iteration."""
    make = thermal_maker(solver)
    grid, problem, cmap, fill = real_case()
    never = {FUEL: 1e-30, COOLANT: 1e-30, DENSITY: 1e-30}

    def pair():
        return real_stepper(grid, ACCURATE), make(problem)

    def run(iterations, **kw):
        return coupled_steady(*pair(), cmap, fill=fill, tolerances=never,
                              max_iterations=iterations, **kw)

    plain = run(16)
    x = np.concatenate([plain.fields[name].ravel() for name in FEEDBACK_FIELDS])
    response = real_map(*pair(), cmap, fill)
    at_x = response(x)
    assert np.max(np.abs(at_x - x)) < 1e-4                      # x is the fixed point
    steps = np.repeat([2.0, 0.5, 0.5], problem.shape[0] * problem.shape[1])
    jacobian = np.empty((x.size, x.size))
    for j in range(x.size):
        moved = x.copy()
        moved[j] += steps[j]
        jacobian[:, j] = (response(moved) - at_x) / steps[j]
    eigenvalues = np.linalg.eigvals(jacobian)
    moduli = np.sort(np.abs(eigenvalues))[::-1]
    dominant = eigenvalues[np.argmax(np.abs(eigenvalues))]
    radius = float(abs(dominant))
    period = math.pi / (math.pi - abs(float(np.angle(dominant))))
    print(f"\n eigenvalue moduli: {np.round(moduli[:4], 5)} .. 31st {moduli[30]:.2e}, "
          f"32nd {moduli[31]:.2e}; dominant {dominant:.5f}, period {period:.2f} iterations")
    assert moduli[31] < 2e-4 < moduli[30]                       # rank 31
    assert abs(dominant.imag) > 0.1 and 5.0 < period < 7.0
    measured = float(np.exp(np.mean(np.log(ratios(plain, FUEL)[3:15]))))   # two periods
    print(f" plain: predicted {radius:.5f}, measured {measured:.5f}")
    assert measured == pytest.approx(radius, rel=0.02)
    for omega, iterations, window in ((0.7, 19, slice(10, 18)), (0.5, 28, slice(12, 27))):
        factors = np.abs(1.0 - omega + omega * eigenvalues)
        others = float(np.max(factors[np.abs(eigenvalues) > 2e-4]))
        measured = ratios(run(iterations, relaxation=omega), FUEL)[window]
        print(f" omega {omega}: 1 - omega = {1.0 - omega:.4f}, the other eigenvalues give "
              f"{others:.4f} at most, measured {measured.min():.4f} .. {measured.max():.4f}")
        assert others < 1.0 - omega
        assert float(np.max(factors)) == pytest.approx(1.0 - omega, rel=1e-3)
        assert np.all(np.abs(measured / (1.0 - omega) - 1.0) < 0.02)


def mock_amplitude_transient(make, scheme, n_windows, window, **kw):
    """A reactivity step of 0.01 on the mock amplitude, with the reference
    problem of the conformance tests (a full and a half assembly) solved by
    the participant ``make(problem)`` as the thermal side."""
    from garnet.th import conformance as cf
    problem = cf.reference_problem()
    area = 21.606 ** 2 * np.array([1.0, 0.5])                    # cm^2: the half assembly
    cmap = ChannelMap.extruded(np.array([0, 1]), area, 100.0 * problem.z_faces,
                               problem.z_faces)
    power = cf.reference_power(problem)
    shape_q = power / cmap.cell_volume                           # W/cm^3 at amplitude 1
    thermal = make(problem)
    thermal.set_input("power", cmap.to_channels(shape_q))
    thermal.advance(1.0)
    thermal.start_transient()
    reference = {name: float(np.mean(cmap.to_cells(thermal.output(name), 0.0)))
                 for name in FEEDBACK_FIELDS}
    neutronics = MockKinetics(cmap.cell_shape, reference, inserted=0.01, shape_q=shape_q)
    result = coupled_transient(neutronics, thermal, cmap, fill={n: 0.0 for n in FEEDBACK_FIELDS},
                               window=window, n_windows=n_windows, scheme=scheme, **kw)
    return result, neutronics, thermal, float(power.sum())


@pytest.mark.parametrize("solver", SOLVERS)
def test_transient_windows_with_a_th_participant(solver):
    """The transient host with a real thermal solver behind it: its rollback
    inside implicit windows, the first-order gap between the two schemes,
    and the end state's independence of how the window iteration is mixed."""
    make = thermal_maker(solver)
    tight = {FUEL: 1e-7, COOLANT: 1e-8, DENSITY: 1e-7}
    t_end = 4.0
    gaps_n, gaps_t, passes = [], [], []
    for n_windows in (8, 16, 32, 64):
        window = t_end / n_windows
        explicit, _, _, p0 = mock_amplitude_transient(make, "explicit", n_windows, window)
        implicit, neutronics, thermal, _ = mock_amplitude_transient(
            make, "implicit", n_windows, window, tolerances=tight)
        assert implicit.converged and np.all(implicit.iterations >= 2)
        assert np.all(explicit.iterations == 1)
        # accepted steps only on the clocks; every pass was an engine call
        assert thermal.step_count == 1 + n_windows
        assert thermal.calls == 1 + implicit.iterations.sum() == 1 + neutronics.steps
        assert thermal.time == pytest.approx(1.0 + t_end)
        assert neutronics.time == pytest.approx(t_end)
        gaps_n.append(abs(explicit.total_power[-1] - implicit.total_power[-1]) / p0)
        gaps_t.append(abs(explicit.peak_fuel_temperature[-1]
                          - implicit.peak_fuel_temperature[-1]))
        passes.append(int(implicit.iterations.max()))
    ratio_n = np.array(gaps_n[:-1]) / np.array(gaps_n[1:])
    ratio_t = np.array(gaps_t[:-1]) / np.array(gaps_t[1:])
    print("\n gaps in amplitude", gaps_n, ratio_n, "\n gaps in peak fuel temperature, K",
          gaps_t, ratio_t, "\n passes", passes,
          f"\n amplitude at {t_end} s: {implicit.total_power[-1] / p0:.6f}, peak fuel "
          f"{implicit.peak_fuel_temperature[-1]:.3f} K")
    assert implicit.total_power[-1] / p0 > 1.03                  # the power did rise
    assert gaps_n[0] > 1e-4
    # first order with a second-order remainder: the ratio of successive gaps rises
    # to 2 as the window is halved, and its distance from 2 halves each time
    # (measured: amplitude 1.77, 1.87, 1.94; peak fuel temperature 1.63, 1.78, 1.88)
    for ratio in (ratio_n, ratio_t):
        short = 2.0 - ratio
        assert 0.0 < short[-1] < 0.15, ratio
        assert np.all((short[1:] / short[:-1] > 0.4) & (short[1:] / short[:-1] < 0.7)), ratio
    # the accepted window is an evaluated state: the neutronics holds the fields its last
    # pass was made with, and they are the thermal solver's fields within the tolerance
    cells = {name: neutronics.inputs[name] for name in FEEDBACK_FIELDS}
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(implicit.fields[name], thermal.output(name))
        assert cells[name].shape == implicit.fields[name].shape      # matching meshes here
        assert 0.0 < np.max(np.abs(cells[name] - implicit.fields[name])) <= tight[name]
    # relaxation and Anderson inside the windows: the same end state
    for kw in (dict(relaxation=0.8), dict(anderson_depth=4)):
        other, _, _, _ = mock_amplitude_transient(make, "implicit", 64, t_end / 64,
                                                  tolerances=tight, **kw)
        assert other.converged
        assert other.total_power[-1] == pytest.approx(implicit.total_power[-1], rel=1e-8)
        assert np.max(np.abs(other.fields[FUEL] - implicit.fields[FUEL])) < 1e-5
    # the mean-of-start-and-end power: each thermal step received that mean
    mean, _, _, _ = mock_amplitude_transient(make, "explicit", 8, 0.5, power="mean")
    received = np.array([w.thermal_power for w in mean.windows])
    ends = mean.total_power
    starts = np.concatenate([[p0], ends[:-1]])
    assert np.allclose(received, 0.5 * (starts + ends), rtol=1e-13)


@pytest.mark.parametrize("solver", SOLVERS)
def test_transient_with_garnets_diffusion_kinetics_and_a_th_solver(solver):
    """Real solvers on both sides of the transient host: GARNET's transient
    diffusion solver (backward Euler, two delayed families) and a thermal
    participant, from their coupled steady state.

    Without an event nothing may move (the null transient). With the thermal
    absorption of the fuel lowered by 0.3 % at t > 0 the power rises by a
    quarter in 1 s against the feedback; the explicit and the implicit windows
    then differ at first order in the window."""
    make = thermal_maker(solver)
    grid, problem, cmap, fill = real_case()
    steady = coupled_steady(real_stepper(grid, ACCURATE), make(problem), cmap, fill=fill,
                            tolerances={FUEL: 1e-6, COOLANT: 1e-7, DENSITY: 1e-6})
    assert steady.converged
    cells = {name: cmap.to_cells(steady.fields[name], fill[name]) for name in FEEDBACK_FIELDS}

    def run(scheme, n_windows, t_end, drop, **kw):
        thermal = make(problem)
        thermal.set_input("power", steady.power)
        thermal.advance(1.0)
        thermal.start_transient()
        neutronics, read = real_kinetics(grid, cells, t_end / n_windows, drop)
        result = coupled_transient(neutronics, thermal, cmap, fill=fill,
                                   window=t_end / n_windows, n_windows=n_windows,
                                   scheme=scheme, power_density=read, **kw)
        return result, neutronics, thermal

    # the null transient: the steady state is held
    for scheme in ("explicit", "implicit"):
        hold, neutronics, thermal = run(scheme, 4, 0.2, 0.0)
        drift = {name: float(np.max(np.abs(hold.fields[name] - steady.response[name])))
                 for name in FEEDBACK_FIELDS}
        power = float(np.max(np.abs(hold.total_power / TOTAL_POWER - 1.0)))
        print(f"\n null transient, {scheme}: power within {power:.1e}, fields within "
              + ", ".join(f"{v:.1e}" for v in drift.values()))
        assert power < 1e-8
        assert all(drift[name] < 1e-6 for name in FEEDBACK_FIELDS)
        assert neutronics.time == pytest.approx(0.2) and thermal.time == pytest.approx(1.2)
        assert neutronics.power == pytest.approx(1.0, abs=1e-8)
        assert hold.converged and np.all(hold.iterations == 1)
    # the event
    tolerances = {FUEL: 1e-4, COOLANT: 1e-5, DENSITY: 1e-4}
    gaps = []
    for n_windows in (8, 16, 32):
        explicit, _, _ = run("explicit", n_windows, 1.0, 3e-3)
        implicit, neutronics, thermal = run("implicit", n_windows, 1.0, 3e-3,
                                            tolerances=tolerances)
        assert implicit.converged and np.all(implicit.iterations >= 2)
        assert thermal.step_count == 1 + n_windows and neutronics.step_count == n_windows
        # the stepper's own amplitude is the mapped power of the host
        assert implicit.total_power[-1] / TOTAL_POWER == pytest.approx(neutronics.power,
                                                                        rel=1e-6)
        assert abs(thermal.balance()) > 1e-3                     # not a steady state
        # the largest gap in the power at the eight times all three runs share, and the
        # gap in the peak fuel temperature at the end
        every = n_windows // 8
        power = (explicit.total_power - implicit.total_power)[every - 1::every] / TOTAL_POWER
        gaps.append((float(np.max(np.abs(power))),
                     abs(explicit.peak_fuel_temperature[-1]
                         - implicit.peak_fuel_temperature[-1])))
        print(f" {n_windows:2d} windows: P/P0 at 1 s explicit "
              f"{explicit.total_power[-1] / TOTAL_POWER:.6f}, implicit "
              f"{implicit.total_power[-1] / TOTAL_POWER:.6f} "
              f"({int(implicit.iterations.max())} passes at most); peak fuel "
              f"{implicit.peak_fuel_temperature[-1]:.3f} K; gaps {gaps[-1][0]:.4e}, "
              f"{gaps[-1][1]:.3f} K")
    gaps = np.array(gaps)
    halving = gaps[:-1] / gaps[1:]
    print(" ratios of the gaps (power, peak fuel temperature):", np.round(halving, 3).tolist())
    assert implicit.total_power[-1] > 1.2 * TOTAL_POWER
    assert implicit.peak_fuel_temperature[-1] > 1020.0
    assert gaps[0, 0] > 0.05 and gaps[0, 1] > 2.0                # the schemes do differ
    assert np.all(np.abs(halving - 2.0) < 0.1), halving
