"""The two hooks of the thermal-hydraulic host (garnet.th.driver;
docs/th_coupling.md, section 5): ``apply_feedback`` and ``monitor``.

* ``apply_feedback(neutronics, fields, channel_map, fill)`` hands each of the
  three TH fields to the stepper as the cell field ``channel_map.to_cells(
  field, fill)``, under its own name, and nothing else; both hosts use it for
  their own mapping step (a replaced ``apply_feedback`` is what the hosts
  call).
* ``monitor(neutronics, thermal) -> dict`` is called once after each steady
  iteration and once after each accepted transient window (not after each
  pass of an implicit window), with the solvers in the state of that
  iteration or window; its dict is stored in ``SteadyIteration.monitor`` and
  ``CoupledWindow.monitor``. Without a monitor the field is an empty dict and
  the results are bit for bit those with a monitor.

Small mocks: a cell-local power with fuel-temperature feedback and a thermal
participant ``T = Tin + a P`` (steady) or ``C dT/dt = P - (T - Tin) / a``
(transient, backward Euler), one neutronics cell for each TH cell.
"""

import numpy as np
import pytest

import garnet.th
import garnet.th.driver as driver
from garnet.grid import Grid
from garnet.rollback import StateCheckpointMixin
from garnet.th import ChannelMap, apply_feedback, coupled_steady, coupled_transient
from garnet.th.participant import FEEDBACK_FIELDS, ThermalParticipant
from garnet.th.problem import Rod, Solid, ThermalProblem

FUEL, COOLANT, DENSITY = FEEDBACK_FIELDS
T_IN, RHO_IN = 560.0, 740.0
A_F = 2.0e-3                     # K/W
GAMMA = 5.0e-4                   # 1/K: power lost per kelvin of fuel
Q0 = 100.0                       # W/cm^3
FILL = {FUEL: 555.0, COOLANT: 550.0, DENSITY: 760.0}


class Channels(ThermalParticipant):
    name = "mock"
    heat_capacity = 1000.0       # J/K of a cell

    def _outputs_of(self, t, inputs):
        rise = t - inputs["inlet_temperature"][:, None]
        return {FUEL: t, COOLANT: inputs["inlet_temperature"][:, None] + 0.05 * rise,
                DENSITY: RHO_IN - 0.25 * rise,
                "outlet_enthalpy_rise": (rise / A_F).sum(axis=1) / inputs["mass_flow"]}

    def _solve_steady(self, inputs):
        t = inputs["inlet_temperature"][:, None] + A_F * inputs["power"]
        return {"t": t}, self._outputs_of(t, inputs)

    def _step(self, state, inputs, dt):
        c, h = self.heat_capacity, 1.0 / A_F
        t = (c * state["t"] / dt + inputs["power"]
             + h * inputs["inlet_temperature"][:, None]) / (c / dt + h)
        return {"t": t}, self._outputs_of(t, inputs)


class Eigen:
    """Steady neutronics: q = q0 (1 - gamma (Tf - Tin)) in each cell."""

    def __init__(self, shape):
        self.shape, self.inputs, self.solves = shape, {}, 0

    def set_input(self, name, values):
        self.inputs[name] = np.array(values, dtype=float)

    def advance(self, dt):
        self._q = Q0 * (1.0 - GAMMA * (self.inputs[FUEL] - T_IN))
        self.k_eff = 1.0 - 1e-5 * float(np.mean(self.inputs[FUEL] - T_IN))
        self.solves += 1
        return None

    def power_density(self):
        return self._q


class Kinetics(StateCheckpointMixin):
    """Transient neutronics: an amplitude with fuel-temperature reactivity."""

    _STATE_KEYS = ("_t", "amplitude", "inputs")

    def __init__(self, shape, t_ref):
        self.xp, self.shape, self.t_ref = np, shape, t_ref
        self._t, self.amplitude, self.inputs, self.steps = 0.0, 1.0, {}, 0

    @property
    def time(self):
        return self._t

    def set_input(self, name, values):
        self.inputs[name] = np.array(values, dtype=float)

    def advance(self, dt):
        rho = 0.05 - 3.0e-4 * (float(np.mean(self.inputs[FUEL])) - self.t_ref)
        self.amplitude = self.amplitude / (1.0 - dt * rho / 0.05)
        self._t += dt
        self.steps += 1

    def power_density(self):
        return np.full(self.shape, self.amplitude * Q0)


def mock_case(shape=(2, 2, 4)):
    nx, ny, nz = shape
    grid = Grid(shape=shape, size=(10.0 * nx, 10.0 * ny, 20.0 * nz))
    z_faces = 0.2 * np.arange(nz + 1)
    channel = np.arange(nx * ny).reshape(nx, ny)
    channel[-1, -1] = -1                                  # one column without a channel
    cmap = ChannelMap.from_grid(grid, channel, z_faces)
    rod = Rod(fuel_radius=4.1e-3, gap_width=7e-5, clad_thickness=5.7e-4,
              fuel=Solid(3.0, 3.0e6), clad=Solid(16.0, 2.0e6), gap_conductance=1.0e4)
    n = nx * ny - 1
    full = np.ones(n)
    problem = ThermalProblem(z_faces=z_faces, n_rods=264.0 * full, flow_area=0.0235 * full,
                             hydraulic_diameter=0.0119 * full, mass_flow=82.0 * full,
                             inlet_temperature=T_IN * full, pressure=15.5e6, rod=rod)
    return grid, cmap, problem


class Recorder:
    """A neutronics stand-in that keeps every set_input call."""

    def __init__(self):
        self.calls = []

    def set_input(self, name, values):
        self.calls.append((name, np.array(values)))


def test_apply_feedback_sets_the_three_mapped_fields_and_nothing_else():
    grid, cmap, problem = mock_case()
    rng = np.random.default_rng(3)
    fields = {FUEL: 600.0 + 300.0 * rng.random(problem.shape),
              COOLANT: 560.0 + 30.0 * rng.random(problem.shape),
              DENSITY: 700.0 + 40.0 * rng.random(problem.shape)}
    fill = dict(FILL, **{COOLANT: np.nan})
    rec = Recorder()
    assert apply_feedback(rec, fields, cmap, fill) is None
    assert [name for name, _ in rec.calls] == list(FEEDBACK_FIELDS)
    for name, values in rec.calls:
        expected = cmap.to_cells(fields[name], fill[name])
        assert values.shape == grid.shape
        assert np.array_equal(values, expected, equal_nan=True)
    # the cells without a channel hold the fill values (nan included)
    assert np.all(rec.calls[0][1][-1, -1] == FILL[FUEL])
    assert np.all(np.isnan(rec.calls[1][1][-1, -1]))
    # mapped cells receive their TH cell bit for bit (one TH cell per neutronics cell)
    assert rec.calls[0][1][0, 0, 2] == fields[FUEL][0, 2]
    assert garnet.th.apply_feedback is driver.apply_feedback


def test_apply_feedback_needs_every_field():
    _, cmap, problem = mock_case()
    fields = {FUEL: np.full(problem.shape, 600.0), COOLANT: np.full(problem.shape, 570.0)}
    with pytest.raises(KeyError):
        apply_feedback(Recorder(), fields, cmap, FILL)


def test_both_hosts_map_through_apply_feedback(monkeypatch):
    grid, cmap, problem = mock_case()
    seen = []
    original = driver.apply_feedback

    def counted(neutronics, fields, channel_map, fill):
        seen.append(type(neutronics).__name__)
        return original(neutronics, fields, channel_map, fill)

    monkeypatch.setattr(driver, "apply_feedback", counted)
    steady = coupled_steady(Eigen(grid.shape), Channels(problem), cmap, fill=FILL)
    assert seen == ["Eigen"] * steady.iterations
    seen.clear()
    kin, thermal = transient_pair(grid, cmap, problem)
    result = coupled_transient(kin, thermal, cmap, fill=FILL, window=0.01, n_windows=3,
                               scheme="implicit")
    assert len(seen) == int(result.iterations.sum()) and len(seen) > 3


def test_steady_monitor_is_called_once_per_iteration_and_stored():
    grid, cmap, problem = mock_case()
    calls = []

    def monitor(neutronics, thermal):
        calls.append((neutronics.solves, thermal.step_count))
        return {"solves": neutronics.solves,
                "peak": float(np.max(thermal.output(FUEL)))}

    neutronics, thermal = Eigen(grid.shape), Channels(problem)
    result = coupled_steady(neutronics, thermal, cmap, fill=FILL, monitor=monitor)
    assert result.converged and result.iterations > 3
    assert len(calls) == result.iterations
    for n, h in enumerate(result.history, start=1):
        # called after the iteration: the neutronics has made n solves, and the
        # thermal solver n + 1 (the zero-power start is one more)
        assert h.monitor["solves"] == n
        assert calls[n - 1] == (n, n + 1)
    assert result.history[-1].monitor["peak"] == float(np.max(result.response[FUEL]))


def test_without_a_monitor_nothing_changes():
    grid, cmap, problem = mock_case()
    plain = coupled_steady(Eigen(grid.shape), Channels(problem), cmap, fill=FILL)
    watched = coupled_steady(Eigen(grid.shape), Channels(problem), cmap, fill=FILL,
                             monitor=lambda n, t: {"x": 1.0})
    assert all(h.monitor == {} for h in plain.history)
    assert all(h.monitor == {"x": 1.0} for h in watched.history)
    assert plain.iterations == watched.iterations
    for name in FEEDBACK_FIELDS:
        assert np.array_equal(plain.fields[name], watched.fields[name])
    assert np.array_equal(plain.power, watched.power)
    assert plain.k_eff == watched.k_eff


def transient_pair(grid, cmap, problem):
    thermal = Channels(problem)
    thermal.set_input("power", cmap.to_channels(np.full(grid.shape, Q0)))
    thermal.advance(1.0)
    thermal.start_transient(time=0.0)
    t_ref = float(np.mean(cmap.to_cells(thermal.output(FUEL), FILL[FUEL])))
    return Kinetics(grid.shape, t_ref), thermal


@pytest.mark.parametrize("scheme", ["implicit", "explicit"])
def test_transient_monitor_is_called_once_per_accepted_window(scheme):
    grid, cmap, problem = mock_case()
    kin, thermal = transient_pair(grid, cmap, problem)
    calls = []

    def monitor(neutronics, thermal):
        calls.append(neutronics.time)
        return {"amplitude": neutronics.amplitude, "time": thermal.time}

    result = coupled_transient(kin, thermal, cmap, fill=FILL, window=0.01, n_windows=4,
                               scheme=scheme, monitor=monitor)
    if scheme == "implicit":
        assert int(result.iterations.max()) > 1          # passes are not windows
    assert len(calls) == 4
    for w, t in zip(result.windows, calls):
        # after acceptance: both clocks at the window end, the accepted amplitude
        assert t == pytest.approx(w.time, abs=1e-15)
        assert w.monitor["time"] == pytest.approx(w.time, abs=1e-15)
        assert w.monitor["amplitude"] * Q0 * float(cmap.mapped_volume.sum()) == \
            pytest.approx(w.power, rel=1e-12)

    kin2, thermal2 = transient_pair(grid, cmap, problem)
    plain = coupled_transient(kin2, thermal2, cmap, fill=FILL, window=0.01, n_windows=4,
                              scheme=scheme)
    assert all(w.monitor == {} for w in plain.windows)
    assert np.array_equal(plain.total_power, result.total_power)
    assert np.array_equal(plain.iterations, result.iterations)
