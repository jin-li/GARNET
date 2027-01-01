"""The Rattle thermal engine behind the participant contract
(garnet.th.adapters.rattle) through the conformance tests
(garnet.th.conformance; docs/th_coupling.md, section 7).

* Every conformance test passes with both engines, the proved executable and
  the Python reference, against the allowed values the adapter states, and
  the two engines give the same output bytes in steady state, in transient
  steps and in sub-stepped ones.
* The suite can fail: eighteen defects planted in copies of the adapter
  (a sign, an aliased state, swapped or reversed outputs, an ignored input,
  a wrong weight, a wrong correlation, a transient without memory, a
  checkpoint that is a handle, a transient step that hands one channel's
  state to another or feels another channel's power, ...) are each caught
  by the row named with the defect.
* The adapter's own numerics: the conductivity-integral tables against
  closed-form integrals; the fuel centre against the solution of the
  conductivity-integral balance, with the problem's law and with the smooth
  law that was tabulated, at three table sizes; sub-steps of ``max_step``
  are engine steps; first order in time; a state outside the tables is
  refused and leaves the participant where it was.

Skipped without the engine (the environment variable RATTLE_TH_KERNEL); the
import test at the top needs nothing.

Measured 2026-12-25 (vv/verification/th-coupling/core.md). Conformance, the
same from both engines: zero power 1.1e-13 K, balance 2.2e-15, causality,
independence, rollback and bytes 0 (bit-equal), rod 3.8e-15, film 6.2e-7,
average 5.000e-3 (= 1 / (2 * 10^2)), conductivity integral 1.1e-5, fixed
point 9.1e-13 K and its independence row 0 (bit-equal), relaxation 3.0e-12
K, water 3.1e-5 K (the transient rows from the start state of
cf.transient_start). Fuel centre against
the closed form in the conductivity integral 1.6e-3 K (second order in the
knot spacing of the table). Error of a 2 s transient with engine steps of
0.5 to 1/32 s: 1.52, 0.77, 0.39, 0.19, 0.096 K (ratios 1.97, 1.99, 2.01,
2.01).
"""

import math
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate, optimize

from garnet.th import conformance as cf
from garnet.th.adapters import rattle
from garnet.th.adapters.rattle import (RattleParticipant, RattleUnavailable,
                                       conductivity_integral, solid_tables)
from garnet.th.participant import ThermalSolveError
from garnet.th.problem import Solid, Table


def need(engine):
    ok, why = rattle.available(engine)
    if not ok:
        pytest.skip(f"the Rattle engine ({engine}) is not available: {why}")


def any_engine():
    for engine in ("app", "python"):
        if rattle.available(engine)[0]:
            return engine
    pytest.skip("the Rattle engine is not available: " + rattle.available("python")[1])


# ---- needs no engine ---------------------------------------------------------------------
def test_modules_import_without_the_optional_packages():
    """Importing the coupling modules imports neither iapws nor the engine's
    Python layer: both are looked for when a participant is built."""
    code = ("import sys\n"
            "import garnet.th, garnet.th.mapping, garnet.th.driver, garnet.th.conformance\n"
            "import garnet.th.adapters, garnet.th.adapters.rattle\n"
            "bad = sorted(set(sys.modules) & {'iapws', 'rth', 'engine', 'frontend'})\n"
            "assert not bad, bad\n")
    env = dict(os.environ, RATTLE_TH_KERNEL="")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr


def test_a_missing_engine_is_said_not_replaced(tmp_path, monkeypatch):
    monkeypatch.delenv(rattle.KERNEL_VARIABLE, raising=False)
    with pytest.raises(RattleUnavailable, match="not configured"):
        rattle.find_kernel()
    with pytest.raises(RattleUnavailable, match="not the engine's kernel folder"):
        RattleParticipant(cf.reference_problem(), kernel=str(tmp_path))
    ok, why = rattle.available("app", kernel=str(tmp_path))
    assert not ok and "kernel folder" in why
    with pytest.raises(ValueError, match="engine must be one of"):
        rattle.available("fortran")
    # a kernel folder is there, the package its front end needs is not: said before
    # anything of the folder is imported
    folder = tmp_path / "kernel"
    for part in ("rth/__init__.py", "twin/engine.py", "twin/frontend.py"):
        (folder / part).parent.mkdir(parents=True, exist_ok=True)
        (folder / part).write_text("")
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *args: None)
    ok, why = rattle.available("python", kernel=str(folder))
    assert not ok and "iapws" in why
    assert str(folder) not in sys.path


def test_conductivity_integral_tables_against_closed_forms():
    knots = np.linspace(250.0, 3100.0, 1025)
    # a constant: I = k (T - T0), and a two-point table
    assert np.allclose(conductivity_integral(3.0, knots), 3.0 * (knots - 250.0), rtol=1e-15)
    (tk, ik), (tc, rc) = solid_tables(Solid(3.0, 3.3e6), (250.0, 3100.0), 1025)
    assert tk == tc == [250.0, 3100.0] and ik == [0.0, 3.0 * 2850.0] and rc == [3.3e6, 3.3e6]
    # a law that is linear in T is its own piecewise-linear table: the integral is exact
    law = Table(np.array([250.0, 3100.0]), np.array([2.0, 7.7]))
    slope = (7.7 - 2.0) / 2850.0
    exact = 2.0 * (knots - 250.0) + 0.5 * slope * (knots - 250.0) ** 2
    assert np.max(np.abs(conductivity_integral(law, knots) / np.maximum(exact, 1e-300) - 1.0)[1:]) \
        < 1e-14
    # kinks between the knots, and a law that ends inside the table (held constant outside)
    law = Table(np.array([400.0, 401.3, 777.7, 1500.0]), np.array([5.0, 9.0, 2.0, 4.0]))

    def k(t):
        return float(np.interp(t, law.x, law.y))

    def reference(t):
        points = [x for x in law.x if 250.0 < x < t]
        return integrate.quad(k, 250.0, t, points=points, epsabs=0.0, epsrel=1e-13)[0]

    at_knots = conductivity_integral(law, knots)
    assert np.all(np.diff(at_knots) > 0.0)
    # exact at every knot, whatever lies between two of them
    for j in (1, 54, 55, 100, 190, 513, 1024):
        assert at_knots[j] == pytest.approx(reference(knots[j]), rel=1e-12)
    # between two knots the table is a chord: within max |dk/dT| dT^2 / 8 of the law's
    # integral, 3.0 W/m for this law, whose steepest piece (4 W/(m K) in 1.3 K) is
    # narrower than the knot spacing of 2.78 K; and as good as exact where the law is flat
    bound = (4.0 / 1.3) * (2850.0 / 1024.0) ** 2 / 8.0
    worst = max(abs(np.interp(t, knots, at_knots) - reference(t))
                for t in (251.0, 400.5, 401.0, 600.0, 777.7, 1499.0))
    assert 0.1 < worst < bound, (worst, bound)
    assert abs(np.interp(2900.0, knots, at_knots) - reference(2900.0)) < 1e-9
    # the independent form of the conformance suite agrees at the knots
    assert np.allclose(cf.law_integral(law, knots) - cf.law_integral(law, 250.0), at_knots,
                       rtol=1e-12, atol=1e-9)


# ---- conformance, both engines -----------------------------------------------------------
EXPECTED_ROWS = [
    "shapes", "zero power", "balance", "causality", "independence",
    "rod: pellet, gap, cladding", "rod: film", "rod: average", "rod: conductivity integral",
    "fixed point", "fixed point: independence", "relaxation: inertia", "relaxation",
    "rollback", "bytes",
    "water: coolant temperature", "water: coolant density", "water: outlet enthalpy rise",
]


def have_water():
    try:
        import garnet.th.water  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.parametrize("engine", ["app", "python"])
def test_every_conformance_test_passes(engine):
    need(engine)
    rows = cf.run_all(lambda problem: RattleParticipant(problem, engine=engine))
    print("\n" + cf.format_table(rows))
    assert [row.test for row in rows] == EXPECTED_ROWS
    assert not cf.failed(rows), cf.format_table(cf.failed(rows), detail=True)
    judged = {row.test for row in rows if row.passed is True}
    if have_water():
        assert judged == set(EXPECTED_ROWS)          # nothing skipped, nothing only measured
    else:
        assert judged == {name for name in EXPECTED_ROWS if not name.startswith("water")}
    # the allowed values are the adapter's, not the contract's defaults where it is tighter
    allowed = {row.test: row.allowed for row in rows}
    assert allowed["balance"] == RattleParticipant.balance_tolerance == 1e-13
    assert allowed["rod: pellet, gap, cladding"] == 1e-11
    assert allowed["rollback"] == allowed["bytes"] == allowed["causality"] == 0.0
    assert allowed["fixed point: independence"] == allowed["independence"] == 0.0
    # and the measured values are those the adapter's comments state (their order)
    measured = {row.test: row.measured for row in rows}
    assert measured["zero power"] < 1e-12 and measured["balance"] < 1e-14
    assert measured["rod: pellet, gap, cladding"] < 1e-13
    assert measured["rod: average"] == pytest.approx(5.0e-3, rel=1e-9)
    assert measured["fixed point"] < 1e-11 and measured["relaxation"] < 1e-10
    assert 1e-4 < measured["relaxation: inertia"] < 1e-2
    if have_water():
        assert 1e-7 < measured["rod: film"] < 2e-6
        assert measured["water: coolant temperature"] < 1e-4


def test_without_the_water_module_the_water_rows_are_not_checked(monkeypatch):
    """garnet.th.water is another part of the feature: the suite must run
    without it, and say what it then did not check."""
    engine = any_engine()
    monkeypatch.setitem(sys.modules, "garnet.th.water", None)      # its import now fails
    rows = cf.run_all(lambda problem: RattleParticipant(problem, engine=engine))
    by_name = {row.test: row for row in rows}
    assert list(by_name) == EXPECTED_ROWS and not cf.failed(rows)
    for name, row in by_name.items():
        if name.startswith("water"):
            assert row.passed is None and math.isnan(row.measured)
        else:
            assert row.passed is True
    assert cf.format_table(rows).count("not checked") == 3
    # the film is then compared with the adapter's own coefficient: round-off
    assert by_name["rod: film"].measured < 1e-12
    assert [row.passed for row in cf.check_water(
        lambda problem: RattleParticipant(problem, engine=engine))] == [None, None, None]


@pytest.mark.parametrize("engine", ["app", "python"])
def test_each_test_is_a_function_that_returns_its_rows(engine):
    need(engine)

    def make(problem):
        return RattleParticipant(problem, engine=engine)
    assert [row.test for row in cf.check_zero_power(make)] == ["zero power"]
    assert [row.test for row in cf.check_balance(make)] == ["balance"]
    assert len(cf.check_rod(make, variable_problem=False)) == 3
    assert [row.passed for row in cf.check_rollback(make)] == [True]
    # other meshes, rings and channel counts
    problem = cf.reference_problem(n_channels=3, n_cells=7, fuel_rings=6, clad_rings=3)
    constant = cf.reference_problem(constant_solids=True, n_channels=3, n_cells=7,
                                    fuel_rings=6, clad_rings=3)
    rows = cf.run_all(make, problem=problem, constant_problem=constant)
    assert not cf.failed(rows), cf.format_table(cf.failed(rows), detail=True)
    average = [row for row in rows if row.test == "rod: average"][0]
    assert average.measured == pytest.approx(0.5 / 6 ** 2, rel=1e-9)


def test_the_relaxation_steps_and_their_width_are_arguments():
    """40 steps of 5 s by default; fewer and wider through check_relaxation
    and run_all (for solvers of which a step is a process of seconds)."""
    engine = any_engine()
    built = []

    def make(problem):
        built.append(RattleParticipant(problem, engine=engine))
        return built[-1]

    def transient_steps():
        return sum(p.step_count - 1 for p in built if p.mode == "transient")   # less the steady

    rows = cf.check_relaxation(make)
    assert transient_steps() == 41 and "40 steps of 5 s" in rows[1].detail
    built.clear()
    rows = cf.check_relaxation(make, steps=20, dt=20.0)
    assert transient_steps() == 21 and "20 steps of 20 s" in rows[1].detail
    built.clear()
    rows = cf.run_all(make, skip=[name for name, _ in cf.TESTS if name != "relaxation"],
                      options={"relaxation": dict(steps=20, dt=20.0)})
    assert transient_steps() == 21 and not cf.failed(rows)
    assert [row.test for row in rows] == ["relaxation: inertia", "relaxation"]


def test_the_transient_rows_start_from_channels_that_differ():
    """cf.transient_start: no two channels alike, none symmetric about
    mid-height; with the reference power both channels have bit-equal rod
    states (the half assembly has the same power per rod and mass flux)."""
    engine = any_engine()
    problem = cf.reference_problem(n_channels=3)
    power, inlet = cf.transient_start(problem)
    per_rod = power.sum(axis=1) / problem.n_rods
    assert np.all(np.diff(per_rod) < 0.0) and np.all(np.diff(inlet) < 0.0)
    assert np.allclose(power.sum(axis=1), cf.reference_power(problem).sum(axis=1)
                       * np.array([1.0, 0.8, 0.6]), rtol=1e-14)
    assert power[0, 0] > 1.2 * power[0, -1]               # towards the inlet
    states = []
    for start in (cf.transient_start(problem),
                  (cf.reference_power(problem), problem.inlet_temperature)):
        p = RattleParticipant(problem, engine=engine)
        p.set_input("power", start[0])
        p.set_input("inlet_temperature", start[1])
        p.advance(1.0)
        states.append(p.save_state()["_state"])
    distinct, alike = states
    for key in ("hf", "thf", "thc"):
        assert np.array_equal(alike[key][1], alike[key][2])
        assert np.min(np.abs(distinct[key][1] - distinct[key][2])) > 0.0
        assert np.max(np.abs(distinct[key][0] - distinct[key][0, ::-1])) > 1.0  # upside down


def run_sequence(engine, problem, max_step=None):
    """Steady state, three transient steps with changing inputs; the output
    bytes of every engine call and the outputs after it."""
    participant = RattleParticipant(problem, engine=engine, max_step=max_step)
    power = cf.reference_power(problem)
    raw, outputs = [], []

    def keep():
        raw.append(participant.last_raw)
        outputs.append({name: participant.output(name) for name in participant.fields})

    participant.set_input("power", power)
    participant.advance(1.0)
    keep()
    participant.start_transient()
    for factor, dt, flow in ((1.2, 0.3, 1.0), (0.6, 1.0, 0.9), (1.0, 0.07, 1.05)):
        participant.set_input("power", factor * power)
        participant.set_input("mass_flow", flow * problem.mass_flow)
        participant.advance(dt)
        keep()
    return raw, outputs, participant


def test_the_two_engines_agree_bit_for_bit():
    need("app")
    need("python")
    for problem, max_step in ((cf.reference_problem(), None),
                              (cf.reference_problem(constant_solids=True, n_channels=3), 0.1),
                              (cf.reference_problem(n_channels=1, n_cells=30, fuel_rings=4), 0.05)):
        raw_app, out_app, p_app = run_sequence("app", problem, max_step)
        raw_py, out_py, p_py = run_sequence("python", problem, max_step)
        assert len(raw_app) == 4 and all(len(r) > 40 for r in raw_app)
        assert raw_app == raw_py                                         # the output bytes
        for a, b in zip(out_app, out_py):
            assert set(a) == set(b)
            for name in a:
                assert np.array_equal(a[name], b[name]), name
        assert p_app.state_to_bytes() != b"" and p_app.calls == p_py.calls == 4
        # a checkpoint written with one engine continues with the other, same bytes
        p_py.restore_state(p_py.state_from_bytes(p_app.state_to_bytes()))
        power = cf.reference_power(problem)
        for p in (p_app, p_py):
            p.set_input("power", 1.1 * power)
            p.advance(0.25)
        assert p_app.last_raw == p_py.last_raw
    # the rows of the conformance suite are the same numbers too
    rows_app = cf.run_all(lambda p: RattleParticipant(p, engine="app"))
    rows_py = cf.run_all(lambda p: RattleParticipant(p, engine="python"))
    assert [(r.test, r.measured, r.passed) for r in rows_app] \
        == [(r.test, r.measured, r.passed) for r in rows_py]


# ---- planted defects ----------------------------------------------------------------------
class _Patched(RattleParticipant):
    """A copy of the adapter whose outputs pass through ``spoil``."""

    def spoil(self, outputs):
        return outputs

    def _solve_steady(self, inputs):
        state, outputs = super()._solve_steady(inputs)
        return state, self.spoil(dict(outputs))

    def _step(self, state, inputs, dt):
        state, outputs = super()._step(state, inputs, dt)
        return state, self.spoil(dict(outputs))


class EnthalpyRiseSign(_Patched):
    """outlet_enthalpy_rise is inlet minus outlet."""

    def spoil(self, outputs):
        outputs["outlet_enthalpy_rise"] = -outputs["outlet_enthalpy_rise"]
        return outputs


class CentreAndSurfaceSwapped(_Patched):
    def spoil(self, outputs):
        outputs["fuel_temperature_centre"], outputs["fuel_temperature_surface"] = (
            outputs["fuel_temperature_surface"], outputs["fuel_temperature_centre"])
        return outputs


class DopplerWeightReversed(_Patched):
    """T_fuel = a T_centre + (1 - a) T_surface."""

    def spoil(self, outputs):
        a = self.problem.rod.doppler_weight
        outputs["fuel_temperature"] = (a * outputs["fuel_temperature_centre"]
                                       + (1.0 - a) * outputs["fuel_temperature_surface"])
        return outputs


class ChannelsReversed(_Patched):
    """The outputs of channel c are reported as channel n - 1 - c."""

    def spoil(self, outputs):
        return {name: values[::-1].copy() for name, values in outputs.items()}


class CellsReversed(_Patched):
    """Cell fields are reported from the outlet downward."""

    def spoil(self, outputs):
        return {name: (values[:, ::-1].copy() if values.ndim == 2 else values)
                for name, values in outputs.items()}


class InletInputIgnored(RattleParticipant):
    """The inlet temperature is always the problem's."""

    def _case(self, inputs, **changes):
        return super()._case(dict(inputs, inlet_temperature=np.array(
            self.problem.inlet_temperature)), **changes)


class StateAliased(RattleParticipant):
    """The solver writes the new state into the arrays of the old one, and a
    snapshot is a reference to them, not a copy."""

    def save_state(self):
        return {key: getattr(self, key) for key in self._STATE_KEYS}

    def restore_state(self, snapshot):
        for key in self._STATE_KEYS:
            setattr(self, key, snapshot[key])

    def _step(self, state, inputs, dt):
        new, outputs = super()._step(state, inputs, dt)
        for key in state:
            state[key][...] = new[key]
        return state, outputs


class TransientWithoutMemory(RattleParticipant):
    """A transient step is the steady state of the step's inputs."""

    def _step(self, state, inputs, dt):
        return self._solve_steady(inputs)


class CheckpointIsAHandle(RattleParticipant):
    """state_to_bytes gives a handle to the live participant, not its state."""

    store: dict = {}

    def state_to_bytes(self, snapshot=None):
        key = b"handle-%d" % len(self.store)
        self.store[key] = self
        return key

    def state_from_bytes(self, data):
        return self.store[data].save_state()


class NusseltTenPercentHigh(RattleParticipant):
    """0.0253 Re^0.8 Pr^0.4."""

    def __init__(self, problem, **kw):
        super().__init__(problem, **kw)
        tables = list(self._tables)
        tables[5] = (tables[5][0], [1.1 * value for value in tables[5][1]])
        self._tables = tables


class TransientHasAnotherFilm(RattleParticipant):
    """The transient uses a film coefficient 5 % above the steady one."""

    def _step(self, state, inputs, dt):
        steady = self._tables
        tables = list(steady)
        tables[5] = (tables[5][0], [1.05 * value for value in tables[5][1]])
        self._tables = tables
        try:
            return super()._step(state, inputs, dt)
        finally:
            self._tables = steady


class OutputsNotCopied(RattleParticipant):
    def output(self, name):
        return self._outputs[name]


class FuelStateOfChannelZero(RattleParticipant):
    """A transient step starts every channel from the fuel state of channel 0
    (the defect of _step that the suite missed before 2026-12-25)."""

    def _step(self, state, inputs, dt):
        thf = np.repeat(state["thf"][:1], self.problem.n_channels, axis=0)
        return super()._step(dict(state, thf=thf), inputs, dt)


class StateChannelsSwapped(RattleParticipant):
    """The transient state of channel c is read as that of channel n - 1 - c."""

    def _step(self, state, inputs, dt):
        return super()._step({key: value[::-1].copy() for key, value in state.items()},
                             inputs, dt)


class TransientInletOfChannelZero(RattleParticipant):
    """A transient step gives every channel the inlet temperature of channel 0."""

    def _step(self, state, inputs, dt):
        inlet = np.full_like(inputs["inlet_temperature"], inputs["inlet_temperature"][0])
        return super()._step(state, dict(inputs, inlet_temperature=inlet), dt)


class PowerChangeFeltByTheOthers(RattleParticipant):
    """In a transient step the other channels receive a tenth of the change of
    channel 0's power per rod since the last solve."""

    def _step(self, state, inputs, dt):
        rods = self.problem.n_rods
        change = (inputs["power"][0] - self._solved["power"][0]) / rods[0]
        power = inputs["power"].copy()
        power[1:] += 0.1 * change[None, :] * rods[1:, None]
        return super()._step(state, dict(inputs, power=power), dt)


class TransientKeepsTheAxialShape(RattleParticipant):
    """A transient step follows each channel's total power but keeps the axial
    shape of the steady state (a power file written once)."""

    def _solve_steady(self, inputs):
        state, outputs = super()._solve_steady(inputs)
        return dict(state, shape=np.array(inputs["power"], dtype=float)), outputs

    def _step(self, state, inputs, dt):
        first, new = state["shape"], inputs["power"]
        power = first * (new.sum(axis=1) / first.sum(axis=1))[:, None]
        rod = {key: state[key] for key in ("hf", "thf", "thc")}
        result, outputs = super()._step(rod, dict(inputs, power=power), dt)
        return dict(result, shape=first), outputs


class DirectHeatLost(RattleParticipant):
    """The part of the power released in the coolant is left out."""

    def _case(self, inputs, **changes):
        case = super()._case(inputs, **changes)
        case.q_dir = [[0.0] * len(row) for row in case.q_dir]
        return case


DEFECTS = [
    (OutputsNotCopied, "shapes"),
    (InletInputIgnored, "zero power"),
    (EnthalpyRiseSign, "balance"),
    (DirectHeatLost, "balance"),
    (CellsReversed, "causality"),
    (ChannelsReversed, "independence"),
    (CentreAndSurfaceSwapped, "rod: pellet, gap, cladding"),
    (DopplerWeightReversed, "rod: pellet, gap, cladding"),
    (NusseltTenPercentHigh, "rod: film"),
    (TransientHasAnotherFilm, "fixed point"),
    (TransientWithoutMemory, "relaxation: inertia"),
    (FuelStateOfChannelZero, "fixed point"),
    (StateChannelsSwapped, "fixed point"),
    (TransientInletOfChannelZero, "fixed point"),
    (PowerChangeFeltByTheOthers, "fixed point: independence"),
    (TransientKeepsTheAxialShape, "relaxation"),
    (StateAliased, "rollback"),
    (CheckpointIsAHandle, "bytes"),
]


@pytest.mark.parametrize("defect, caught_by", DEFECTS, ids=[d[0].__name__ for d in DEFECTS])
def test_a_planted_defect_is_caught(defect, caught_by):
    engine = any_engine()
    if caught_by == "rod: film" and not have_water():
        pytest.skip("the film coefficient is checked against garnet.th.water")
    rows = cf.run_all(lambda problem: defect(problem, engine=engine))
    names = [row.test for row in cf.failed(rows)]
    print(f"\n{defect.__name__}: failed {names}")
    assert caught_by in names, (defect.__name__, cf.format_table(rows))
    row = [r for r in rows if r.test == caught_by][0]
    assert row.passed is False and not row.measured <= row.allowed
    # the plain function of that test raises, with the numbers in its message
    check = {name: getattr(cf, "check_" + name.replace(" ", "_")) for name, _ in cf.TESTS}
    with pytest.raises(cf.ConformanceFailure, match="measured .* allowed ") as failure:
        check[caught_by.split(":")[0]](lambda problem: defect(problem, engine=engine))
    assert isinstance(failure.value, AssertionError) and failure.value.row.passed is False


def test_the_defects_cover_every_test_of_the_specification():
    caught = {name.split(":")[0] for _, name in DEFECTS}
    assert caught == {name for name, _ in cf.TESTS} - {"water"}


def test_a_failing_test_does_not_hide_the_others():
    """run_all reports every row; a test that raises is a failed row."""
    engine = any_engine()

    class Raises(RattleParticipant):
        def _step(self, state, inputs, dt):
            raise ThermalSolveError("no transient here")

    rows = cf.run_all(lambda problem: Raises(problem, engine=engine))
    by_name = {row.test: row for row in rows}
    for name in ("shapes", "fixed point", "relaxation", "rollback", "bytes"):
        assert by_name[name].passed is False and "ThermalSolveError" in by_name[name].detail
    for name in ("zero power", "balance", "causality", "independence",
                 "rod: pellet, gap, cladding"):
        assert by_name[name].passed is True


# ---- the adapter's own numerics --------------------------------------------------------
def centre_errors(problem, power, participant):
    """Largest distance (K) of the fuel centre from the solution of
    int_{T_surface}^{T_centre} k dT = q' / (4 pi): with the problem's law
    integrated exactly (a parabola in each interval of its table), and with
    the conductivity FUNCTION the table was made from (quadrature)."""
    q = cf.rod_formulas(problem, power)["linear_power"]
    law = problem.rod.fuel.conductivity
    centre = participant.output("fuel_temperature_centre")
    surface = participant.output("fuel_temperature_surface")
    table = smooth = 0.0
    for c in range(problem.n_channels):
        for k in range(problem.n_cells):
            target, low = q[c, k] / (4.0 * math.pi), float(surface[c, k])
            exact = optimize.brentq(
                lambda t: float(cf.law_integral(law, t) - cf.law_integral(law, low)) - target,
                low, low + 2000.0, xtol=1e-12)
            table = max(table, abs(exact - centre[c, k]))
            exact = optimize.brentq(
                lambda t: integrate.quad(cf.fuel_conductivity, low, t, epsabs=0.0,
                                         epsrel=1e-13)[0] - target,
                low, low + 2000.0, xtol=1e-12)
            smooth = max(smooth, abs(exact - centre[c, k]))
    return table, smooth


def test_fuel_centre_with_a_temperature_dependent_conductivity():
    """The adapter's conductivity-integral tables against the closed form in
    the conductivity integral. Measured: 2.5e-2, 1.6e-3 and 1.1e-4 K from the
    problem's law with 257, 1025 and 4096 knots (second order in the knot
    spacing), and 2.5e-3 K from the smooth law with the default 1025, of
    which 0.9e-3 K is the problem's own table of that law."""
    engine = any_engine()
    problem = cf.reference_problem()
    power = cf.reference_power(problem)
    errors = {}
    for points in (257, 1025, 4096):
        participant = RattleParticipant(problem, engine=engine, solid_points=points)
        participant.set_input("power", power)
        participant.advance(1.0)
        errors[points] = centre_errors(problem, power, participant)
    print("\ncentre errors (table law, smooth law), K:", errors)
    centre = participant.output("fuel_temperature_centre")
    assert centre.max() > 1300.0 and centre.min() < 750.0       # a wide range of the law
    assert errors[1025][0] < 2.5e-3 and errors[1025][1] < 4e-3
    # second order: four times the knots, a sixteenth of the error
    assert 12.0 < errors[257][0] / errors[1025][0] < 20.0
    assert 12.0 < errors[1025][0] / errors[4096][0] < 20.0
    # what is left against the smooth law with many knots is the problem's own table
    assert errors[4096][0] < 2e-4 < errors[4096][1] < 2e-3


def transient_end(engine, max_step, total=2.0):
    problem = cf.reference_problem()
    power = cf.reference_power(problem)
    participant = RattleParticipant(problem, engine=engine, max_step=max_step)
    participant.set_input("power", power)
    participant.advance(1.0)
    participant.start_transient()
    participant.set_input("power", 1.3 * power)
    participant.advance(total)
    return participant


def test_sub_steps_are_engine_steps_and_first_order_in_time():
    engine = any_engine()
    # max_step = 0.25 over 2 s: eight engine steps in one call, the same bytes as eight
    # steps of the participant
    whole = transient_end(engine, 0.25)
    assert whole.calls == 2
    stepped = transient_end(engine, None, total=0.25)
    for _ in range(7):
        stepped.advance(0.25)
    assert stepped.calls == 9
    assert whole.last_raw == stepped.last_raw
    for name in whole.fields:
        assert np.array_equal(whole.output(name), stepped.output(name))
    # a step no wider than max_step is one engine step
    assert transient_end(engine, 2.0).last_raw == transient_end(engine, None).last_raw
    # first order: the error against a step of 1/1024 s halves with the step
    reference = transient_end(engine, 1.0 / 1024.0).output("fuel_temperature")
    errors = [np.max(np.abs(transient_end(engine, step).output("fuel_temperature") - reference))
              for step in (0.5, 0.25, 0.125, 0.0625, 0.03125)]
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    print("\nerrors", errors, "ratios", ratios)
    assert errors[0] > 0.05                         # the step matters: tenths of a kelvin
    assert np.all(np.abs(ratios - 2.0) < 0.1), (errors, ratios)


def test_a_state_outside_the_tables_is_refused_and_changes_nothing():
    engine = any_engine()
    problem = cf.reference_problem()
    power = cf.reference_power(problem)
    participant = RattleParticipant(problem, engine=engine)
    participant.set_input("power", power)
    participant.advance(1.0)
    before = {name: participant.output(name) for name in participant.fields}
    snapshot = participant.save_state()
    # 1.8 times the power: the coolant reaches saturation before the outlet
    participant.set_input("power", 1.8 * power)
    with pytest.raises(ThermalSolveError, match=r"lookups outside the tables \(coolant "
                       r"tables \d+\): the results are outside the model") as refused:
        participant.advance(1.0)
    assert "saturation" in str(refused.value)
    assert participant.time == 1.0 and participant.step_count == 1
    for name in before:
        assert np.array_equal(participant.output(name), before[name])
    assert participant.save_state()["_state"].keys() == snapshot["_state"].keys()
    for key in snapshot["_state"]:
        assert np.array_equal(participant.save_state()["_state"][key], snapshot["_state"][key])
    # the same in a transient step
    participant.set_input("power", power)
    participant.start_transient()
    participant.advance(0.5)
    participant.set_input("power", 4.0 * power)
    with pytest.raises(ThermalSolveError, match="outside the tables"):
        participant.advance(50.0)
    assert participant.time == 1.5
    # an inlet above saturation, a flow below the Reynolds table, a fuel above its table
    hot = RattleParticipant(problem, engine=engine)
    hot.set_input("power", power)
    hot.set_input("inlet_temperature", np.full(2, 630.0))
    with pytest.raises(ThermalSolveError, match="inlet temperature 630 K is outside"):
        hot.advance(1.0)
    slow = RattleParticipant(problem, engine=engine)
    slow.set_input("power", 1e-5 * power)
    slow.set_input("mass_flow", 1e-4 * problem.mass_flow)
    with pytest.raises(ThermalSolveError, match="Reynolds tables"):
        slow.advance(1.0)
    poor = cf.reference_problem(constant_solids=True)
    poor = poor.with_(rod=replace(poor.rod, fuel=Solid(0.3, 3.3e6)))
    melted = RattleParticipant(poor, engine=engine)
    melted.set_input("power", cf.reference_power(poor))
    with pytest.raises(ThermalSolveError, match="solid tables"):
        melted.advance(1.0)
    # what the engine's limits exclude is refused when the participant is built
    with pytest.raises(ValueError, match="at most 1024 axial cells"):
        RattleParticipant(cf.reference_problem(n_cells=1025), engine=engine)
    with pytest.raises(ValueError, match="at most 64 fuel rings"):
        RattleParticipant(cf.reference_problem(fuel_rings=65), engine=engine)
    with pytest.raises(ValueError, match="water_points must lie in"):
        RattleParticipant(problem, engine=engine, water_points=5000)
    assert participant.describe()["engine"] == engine
