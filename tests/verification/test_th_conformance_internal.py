"""GARNET's own thermal-hydraulic solver behind the participant contract
(garnet.th.adapters.internal) through the conformance tests that every
adapter runs (garnet.th.conformance; docs/th_coupling.md, section 7), and
what is particular to this adapter.

The adapter states an allowed value for every row of the conformance table,
the four optional ones included (film, average, conductivity integral,
water), so no row is left unjudged. That the stated values can be failed is
shown by adapters with a small defect built in. The tables the tests print
(``pytest -rP``) are recorded in vv/verification/th-coupling/internal.md.
"""

import math
import subprocess
import sys

import numpy as np
import pytest

from garnet.rollback import RollbackController, Steppable
from garnet.th import OUTPUTS, ThermalParticipant, ThermalSolveError
from garnet.th import conformance as C
from garnet.th import water as W
from garnet.th.adapters.internal import InternalParticipant


def make(problem):
    return InternalParticipant(problem)


TESTS = [name for name, _ in C.TESTS]


def check(name, factory=make, **kw):
    return getattr(C, "check_" + name.replace(" ", "_"))(factory, **kw)


# ---- the shared suite -----------------------------------------------------------------
@pytest.mark.parametrize("name", TESTS)
def test_conformance(name):
    rows = check(name)
    print(C.format_table(rows, detail=True))
    assert rows and all(row.passed is True for row in rows), rows


def test_every_allowed_value_is_stated_and_none_is_looser_than_the_default():
    stated, default = InternalParticipant.conformance, ThermalParticipant.conformance
    assert set(stated) == set(default) | set(C.EXTRA_KEYS)
    assert all(stated[key] <= default[key] for key in default)
    assert InternalParticipant.balance_tolerance <= ThermalParticipant.balance_tolerance
    rows = C.run_all(make)
    assert {row.test.split(":")[0] for row in rows} == set(TESTS)
    assert not C.failed(rows) and all(row.passed is True for row in rows)


ONE_RING = dict(n_channels=2, n_cells=12, direct_fraction=0.0, fuel_rings=1)


@pytest.mark.parametrize("mesh, options", (
    (dict(n_channels=1), None),
    (dict(n_channels=5, n_cells=30), None),
    (dict(n_channels=3, n_cells=7, fuel_rings=3, clad_rings=1), None),
    # the slowest mode of a rod of one ring needs more than the suite's 40 steps of 5 s
    # (test_what_the_relaxation_row_measures_is_the_tail_of_the_slowest_mode)
    (ONE_RING, dict(relaxation=dict(steps=60))),
))
def test_conformance_on_other_meshes(mesh, options):
    rows = C.run_all(make, problem=C.reference_problem(**mesh),
                     constant_problem=C.reference_problem(constant_solids=True, **mesh),
                     options=options)
    print(C.format_table(rows))
    assert not C.failed(rows)
    unjudged = [row.test for row in rows if row.passed is None]
    assert unjudged == (["independence"] if mesh["n_channels"] == 1 else [])


def _relaxation_gap(problem, steps):
    rows = C.run_all(make, problem=problem, skip=[n for n in TESTS if n != "relaxation"],
                     options=dict(relaxation=dict(steps=steps)))
    return next(row.measured for row in rows if row.test == "relaxation")


def test_what_the_relaxation_row_measures_is_the_tail_of_the_slowest_mode():
    """After the suite's 40 steps of 5 s the difference from the new steady
    state is not rounding yet: it is what implicit Euler leaves of the rod's
    slowest mode, a factor ``1 / (1 + rate dt)`` a step. Twenty steps more
    remove it. A rod of one ring is slower (0.18 1/s against 0.24 1/s) and
    keeps 6e-10 K after 40 steps: inside the stated 1e-9 K, but only as far
    as its mode has decayed, so the other-meshes test gives it 60 steps.
    On one channel: since the suite starts its transients from channels of
    different power (conformance.transient_start), two channels relax at two
    rates (0.238 and 0.214 1/s with two channels of the reference problem)."""
    rates = {}
    for label, problem in (("reference", C.reference_problem(n_channels=1)),
                           ("one ring", C.reference_problem(**dict(ONE_RING, n_channels=1)))):
        gaps = [_relaxation_gap(problem, steps) for steps in (20, 30, 40, 60, 80)]
        early, late = (((a / b) ** 0.1 - 1.0) / 5.0 for a, b in zip(gaps[:2], gaps[1:3]))
        rates[label] = early
        print(f"relaxation, {label}: " + ", ".join(f"{g:.2e}" for g in gaps)
              + f" K after 20, 30, 40, 60, 80 steps of 5 s; rate {early:.4f} 1/s and "
              f"{late:.4f} 1/s over steps 20 to 30 and 30 to 40")
        assert late == pytest.approx(early, rel=0.02)      # one mode, decaying geometrically
        assert max(gaps[3:]) < 1e-11 < gaps[1]             # 60 and 80 steps: rounding
    assert 0.6 < rates["one ring"] / rates["reference"] < 0.9


@pytest.mark.parametrize("options", (dict(block_cells=1), dict(block_cells=15),
                                     dict(omega_t=0.5), dict(omega_t=0.75)))
def test_conformance_with_other_options(options):
    """One axial level a block (the path of a large core), blocks that do not
    divide the height, and other storage weights."""
    problem = C.reference_problem(n_channels=3)
    blocks = InternalParticipant(problem, **options).solver._blocks
    assert len(blocks) == {1: 12, 15: 3}.get(options.get("block_cells"), 1)
    rows = C.run_all(lambda p: InternalParticipant(p, **options), problem=problem,
                     constant_problem=C.reference_problem(constant_solids=True, n_channels=3))
    assert not C.failed(rows) and all(row.passed is True for row in rows)


# ---- the stated values can be failed --------------------------------------------------
class _Defect(InternalParticipant):
    """The adapter with a small error added to one output."""

    output_name, steady_error, step_error, growing = "", 0.0, 0.0, 0.0

    def _spoil(self, outputs, error):
        outputs[self.output_name] = outputs[self.output_name] + error
        return outputs

    def _solve_steady(self, inputs):
        state, outputs = super()._solve_steady(inputs)
        return state, self._spoil(outputs, self.steady_error)

    def _step(self, state, inputs, dt):
        state, outputs = super()._step(state, inputs, dt)
        self.calls = getattr(self, "calls", 0) + 1
        return state, self._spoil(outputs, self.step_error + self.growing * self.calls)


@pytest.mark.parametrize("test, output, defect", (
    ("zero power", "clad_temperature_inner", dict(steady_error=1e-9)),
    ("balance", "outlet_enthalpy_rise", dict(steady_error=1e-6)),
    ("rod", "fuel_temperature_centre", dict(steady_error=1e-8)),
    ("rod", "clad_temperature_outer", dict(steady_error=1e-9)),
    ("rod", "fuel_temperature_average", dict(steady_error=1e-8)),
    ("water", "coolant_density", dict(steady_error=1e-8)),
    ("water", "coolant_temperature", dict(steady_error=1e-9)),
    ("fixed point", "fuel_temperature", dict(step_error=1e-9)),
    ("relaxation", "coolant_temperature", dict(step_error=1e-8)),
    ("rollback", "fuel_temperature", dict(growing=1e-12)),
    ("bytes", "fuel_temperature", dict(growing=1e-12)),
))
def test_a_small_defect_fails_the_test_it_concerns(test, output, defect):
    """1e-9 K in a temperature, 1e-6 J/kg of 2e5 in the enthalpy rise, 1e-8
    kg/m^3 in the density, or an output that depends on how often the solver
    was called (1e-12 K a call), are each enough."""
    spoiled = type("Spoiled", (_Defect,), dict(output_name=output, **defect))
    with pytest.raises(C.ConformanceFailure) as failure:
        check(test, spoiled)
    print(failure.value)
    assert not C.failed(C.run_all(make, skip=[n for n in TESTS if n != test]))


class _Coupled(InternalParticipant):
    """Channel 0 feels the power of the last channel, and every cell the
    power above it: what the independence and causality tests are there for."""

    def _solve_steady(self, inputs):
        state, outputs = super()._solve_steady(inputs)
        power = inputs["power"]
        outputs["coolant_temperature"] = outputs["coolant_temperature"].copy()
        outputs["coolant_temperature"][0] += 1e-13 * power[-1].sum()
        outputs["coolant_temperature"] += 1e-12 * np.cumsum(power[:, ::-1], axis=1)[:, ::-1]
        return state, outputs


def test_cross_talk_and_upstream_influence_are_caught():
    for test in ("independence", "causality"):
        with pytest.raises(C.ConformanceFailure):
            check(test, _Coupled)


# ---- what is particular to this adapter -----------------------------------------------
def _solved(problem=None, factor=1.0, **options):
    problem = C.reference_problem() if problem is None else problem
    participant = InternalParticipant(problem, **options)
    participant.set_input("power", factor * C.reference_power(problem))
    participant.advance(1.0)
    return participant


def test_every_output_of_the_contract_is_given():
    participant = _solved()
    assert isinstance(participant, Steppable)
    assert set(participant.fields) == set(OUTPUTS)
    assert participant.name == "internal" and participant.deterministic
    for name in OUTPUTS:
        assert type(participant.output(name)) is np.ndarray


def test_a_refused_solve_leaves_the_participant_as_it_was():
    problem = C.reference_problem()
    power = C.reference_power(problem)
    participant = _solved(problem)
    kept = {name: participant.output(name) for name in participant.fields}
    for mode in ("steady", "transient"):
        if mode == "transient":
            participant.start_transient()
            participant.advance(0.5)
            kept = {name: participant.output(name) for name in participant.fields}
        clock, count = participant.time, participant.step_count
        participant.set_input("power", 4.0 * power)        # the coolant would boil
        with pytest.raises(ThermalSolveError, match=r"channel \d, cell \d+: .*saturation"):
            for _ in range(200):
                participant.advance(0.5)
                assert mode == "transient"                 # a steady solve is refused at once
                clock, count = participant.time, participant.step_count
                kept = {name: participant.output(name) for name in participant.fields}
        assert (participant.time, participant.step_count) == (clock, count)
        assert all(np.array_equal(participant.output(name), kept[name]) for name in kept)
        participant.set_input("power", power)
        participant.advance(0.5)                           # and it goes on
    assert participant.step_count == count + 1


def test_diagnostics_count_the_cells_with_the_wall_above_saturation():
    problem = C.reference_problem()
    participant = InternalParticipant(problem)
    with pytest.raises(RuntimeError, match="no solution yet"):
        participant.diagnostics
    t_sat = float(W.saturation_temperature(problem.pressure))
    counts = []
    for factor in (1.0, 1.3):
        participant = _solved(problem, factor)
        wall = participant.output("clad_temperature_outer")
        diagnostics = participant.diagnostics
        assert diagnostics["wall_above_saturation"] == int(np.count_nonzero(wall > t_sat))
        assert diagnostics["wall_superheat"] == pytest.approx(wall.max() - t_sat, abs=1e-12)
        assert np.all(participant.output("coolant_temperature") < t_sat)
        assert participant.describe()["diagnostics"] == diagnostics
        counts.append(diagnostics["wall_above_saturation"])
    print(f"cells with the wall above saturation at 1.0 and 1.3 times the power: {counts}")
    assert counts[0] == 0 < counts[1]


def test_limitations_say_what_the_solver_does_not_do():
    participant = InternalParticipant(C.reference_problem())
    text = " ".join(participant.limitations)
    for word in ("single-phase", "saturation", "subcooled boiling", "first order in the time step",
                 "first order in the cell height", "fuel_temperature_average"):
        assert word in text, word
    assert "water" in participant.conformance
    assert participant.describe()["limitations"] == list(participant.limitations)
    # another weight for the cell's properties: said, and the water row is not claimed
    upwind = InternalParticipant(C.reference_problem(), omega=1.0)
    assert any("not at its mean enthalpy" in note for note in upwind.limitations)
    assert "water" not in upwind.conformance and "water" in InternalParticipant.conformance
    rows = C.run_all(lambda p: InternalParticipant(p, omega=1.0))
    assert not C.failed(rows)
    assert [row.test for row in rows if row.passed is None] == [
        "water: coolant temperature", "water: coolant density", "water: outlet enthalpy rise"]
    # above the pressure at which region 1 ends before saturation
    high = InternalParticipant(C.reference_problem().with_(pressure=17.5e6))
    assert any("623.15 K, where IF97 region 1 ends" in note for note in high.limitations)


def test_a_checkpoint_of_other_weights_or_another_problem_is_refused():
    problem = C.reference_problem()
    data = _solved(problem).state_to_bytes()
    same = InternalParticipant(problem)
    same.restore_state(same.state_from_bytes(data))
    assert same.time == 1.0 and set(same.fields) == set(OUTPUTS)
    with pytest.raises(ValueError, match="omega_t"):
        InternalParticipant(problem, omega_t=0.5).state_from_bytes(data)
    with pytest.raises(ValueError, match="n_cells"):
        InternalParticipant(C.reference_problem(n_cells=13)).state_from_bytes(data)


def test_a_window_repeated_by_the_rollback_controller_is_bit_equal():
    problem = C.reference_problem()
    power = C.reference_power(problem)
    straight = _solved(problem)
    straight.start_transient()
    straight.set_input("power", 1.1 * power)
    straight.advance(0.25)
    participant = _solved(problem)
    participant.start_transient()
    controller = RollbackController(participant)
    controller.begin_window(0.25)
    for trial in (1.3, 0.8, 1.1):
        participant.set_input("power", trial * power)
        controller.advance_window()
        if trial != 1.1:
            controller.retry_window()
    assert participant.time == straight.time
    for name in OUTPUTS:
        assert np.array_equal(participant.output(name), straight.output(name)), name


def test_stored_energy_follows_the_power():
    """Through the participant: the energy stored in rods and coolant rises
    by what is generated less what the coolant carries away, to the first
    order of the time step."""
    problem = C.reference_problem()
    power = C.reference_power(problem)
    defects = []
    for steps in (20, 40, 80):
        participant = _solved(problem)
        participant.start_transient()
        stored = participant.stored_energy()
        participant.set_input("power", 1.2 * power)
        dt, removed = 2.0 / steps, 0.0
        for _ in range(steps):
            participant.advance(dt)
            removed = removed + dt * problem.mass_flow * participant.output("outlet_enthalpy_rise")
        generated = 2.0 * 1.2 * power.sum(axis=1)
        change = participant.stored_energy() - stored
        defects.append(float(np.max(np.abs(change + removed - generated) / generated)))
    orders = [math.log2(a / b) for a, b in zip(defects[:-1], defects[1:])]
    print("energy accounting through the participant:",
          ", ".join(f"{d:.3e}" for d in defects), "orders", ", ".join(f"{o:.3f}" for o in orders))
    assert all(0.9 < o < 1.1 for o in orders) and defects[-1] < 1e-4


def test_the_solver_imports_and_runs_without_the_iapws_package():
    """In a new interpreter in which ``import iapws`` fails: the water
    properties are GARNET's own (garnet.th.water)."""
    code = "\n".join((
        "import sys",
        "sys.modules['iapws'] = None",
        "from garnet.th import conformance as C",
        "from garnet.th.adapters.internal import InternalParticipant",
        "problem = C.reference_problem()",
        "participant = InternalParticipant(problem)",
        "participant.set_input('power', C.reference_power(problem))",
        "participant.advance(1.0)",
        "participant.start_transient()",
        "participant.advance(0.1)",
        "assert sys.modules['iapws'] is None",
        "print(float(participant.output('fuel_temperature').max()))",
    ))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr
    assert 900.0 < float(run.stdout) < 1200.0
