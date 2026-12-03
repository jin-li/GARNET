"""Steady S_N <-> conduction coupling: tight (one implicit window) vs loose
(many explicit windows), through the preCICE adapter and the MOOSE loop.

The problem is garnet.benchmarks.sn_thermal_toy (2-D triangular S_N, P1, SCB,
four fuel zones with temperature feedback; conduction with a volumetric sink).
Both participants are pseudo-time steppers (garnet.steady_steppers): one
eigenvalue / conduction solve per step.

The two couplings are the same Picard iteration when the implicit window is
not accelerated: iteration i of the one implicit window and window i of the
explicit run evaluate the same map on the same temperature. So the
comparison is ITERATE BY ITERATE, bit for bit, not only at the end. The
implicit run rolls both solvers back to the window start at every iteration
(checkpoint read); the explicit one never rolls back.

``FakeSerialParticipant`` is an in-process stand-in for a preCICE v3
Participant: GARNET's S_N stepper is the first participant (through the real
PreciceAdapter); the conduction stepper is the second participant, run inside
the fake with its own RollbackController, as a second preCICE process would.
examples/precice_sn/ runs the same two steppers as two real preCICE
processes (tests/validation/test_precice_sn_steady.py, needs pyprecice).

Measured 2026-12-03 (CPU; contraction of the plain Picard map 0.30, converged
k = 0.8113, peak temperature 1046 K; results/sn-stepper/steady_margins.py):

* lockstep: 22 implicit iterations == 22 explicit windows, every thermal
  iterate and every k (rolled-back solves included) bit-identical, with and
  without warm starts. Both solvers end the implicit run at pseudo time 1
  (rolled back 21 times), the explicit run at 22;
* the comparison is sharp: with constant relaxation 0.5 in the implicit
  window the second iterate already differs by 3.0 K; the iterates move by
  4.4 K from the first to the last; an explicit run stopped after 5 windows
  misses the converged temperature by 3.5e-2 K (k by 1.4e-5);
* the fixed point is the same whatever the driver: implicit with relaxation
  0.5 to a 1e-12 relative convergence measure (28 iterations) is 3.9e-9 K
  and 1.3e-9 in k from 40 explicit windows (the k floor of the eigen solve
  tolerance); the MOOSE loop (plain Picard, byte backups) agrees likewise;
* broken (the S_N stepper's restore a no-op): the fields are unchanged --
  in a steady coupling the solution does not depend on the rolled-back state
  -- but the S_N pseudo time runs to 22 instead of 1, which is what the
  rollback is for here (preCICE's window bookkeeping). The starting guesses
  (warm starts) are deliberately carried across a restore.
"""

import numpy as np
import pytest

from garnet.benchmarks import sn_thermal_toy as toy
from garnet.coupling_backends import MooseExternalApp, PreciceAdapter, moose_reference_loop
from garnet.rollback import RollbackController
from garnet.steady_steppers import power_density_field, temperature_field

PROBLEM = toy.build()
FMAP = PROBLEM.field_map()
N_LOCK = 22                       # Picard iterations to the noise floor (contraction 0.3)


class FakeSerialParticipant:
    """preCICE v3 serial coupling seen by the FIRST participant (Neutronics,
    writes Power, reads Temperature); the second participant (Thermal) runs
    inside ``advance`` when a window's first-participant step is done.

    scheme "explicit": ``n_windows`` windows, one exchange each.
    scheme "implicit": each window iterated until the relative change of the
    second participant's Temperature drops below ``tol`` (preCICE's
    relative-convergence-measure) or ``max_its``; ``omega`` = constant
    relaxation of Temperature (None: no acceleration). Both participants
    checkpoint at a window's first iteration and are rolled back before each
    repeated iteration."""

    def __init__(self, thermal, *, scheme, n_windows=1, window=1.0, max_its=100,
                 tol=None, omega=None):
        self.thermal, self.scheme = thermal, scheme
        self.n_windows, self.window = n_windows, window
        self.max_its, self.tol, self.omega = max_its, tol, omega
        self.t_in, self.w, self.it = 0.0, 0, 0
        self._write_cp = scheme == "implicit"
        self._read_cp = self._complete = False
        self.T_read = self.P = self._T_last = None
        self.iterates = []                # Temperature after every thermal solve
        self.window_iterations = []
        self.ctl = RollbackController(thermal)

    # -- participant API used by PreciceAdapter ---------------------------------------
    def get_mesh_dimensions(self, mesh):
        return FMAP.dim

    def set_mesh_vertices(self, mesh, coords):
        return np.arange(len(coords))

    def requires_initial_data(self):
        return False

    def initialize(self):
        self.T_read = FMAP.gather(temperature_field(self.thermal))   # Thermal's initial data

    def is_coupling_ongoing(self):
        return self.w < self.n_windows

    def requires_writing_checkpoint(self):
        out, self._write_cp = self._write_cp, False
        return out

    def requires_reading_checkpoint(self):
        return self._read_cp

    def is_time_window_complete(self):
        return self._complete

    def get_max_time_step_size(self):
        return self.window - self.t_in

    def read_data(self, mesh, name, ids, dt):
        return self.T_read.copy()

    def write_data(self, mesh, name, ids, values):
        self.P = np.array(values, dtype=float)

    def advance(self, dt):
        self.t_in += dt
        self._read_cp = self._complete = False
        if self.t_in < self.window * (1 - 1e-12):
            return
        self.t_in = 0.0
        implicit = self.scheme == "implicit"
        if implicit:                       # the second participant's checkpoint signals
            if self.it == 0:
                self.ctl.save()
            else:
                self.ctl.restore()
        self.thermal.set_input("power", FMAP.scatter(self.P))
        self.thermal.advance(self.window)
        t_new = FMAP.gather(temperature_field(self.thermal))
        self.iterates.append(t_new.copy())
        self.it += 1
        done = not implicit or self.it >= self.max_its
        if implicit and not done and self.tol is not None and self._T_last is not None:
            done = np.linalg.norm(t_new - self._T_last) / np.linalg.norm(t_new) < self.tol
        self._T_last = t_new
        if done:
            self.window_iterations.append(self.it)
            self.T_read, self.it, self._T_last = t_new, 0, None
            self.w += 1
            self._complete = True
            self._write_cp = implicit
            if implicit:
                self.ctl.discard()
        else:
            self.T_read = (t_new if self.omega is None
                           else self.omega * t_new + (1.0 - self.omega) * self.T_read)
            self._read_cp = True

    def finalize(self):
        pass


def _run(scheme, *, n_windows=1, max_its=100, tol=None, omega=None, warm_start=True,
         adapter_cls=PreciceAdapter):
    sn = PROBLEM.sn_stepper(warm_start=warm_start)
    th = PROBLEM.conduction_stepper(warm_start=warm_start)
    fake = FakeSerialParticipant(th, scheme=scheme, n_windows=n_windows, max_its=max_its,
                                 tol=tol, omega=omega)
    ad = adapter_cls(fake, sn, "Neutronics-Mesh", FMAP, reads={"Temperature": "temperature"},
                     writes={"Power": power_density_field})
    ad.run()
    return sn, th, fake


def _lockstep_gap(a, b):
    """Largest difference over every thermal iterate and every k."""
    (sa, _, fa), (sb, _, fb) = a, b
    assert len(fa.iterates) == len(fb.iterates) == len(sa.solve_log) == len(sb.solve_log)
    return max(max(float(np.max(np.abs(x - y))) for x, y in zip(fa.iterates, fb.iterates)),
               float(np.max(np.abs(np.subtract(sa.solve_log, sb.solve_log)))))


@pytest.mark.parametrize("warm_start", [True, False])
def test_one_implicit_window_equals_many_explicit_windows_iterate_by_iterate(warm_start):
    tight = _run("implicit", max_its=N_LOCK, warm_start=warm_start)
    loose = _run("explicit", n_windows=N_LOCK, warm_start=warm_start)
    assert tight[2].window_iterations == [N_LOCK]
    assert _lockstep_gap(tight, loose) == 0.0
    # the iterations did something: the first and last iterates are far apart
    assert np.max(np.abs(loose[2].iterates[0] - loose[2].iterates[-1])) > 1.0
    # rolled back every iteration vs never
    for st in tight[:2]:
        assert st.time == 1.0 and st.step_count == 1
    for st in loose[:2]:
        assert st.time == float(N_LOCK) and st.step_count == N_LOCK


def test_relaxed_implicit_window_is_a_different_iteration():
    """Negative control of the lockstep comparison: constant relaxation 0.5
    changes the iterates (by tens of K) while sharing the fixed point."""
    relaxed = _run("implicit", max_its=N_LOCK, omega=0.5)
    loose = _run("explicit", n_windows=N_LOCK)
    assert _lockstep_gap(relaxed, loose) > 1.0


def _converged_gap(a, b):
    (sa, ta, _), (sb, tb, _) = a, b
    return (float(np.max(np.abs(ta.temperature - tb.temperature))),
            abs(sa.k_eff - sb.k_eff))


def test_the_fixed_point_does_not_depend_on_the_driver():
    loose = _run("explicit", n_windows=40)
    tight = _run("implicit", tol=1e-12, omega=0.5)
    assert 1 < tight[2].window_iterations[0] < 100
    dT, dk = _converged_gap(tight, loose)
    assert dT < 1e-7 and dk < 1e-8
    # an unconverged loose run is visibly off: the tolerance discriminates
    early = _run("explicit", n_windows=5)
    assert _converged_gap(early, loose)[0] > 1e-2


def test_moose_loop_reaches_the_same_fixed_point_with_byte_backups():
    """MOOSE drives the S_N stepper as a sub-app (one parent step, plain
    Picard to 1e-11, byte backup / restore); the parent's physics is the
    conduction stepper, rolled back by the parent itself."""
    th = PROBLEM.conduction_stepper()
    th_ctl = RollbackController(th)

    def partner(fields, state, dt):
        if state.get("started"):
            th_ctl.restore()
        else:
            th_ctl.save()
        th.set_input("power", FMAP.scatter(fields["power"]))
        th.advance(dt)
        return {"temperature": FMAP.gather(th.temperature)}, {"started": True}

    app = MooseExternalApp(PROBLEM.sn_stepper(), FMAP, fields_in={"temperature": "temperature"},
                           fields_out={"power": power_density_field})
    start = {"fields": {"temperature": FMAP.gather(th.temperature),
                        "power": np.zeros(FMAP.n)}}
    records, fields, _ = moose_reference_loop(app, partner, [1.0],
                                              to_app={"temperature": "temperature"},
                                              from_app={"power": "power"},
                                              partner_state=start, fixed_point_tol=1e-11,
                                              fixed_point_max_its=60)
    assert records[0].iterations > 10 and app.stepper.time == 1.0
    loose = _run("explicit", n_windows=40)
    assert np.max(np.abs(FMAP.scatter(fields["temperature"]) - loose[1].temperature)) < 1e-7
    assert abs(app.stepper.k_eff - loose[0].k_eff) < 1e-8


def test_broken_restore_only_breaks_the_clock_in_a_steady_coupling():
    class NoRestore(PreciceAdapter):
        def __post_init__(self):
            super().__post_init__()
            self.controller.restore = lambda label="window": None
    broken = _run("implicit", max_its=N_LOCK, adapter_cls=NoRestore)
    loose = _run("explicit", n_windows=N_LOCK)
    assert _lockstep_gap(broken, loose) == 0.0       # the solution does not care
    assert broken[0].time == float(N_LOCK)           # but the S_N clock ran on


def test_steady_checkpoints_restore_the_solution_and_round_trip_bytes():
    sn = PROBLEM.sn_stepper()
    sn.set_input("temperature", PROBLEM.initial_temperature())
    sn.advance(1.0)
    snap, data = sn.save_state(), sn.state_to_bytes()
    k1, q1 = sn.k_eff, sn.power_density().copy()
    sn.set_input("temperature", PROBLEM.initial_temperature() + 150.0)
    sn.advance(1.0)
    assert abs(sn.k_eff - k1) > 1e-3
    sn.restore_state(snap)
    assert sn.time == 1.0 and sn.k_eff == k1 and np.array_equal(sn.power_density(), q1)
    fresh = PROBLEM.sn_stepper()
    fresh.restore_state(fresh.state_from_bytes(data))
    assert fresh.time == 1.0 and fresh.k_eff == k1
    assert np.array_equal(fresh.power_density(), q1)
