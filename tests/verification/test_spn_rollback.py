"""Checkpoint / rollback of the SPN-family transient (SDPNTransientStepper):
SP1 (= P1 / diffusion kinetics), SP3, SDP3; Cartesian and r-z.

The same identities as tests/verification/test_sn_rollback.py, on a tiny
two-group fuel / reflector core with two delayed families (per-family delayed
spectra):

* rollback: 2 steps, checkpoint, 2 steps with DIFFERENT materials, restore,
  2 steps == 4 uninterrupted steps, bit for bit (times, power, flux,
  precursors);
* implicit coupling in every step: each step iterated (Picard) with cross
  sections from a lumped fuel temperature driven by the power, every
  iteration restored to the step's checkpoint == a plain march fed the
  accepted iterations' inputs, bit for bit;
* serialized checkpoints restart a fresh stepper bit for bit;
* backward Euler accepts any width; on a repeated non-uniform width pattern
  the error against a fine uniform reference is first order.

TransientSDPNSolver.solve itself is the stepper's constant-width march
(results/kinetics-stepper/sdpn_snapshot.py: 100/100 arrays of 20 SDPN / SPN
configurations bit-identical to the former loop).

Measured 2026-12-03 (CPU, SP3 Cartesian; results/kinetics-stepper/
spn_rollback_margins.py): the identities hold at exactly 0 on all six
solver / geometry cases. Broken, one entry not restored: precursors 2.6e-2,
moment state U 2.4, clock 2.0e-2; the fission source S is only the next
step's warm start (9.6e-9: exactness lost, not accuracy). Since the time
schemes (2026-12-09) the step's history lives in the scheme (the carried U):
not restoring it misses by 2.4, while ``_U`` itself is now only the warm
start, like S (2.5e-9). Operators compared
with the restored problem instead of what they hold: 8.2. Coupled steps:
the first iteration's inputs instead of the accepted ones 0.46; precursors
not restored 0.42. Variable widths: error ratio 2.13 on halving (first
order); operators kept at the first width 1.26.
"""

import numpy as np
import pytest

from garnet import Grid, Kinetics, Material
from garnet.backend import asnumpy
from garnet.spn_stepper import SDPNTransientStepper
from garnet.transient import TransientSDPNSolver, TransientSPNSolver

FUEL_KW = dict(diffusion=[1.4, 0.4], nu_sigma_f=[0.007, 0.135], chi=[0.97, 0.03],
               sigma_s=[[0.0, 0.018], [0.0005, 0.0]])
FUEL = Material(name="fuel", sigma_a=[0.010, 0.08], **FUEL_KW)
HOT = Material(name="fuel+", sigma_a=[0.010, 0.0795], **FUEL_KW)
WRONG = Material(name="fuel-", sigma_a=[0.010, 0.0810], **FUEL_KW)
REFL = Material(name="refl", diffusion=[1.2, 0.2], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
N = 6
BC = [("reflective", "vacuum"), "reflective", ("reflective", "vacuum")]
KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
               chi_delayed=np.array([[0.7, 0.3], [0.5, 0.5]]))
STEADY = dict(tol_k=1e-11, tol_source=1e-10)
DT = 0.01


def _grid(geometry):
    kw = {} if geometry == "cartesian" else dict(geometry="cylindrical")
    grid = Grid(shape=(N, 1, N), size=(60.0, 1.0, 60.0), **kw)
    mmap = np.ones(grid.shape, dtype=np.int32)
    mmap[0:4, :, 0:4] = 0
    return grid, mmap


SOLVERS = {"sp1": (TransientSPNSolver, dict(order=0)),
           "sp3": (TransientSPNSolver, dict(order=1)),
           "sdp3": (TransientSDPNSolver, dict(order=3))}
CASES = [(s, g) for s in SOLVERS for g in ("cartesian", "cylindrical")]


def _stepper(solver, geometry, problem):
    grid, mmap = _grid(geometry)
    cls, kw = SOLVERS[solver]
    st = SDPNTransientStepper(cls(grid, None, KIN, bc=BC, device="cpu", **kw),
                              tol_step=1e-10, steady_kwargs=STEADY)
    st.set_problem(lambda t, inputs: problem(t, inputs, mmap), with_inputs=True)
    return st


_STEP = ([FUEL, REFL], [HOT, REFL], [WRONG, REFL])


def _step_problem(t, inputs, mmap):
    """Cached lists (the operators are rebuilt only when they change);
    ``inputs["wrong"]`` = the discarded branch's materials."""
    if "wrong" in inputs:
        return _STEP[2], mmap
    return (_STEP[0] if t <= 0 else _STEP[1]), mmap


def _distance(a, b):
    ra, rb = a.result(), b.result()
    if len(ra.power) != len(rb.power):
        return np.inf
    return max(float(np.max(np.abs(ra.times - rb.times))),
               float(np.max(np.abs(ra.power - rb.power))),
               float(np.max(np.abs(asnumpy(ra.flux) - asnumpy(rb.flux)))),
               float(np.max(np.abs(asnumpy(ra.precursors) - asnumpy(rb.precursors)))))


def _march(st, n, dt=DT):
    st.initialize(dt)
    for _ in range(n):
        st.advance(dt)
    return st


def _march_with_rollback(st, restore=None):
    st.initialize(DT)
    for _ in range(2):
        st.advance(DT)
    snap = st.save_state()
    st.set_input("wrong", [1.0])
    for _ in range(2):
        st.advance(DT)
    (restore or (lambda s, x: s.restore_state(x)))(st, snap)
    for _ in range(2):
        st.advance(DT)
    return st


@pytest.mark.parametrize("solver,geometry", CASES)
def test_rollback_reproduces_the_uninterrupted_march(solver, geometry):
    rolled = _march_with_rollback(_stepper(solver, geometry, _step_problem))
    plain = _march(_stepper(solver, geometry, _step_problem), 4)
    assert rolled.time == plain.time == pytest.approx(4 * DT)
    assert _distance(rolled, plain) == 0.0


def _restore_but(*keys):
    def restore(st, snap):
        kept = {k: getattr(st, k) for k in keys}
        st.restore_state(snap)
        for k, v in kept.items():
            setattr(st, k, v)
    return restore


@pytest.mark.parametrize("keys,margin", [(("_C_hist",), 1e-6), (("_scheme",), 1e-6),
                                         (("_t", "_n"), 1e-3)])
def test_broken_restore_of_one_state_entry_misses(keys, margin):
    rolled = _march_with_rollback(_stepper("sp3", "cartesian", _step_problem),
                                  restore=_restore_but(*keys))
    plain = _march(_stepper("sp3", "cartesian", _step_problem), 4)
    assert _distance(rolled, plain) > margin


def test_broken_operator_resync_keeps_the_discarded_materials(monkeypatch):
    """The operators compared with the restored problem instead of what they
    hold: after the rollback they keep the discarded branch's materials."""
    orig = SDPNTransientStepper._sync

    def stale(self, prob, dt, n, scheme):
        self._ops_prob = prob if "wrong" not in self.inputs else self._ops_prob
        return orig(self, prob, dt, n, scheme)
    monkeypatch.setattr(SDPNTransientStepper, "_sync", stale)
    rolled = _march_with_rollback(_stepper("sp3", "cartesian", _step_problem))
    monkeypatch.setattr(SDPNTransientStepper, "_sync", orig)
    plain = _march(_stepper("sp3", "cartesian", _step_problem), 4)
    assert _distance(rolled, plain) > 1e-3


# ---- implicit coupling inside every step ----------------------------------------------
T_FUEL0, ALPHA, HEAT, COOL = 900.0, 4e-6, 400.0, 2.0


def _feedback_problem(t, inputs, mmap):
    """Fuel thermal absorption from a lumped fuel temperature (new objects at
    every call: the operators are rebuilt at every coupling iteration)."""
    tf = float(inputs["tf"][0]) if "tf" in inputs else T_FUEL0
    da = (-5e-4 if t > 0 else 0.0) + ALPHA * (tf - T_FUEL0)
    return [Material(name="fuel~", sigma_a=[0.010, 0.08 + da], **FUEL_KW), REFL], mmap


def _lumped(st, tf_start, dt):
    return np.array([(tf_start[0] / dt + HEAT * (st.power - 1.0) + COOL * T_FUEL0)
                     / (1.0 / dt + COOL)])


def _coupled(solver, geometry, its=4, n_steps=4, restore=None):
    st = _stepper(solver, geometry, _feedback_problem)
    st.initialize(DT)
    restore = restore or (lambda s, x: s.restore_state(x))
    tf, accepted = np.array([T_FUEL0]), []
    for _ in range(n_steps):
        snap = st.save_state()
        x = tf
        for k in range(its):
            if k:
                restore(st, snap)
            used = x
            st.set_input("tf", x)
            st.advance(DT)
            x = _lumped(st, tf, DT)
        accepted.append(used)
        tf = x
    return st, accepted


def _plain_with(solver, geometry, inputs):
    st = _stepper(solver, geometry, _feedback_problem)
    st.initialize(DT)
    for x in inputs:
        st.set_input("tf", x)
        st.advance(DT)
    return st


@pytest.mark.parametrize("solver,geometry", CASES)
def test_implicit_coupling_in_every_step_equals_a_plain_march(solver, geometry):
    coupled, accepted = _coupled(solver, geometry)
    assert _distance(coupled, _plain_with(solver, geometry, accepted)) == 0.0
    # the iterations changed the cross sections, and the step with them
    first, _ = _coupled(solver, geometry, its=1)
    assert _distance(first, _plain_with(solver, geometry, accepted)) > 1e-6


def test_broken_restore_in_the_coupled_steps_misses():
    coupled, accepted = _coupled("sp3", "cartesian", restore=_restore_but("_C_hist"))
    assert _distance(coupled, _plain_with("sp3", "cartesian", accepted)) > 1e-8


@pytest.mark.parametrize("solver,geometry", CASES)
def test_serialized_checkpoint_restarts_a_fresh_stepper(solver, geometry):
    first = _march(_stepper(solver, geometry, _step_problem), 2)
    data = first.state_to_bytes()
    first.advance(DT)
    fresh = _stepper(solver, geometry, _step_problem)
    fresh.initialize(DT)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(DT)
    assert _distance(fresh, first) == 0.0


def test_broken_serialization_without_precursors_misses():
    first = _march(_stepper("sp3", "cartesian", _step_problem), 2)
    snap = first.save_state()
    snap["_C_hist"] = [[c * 0.0 for c in snap["_C_hist"][0]]] + snap["_C_hist"][1:]
    data = first.state_to_bytes(snap)
    first.advance(DT)
    fresh = _stepper("sp3", "cartesian", _step_problem)
    fresh.initialize(DT)
    fresh.restore_state(fresh.state_from_bytes(data))
    fresh.advance(DT)
    assert _distance(fresh, first) > 1e-3


# ---- variable widths ---------------------------------------------------------------------
PATTERN = np.array([1.0, 1.6, 0.7, 1.3])


def _final_power(widths, rebuild_on_width=True, monkeypatch=None):
    st = _stepper("sp3", "cartesian", _step_problem)
    if not rebuild_on_width:
        orig = SDPNTransientStepper._sync

        def frozen(self, prob, dt, n, scheme):
            held = self._ops_key[0] if self._ops_key is not None else dt
            return orig(self, prob, held, n, scheme)
        monkeypatch.setattr(SDPNTransientStepper, "_sync", frozen)
    st.initialize(widths[0])
    for w in widths:
        st.advance(float(w))
    return st.power, st.time


def _be_error_ratio(**kw):
    """Error at mean width h and h/2 (the pattern tiled 3 and 6 times, to
    t = 12 h) against a uniform march at h/16."""
    h = 0.004
    t_end = 12 * h
    ref, t_ref = _final_power([h / 16] * 192)
    errs = []
    for k in (1, 2):
        widths = np.tile(PATTERN * h / k / PATTERN.mean(), 3 * k)
        p, t = _final_power(widths, **kw)
        assert t == pytest.approx(t_ref) == pytest.approx(t_end)
        errs.append(abs(p - ref))
    return errs[0] / errs[1]


def test_variable_width_backward_euler_converges_at_first_order():
    assert 1.8 < _be_error_ratio() < 2.3


def test_broken_operators_not_rebuilt_on_a_width_change_do_not_converge(monkeypatch):
    """The time shift theta = 1/(v dt) kept from the first width: the scheme
    is no longer consistent and the halving does not halve the error."""
    assert not 1.8 < _be_error_ratio(rebuild_on_width=False, monkeypatch=monkeypatch) < 2.3
