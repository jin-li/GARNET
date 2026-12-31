"""Time-march contracts of the 2026-12-15 code review (garnet.time_march,
garnet.transient, garnet._model_support): quick CPU checks.

1. Step ends on events (review 2.1). A fixed march matched the restart
   times to its step ends with ``isclose`` but never moved the ends onto
   them, and only diffusion received exact targets: with ``dt = 2 ms`` the
   ninth step ended at ``9 * 0.002 = 0.018000000000000002``, past an event
   at 0.018, so a ``problem_at`` testing ``t > t_event`` gave that step the
   post-event data. Now :func:`garnet.time_march.fixed_schedule` snaps the
   matching ends onto the events and :func:`~garnet.time_march.march` passes
   them as ``to=`` to every stepper whose ``advance`` takes it.
2. A graded start with ``event_times`` (review 1.3): ``transient_schedule``
   split the steps into a list of widths, which the graded schedule
   refused ("a graded start-up needs a scalar dt"). The scalar ``dt`` now
   reaches :func:`~garnet.timescheme.graded_bdf_widths`, which grades again
   after each event.
3. One width rule for the theta-method / Crank-Nicolson (review section 5):
   any width schedule, as SP_N and S_N already did (``ThetaMethod``
   rescales its carried half on a width change). Diffusion refused CN with
   events even on the grid ``k dt``; such events now keep the scalar
   ``dt``, so diffusion CN with on-grid events runs. Diffusion CN on
   non-uniform widths runs too since the refusal in
   ``garnet/diffusion_stepper.py`` (``DiffusionDriverStepper.advance``) went
   (2026-12-16, W2-F1; tests/verification/test_review_cn_widths.py).
4. Adaptive BDF retries a trial step whose fixed point does not converge
   (:class:`garnet.transient.StepNotConverged`) at half the width, down to
   ``min_dt``, instead of aborting the run (review section 3).

Breaks checked on 2026-12-16 (each fix undone alone in memory, the module
run): listed in each test's docstring.
"""

import numpy as np
import pytest

from garnet import (SN, AdaptiveBDF, Grid, Kinetics, Material, Model, TimeControl,
                    TransientSolver)
from garnet.time_march import AdaptiveMarch, adaptive_march, fixed_schedule
from garnet.timescheme import make_time_scheme
from garnet.transient import StepNotConverged

_S0, _SA = np.array([[0.18, 0.04], [0.007, 0.27]]), np.array([0.08, 0.11])
_TOTAL = _SA + _S0.sum(axis=1)
FUEL = Material(name="fuel", diffusion=1.0 / (3.0 * _TOTAL), sigma_a=_SA,
                nu_sigma_f=[0.02, 0.04], sigma_s=_S0, total=_TOTAL, chi=[0.7, 0.3])
HOT = FUEL.replace(name="fuel", sigma_a=_SA * np.array([1.0, 0.999]))
COLD = FUEL.replace(name="fuel", sigma_a=_SA * np.array([1.0, 1.003]))
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
#: 9 * 0.002 = 0.018000000000000002 > 0.018: the ninth step end misses the
#: event by the last bit unless it is snapped
T, DT, T_EVENT = 0.02, 0.002, 0.018
METHODS = ["diffusion", "sp3", "sn"]


def _model(method):
    """A 2-D Model (4 x 4, 20 cm, vacuum) and the method's keywords."""
    model = (Model(size=(20.0, 20.0), cells=(4, 4)).fill(FUEL).set_boundary("vacuum")
             .set_kinetics(KIN))
    return model, (dict(transport=SN(n_polar=2, n_azi=4)) if method == "sn" else {})


def _materials_at(strict, seen=None):
    """HOT until T_EVENT, COLD after; ``strict``: ``t > T_EVENT`` is the
    post-event side (the contract), else a 1e-12 relative slack (what the
    tests used to need)."""
    def materials_at(t):
        if seen is not None:
            seen.append(t)
        if t <= 0:
            return {}
        post = t > T_EVENT if strict else t > T_EVENT * (1 + 1e-12)
        return {"fuel": COLD if post else HOT}
    return materials_at


# ------------------------------------------------------ 1. step ends on events
def test_fixed_schedule_snaps_step_ends_onto_restart_and_alignment_times():
    """The returned targets hold the events exactly; the widths stay as
    scheduled (one width: the constant-width tables still apply).

    Break (2026-12-16, the snapping removed in memory: targets as
    _step_schedule returns them, ``to=`` for exact_targets steppers only, as
    before): fails, targets[8] == 0.018000000000000002."""
    bdf2 = make_time_scheme("bdf2")
    widths, restarts, targets = fixed_schedule(T, DT, scheme=bdf2, restart_times=[T_EVENT],
                                               with_targets=True)
    assert 9 * DT != T_EVENT                         # the case this is about
    assert targets[8] == T_EVENT and restarts == {9}
    assert np.unique(widths).tolist() == [DT]
    # alignment times are stops too
    _, _, targets = fixed_schedule(T, DT, scheme=bdf2, align_times=[T_EVENT],
                                   with_targets=True)
    assert targets[8] == T_EVENT
    # a graded start: the segment ends sum to the event only to rounding
    bdf3 = make_time_scheme("bdf3")
    widths, restarts, targets = fixed_schedule(T, DT, scheme=bdf3, restart_times=[0.0123],
                                               startup="graded", with_targets=True)
    k = int(np.argmin(np.abs(targets - 0.0123)))
    assert targets[k] == 0.0123 and restarts == {k + 1}
    assert widths[k + 1] < 0.5 * DT                  # graded again after the event


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("how", ["event_times", "bdf_restart_times"])
def test_the_step_ending_on_an_event_reads_the_pre_event_problem(method, how):
    """The step meant to end on the event ends on it exactly, so a strict
    ``t > t_event`` and the old 1e-12 slack give the same transient, bit for
    bit; the step leaving the event restarts (BDF1), the one ending on it
    keeps BDF2.

    Before the fix (2026-12-16, the code at 4ed5bf8): through
    ``bdf_restart_times`` the step ended at 0.018000000000000002 for every
    method and P(T) read 0.8947 / 0.8945 / 0.8919 (diffusion / sp3 / sn)
    strict against 0.9450 / 0.9454 / 0.9415 with the slack.
    Break (2026-12-16, the same break as above): all six cases fail (no
    step end at 0.018 exactly)."""
    model, kw = _model(method)
    runs, seen = {}, []
    for strict in (True, False):
        runs[strict] = model.transient(
            T, DT, method=method, materials_at=_materials_at(strict, seen if strict else None),
            device="cpu", time=TimeControl(scheme="bdf2"), **{how: [T_EVENT]}, **kw)
    strict = runs[True]
    times = np.asarray(strict.times)
    assert T_EVENT in times.tolist()
    assert not np.any((np.asarray(seen) > T_EVENT) & (np.asarray(seen) < T_EVENT + 1e-9))
    k = int(np.flatnonzero(times == T_EVENT)[0])     # times[0] = 0
    assert strict.time_orders[k - 1] == 2 and strict.time_orders[k] == 1
    np.testing.assert_array_equal(strict.power, runs[False].power)


# ---------------------------------------------- 2. graded start with events
@pytest.mark.parametrize("method", METHODS)
def test_graded_start_combines_with_event_times(method):
    """BDF3 graded from t = 0 and again after the event, which is a step end
    (exactly) where the history restarts. It raised "a graded start-up needs
    a scalar dt" for every method.

    Break (2026-12-16, transient_schedule's graded early return removed in
    memory): the three cases fail with that ValueError."""
    model, kw = _model(method)
    t_event = 0.0123                                  # off the grid k dt
    result = model.transient(T, DT, method=method, materials_at=_materials_at(True),
                             device="cpu", event_times=[t_event],
                             time=TimeControl(scheme="bdf3", startup="graded"), **kw)
    times = np.asarray(result.times)
    widths = np.diff(times)
    k = int(np.flatnonzero(times == t_event)[0])
    assert widths[0] < 0.5 * DT and widths[k] < 0.5 * DT     # graded twice
    assert result.time_orders[0] == 1 and result.time_orders[k] == 1
    assert max(result.time_orders) == 3
    assert times[-1] == pytest.approx(T, rel=1e-12)


# ------------------------------------------------- 3. one theta width rule
def test_crank_nicolson_with_on_grid_events_runs_for_diffusion():
    """Events on the grid k dt keep the scalar dt (no width changes), so
    diffusion CN takes them like SP_N and S_N; it equals the same march
    given ``bdf_restart_times``.

    Break (2026-12-16, the on-grid early return of transient_schedule
    removed in memory): fails with NotImplementedError "explicit nonuniform
    steps currently support BDF and FTM schemes only" (diffusion_stepper);
    with the snapping break above, fails on the event not being a step end."""
    model, _ = _model("diffusion")
    cn = TimeControl(scheme="crank-nicolson")
    events = model.transient(T, DT, materials_at=_materials_at(True), device="cpu",
                             event_times=[T_EVENT], time=cn)
    restarts = model.transient(T, DT, materials_at=_materials_at(True), device="cpu",
                               bdf_restart_times=[T_EVENT], time=cn)
    np.testing.assert_array_equal(events.power, restarts.power)
    assert T_EVENT in np.asarray(events.times).tolist()


@pytest.mark.parametrize("method", ["sp3", "sn"])
def test_crank_nicolson_takes_split_steps_on_transport(method):
    """The rule for every method: the theta-method on any widths. SP_N and
    S_N take the steps split at an off-grid event (diffusion: pending the
    diffusion_stepper refusal, see the module docstring). Unchanged
    behaviour, recorded as the rule.

    Break (2026-12-16, ThetaMethod.prepare_step made to refuse a width
    change in memory): both cases fail with that refusal."""
    model, kw = _model(method)
    result = model.transient(T, DT, method=method, materials_at=_materials_at(True),
                             device="cpu", event_times=[0.0123],
                             time=TimeControl(scheme="crank-nicolson"), **kw)
    assert 0.0123 in np.asarray(result.times).tolist()
    assert result.power[-1] < result.power[np.flatnonzero(np.asarray(result.times) == 0.0123)[0]]


# ------------------------------------- 4. adaptive retry of unconverged steps
GRID = Grid(shape=(2, 2, 1), size=(10.0, 10.0, 1.0))
ONE = Material(name="1g", diffusion=[1.3], sigma_a=[0.030], nu_sigma_f=[0.035])
STEP = ONE.replace(name="1g", sigma_a=[0.030 - 0.00012])
KIN1 = Kinetics(velocities=[2.2e5], beta=[0.00025, 0.0016, 0.0014, 0.003, 0.0009, 0.0003],
                decay=[0.0127, 0.0317, 0.115, 0.311, 1.4, 3.87])


_SENTINEL_SWEEPS = 12345      # no real step reports this count


class _Flaky:
    """A stepper whose steps wider than ``limit`` do not converge: the step
    runs (its state is changed, as a real failure leaves it) and then
    raises StepNotConverged."""

    def __init__(self, inner, limit):
        self.inner, self.limit, self.failures = inner, limit, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def advance(self, h, *, to=None):
        info = self.inner.advance(h, to=to)
        if h > self.limit:
            self.failures += 1
            raise StepNotConverged(f"test: step of {h:g} s did not converge", t=to,
                                   sweeps=_SENTINEL_SWEEPS)
        return info


def _diffusion_stepper():
    from garnet.diffusion_stepper import DiffusionDriverStepper

    solver = TransientSolver(GRID, lambda t: ([ONE if t <= 0 else STEP], None), KIN1,
                             bc="reflective", device="cpu")
    return DiffusionDriverStepper(solver, dict(tol_step=1e-12, step_solver="monolithic",
                                               time_scheme="bdf2",
                                               multigroup_kwargs={"rtol": 1e-13}))


def test_adaptive_bdf_retries_a_step_that_does_not_converge():
    """Trials wider than 2 ms fail; the march halves them, restores the
    stepper as for a rejection, and completes: every accepted width <= 2 ms,
    each failure recorded as a rejection with an infinite error, P(T) within
    the error control of the same march capped at max_dt = 2 ms.

    Break (2026-12-16, ``_retry_unconverged`` made to re-raise in memory):
    fails with StepNotConverged "test: step of 0.02 s did not converge"."""
    t_end, controls = 0.1, {"rtol": 1e-4}
    flaky = _Flaky(_diffusion_stepper(), limit=2e-3)
    result = adaptive_march(flaky, t_end, 0.02, controls)
    assert flaky.failures >= 1
    assert result.times[-1] == pytest.approx(t_end, rel=1e-12)
    assert max(result.step_widths) <= 2e-3
    assert int(np.sum(np.isinf(result.rejected_errors))) == flaky.failures
    assert result.rejected_step_iterations.count(_SENTINEL_SWEEPS) == flaky.failures
    capped = adaptive_march(_diffusion_stepper(), t_end, 2e-3, dict(controls, max_dt=2e-3))
    assert result.power[-1] == pytest.approx(capped.power[-1], rel=1e-3)


def test_adaptive_bdf_unconverged_at_min_dt_raises_clearly():
    """Below min_dt no retry is left: a RuntimeError naming min_dt, caused
    by the step's own StepNotConverged.

    Break (2026-12-16, the min_dt floor removed from ``_retry_unconverged``
    in memory): the march retries at min_dt until max_rejections; fails on
    the match ("adaptive BDF exceeded 50 ..."). With the retry made to
    re-raise: fails on the match ("test: step of 0.001 s did not
    converge")."""
    flaky = _Flaky(_diffusion_stepper(), limit=1e-9)
    march = AdaptiveMarch(flaky, 0.1, 1e-3, {"rtol": 1e-4, "min_dt": 1e-4,
                                             "max_rejections": 50})
    with pytest.raises(RuntimeError, match="did not converge even at min_dt") as error:
        march.advance_to(0.1)
    assert isinstance(error.value.__cause__, StepNotConverged)
