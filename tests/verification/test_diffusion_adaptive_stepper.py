"""Adaptive diffusion transients through DiffusionTransientStepper: coupling
windows over adaptive BDF and adaptive FTM.

A coupling host advances in windows; the adaptive controller keeps choosing
its own widths inside a window and lands exactly on the window end (the
window end is one more stop for the controller, like an alignment time).
So:

* the stepper advancing window by window equals TransientSolver.solve with
  ``step_alignment_times`` at the window ends, bit for bit (same stops, same
  controller decisions, same rejections);
* rollback over windows: 2 windows, checkpoint, 2 windows with DIFFERENT
  materials, restore, 2 windows == 4 uninterrupted windows, bit for bit --
  including the controller state (the next proposed width, the rejection
  streak, the order selection) and the BDF / FTM histories;
* implicit coupling per window (Picard, every iteration restored) == a plain
  windowed march fed the accepted inputs, bit for bit.

Adaptive BDF restarts its history at every window start by default
(``restart_windows``): partner fields are held per window, so the cross
sections jump at window starts, and a BDF error estimate across a jump
fails at any width (checked below). The windowed march then equals solve
with ``bdf_restart_times`` at the window ends; without restarts (or for
adaptive FTM, whose step doubling needs none) it equals solve with
``step_alignment_times`` there.

Problem: test_spn_rollback's two-group fuel / reflector core (two delayed
families). Measured 2026-12-03 (CPU; results/diffusion-refactor/
adaptive_stepper_margins.py): 4 windows of 10 ms take 80 / 67 / 62 adaptive
steps with 21 / 24 / 7 rejections (BDF2 / BDF3 automatic order 1-3 / FTM2);
all identities exactly 0. Broken (the proposed width not rolled back): the
steps land elsewhere, P(end) 1.1e-6 off; coupled windows with the first
iteration's inputs instead take a different step sequence altogether.
"""

import numpy as np
import pytest

import test_spn_rollback as R
from test_diffusion_rollback import _distance, _solver
from garnet.diffusion_stepper import DiffusionTransientStepper

WINDOW, N_WINDOWS = 0.01, 4
T_END = 0.08                      # the coupled run's horizon (beyond the windows used)
MODES = {
    "bdf3-auto": dict(time_scheme="bdf3", step_solver="monolithic",
                      adaptive_bdf=dict(rtol=1e-4, min_dt=1e-6, automatic_order=True)),
    "bdf2": dict(time_scheme="bdf2", step_solver="monolithic",
                 adaptive_bdf=dict(rtol=1e-4, min_dt=1e-6)),
    "ftm2": dict(time_scheme="ftm2", step_solver="monolithic",
                 adaptive_ftm=dict(rtol=1e-4, min_dt=1e-9)),
}
OPTS = dict(tol_step=1e-10, steady_kwargs=R.STEADY)


def _stepper(mode, problem=R._step_problem, **kw):
    s, mmap = _solver()
    st = DiffusionTransientStepper(s, t_end=T_END, **kw, **OPTS, **MODES[mode])
    st.set_problem(lambda t, inputs: problem(t, inputs, mmap), with_inputs=True)
    return st


def _windows(st, n):
    st.initialize(WINDOW)
    for _ in range(n):
        st.advance(WINDOW)
    return st


@pytest.mark.parametrize("mode,restart", [(m, None) for m in sorted(MODES)]
                         + [("bdf2", False)])
def test_windows_equal_solve_with_stops_at_the_window_ends(mode, restart):
    """Window ends are stops: alignment times, or restart events where the
    stepper restarts the BDF history (the adaptive-BDF default)."""
    st = _windows(_stepper(mode, restart_windows=restart), N_WINDOWS)
    assert st.time == pytest.approx(N_WINDOWS * WINDOW, abs=1e-15)
    s, mmap = _solver()
    s.problem_at = lambda t: R._step_problem(t, {}, mmap)
    ends = [k * WINDOW for k in range(1, N_WINDOWS)]
    stops = (dict(bdf_restart_times=ends) if st.restart_windows
             else dict(step_alignment_times=ends))
    ref = s.solve(t_end=N_WINDOWS * WINDOW, dt=WINDOW, **stops, **OPTS, **MODES[mode])
    got = st.result()
    assert np.array_equal(got.times, ref.times)
    assert np.array_equal(got.power, ref.power)
    assert got.rejected_steps == ref.rejected_steps
    assert got.time_orders == ref.time_orders
    assert len(got.times) > N_WINDOWS + 1          # several adaptive steps per window


@pytest.mark.parametrize("mode", sorted(MODES))
def test_rollback_over_windows_reproduces_the_uninterrupted_march(mode):
    st = _stepper(mode)
    st.initialize(WINDOW)
    for _ in range(2):
        st.advance(WINDOW)
    snap = st.save_state()
    st.set_input("wrong", [1.0])
    for _ in range(2):
        st.advance(WINDOW)
    st.restore_state(snap)
    for _ in range(2):
        st.advance(WINDOW)
    plain = _windows(_stepper(mode), 4)
    assert _distance(st, plain) == 0.0
    assert st.result().rejected_steps == plain.result().rejected_steps


def test_broken_restore_without_the_controller_state_misses():
    """The proposed next width not rolled back: the restored march starts
    the next window with the discarded branch's step size."""
    st = _stepper("bdf2")
    st.initialize(WINDOW)
    for _ in range(2):
        st.advance(WINDOW)
    snap = st.save_state()
    st.set_input("wrong", [1.0])
    for _ in range(2):
        st.advance(WINDOW)
    # the controller (garnet.time_march.AdaptiveMarch since 2026-12-11, the
    # loop's own retired) keeps the discarded branch's proposed width
    held = st._window._march.next_width
    st.restore_state(snap)
    st._window._march.next_width = held
    for _ in range(2):
        st.advance(WINDOW)
    plain = _windows(_stepper("bdf2"), 4)
    assert not np.array_equal(st.result().times, plain.result().times)


def _coupled(mode, its=3, n=3):
    st = _stepper(mode, R._feedback_problem)
    st.initialize(WINDOW)
    tf, accepted = np.array([R.T_FUEL0]), []
    for _ in range(n):
        snap = st.save_state()
        x = tf
        for k in range(its):
            if k:
                st.restore_state(snap)
            used = x
            st.set_input("tf", x)
            st.advance(WINDOW)
            x = R._lumped(st, tf, WINDOW)
        accepted.append(used)
        tf = x
    return st, accepted


@pytest.mark.parametrize("mode", ["bdf2", "ftm2"])
def test_implicit_coupling_per_window_equals_a_plain_windowed_march(mode):
    coupled, accepted = _coupled(mode)
    plain = _stepper(mode, R._feedback_problem)
    plain.initialize(WINDOW)
    for x in accepted:
        plain.set_input("tf", x)
        plain.advance(WINDOW)
    assert _distance(coupled, plain) == 0.0


def test_without_window_restarts_a_jump_at_a_window_start_defeats_adaptive_bdf():
    """Why the restart is the adaptive-BDF default: the cross sections jump
    at a window start (here the discarded branch's materials), and the BDF
    error estimate across the jump exceeds one at any width."""
    st = _stepper("bdf2", restart_windows=False)
    st.initialize(WINDOW)
    st.advance(WINDOW)
    st.set_input("wrong", [1.0])
    with pytest.raises(RuntimeError, match="exceeds one at min_dt"):
        st.advance(WINDOW)
    ok = _stepper("bdf2")
    ok.initialize(WINDOW)
    ok.advance(WINDOW)
    ok.set_input("wrong", [1.0])
    ok.advance(WINDOW)


def test_adaptive_needs_the_horizon_and_stays_inside_it():
    s, _ = _solver()
    with pytest.raises(ValueError, match="t_end"):
        DiffusionTransientStepper(s, **MODES["bdf2"])
    st = _stepper("bdf2")
    st.initialize(WINDOW)
    with pytest.raises(ValueError, match="horizon"):
        st.advance(2 * T_END)
