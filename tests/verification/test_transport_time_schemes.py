"""The time schemes of the transport transients (plan T1/T2, "one set of
time-integration schemes for every method"): SP_N/SDP_N and S_N with BDF,
Crank-Nicolson and theta, variable widths, restarts at events and the graded
BDF start, marched by garnet.time_march.

References, all independent of the code under test:

* the exact infinite-medium kinetics of test_kinetics_reference.py (expm for
  steps, a tight Radau solve for the ramp). A reflective homogeneous core
  stays flat, so SP_N/SDP_N reduce to the same ODEs;
* the diffusion transient on its own loop: SP1 through the SP_N moment
  machinery is diffusion kinetics, so on the same problem and scheme the two
  drivers must agree to the step tolerance;
* self-convergence (observed order) on a heterogeneous core, where the
  higher moments and the angular flux carry history.

Measured (CPU, 2026-12-09; results/time-unify/t1_*.py):

* infinite-medium ramp, SP1 = SP3 = SDP3 = diffusion's own numbers: BDF2
  1.203e-4, 3.069e-5, 7.753e-6 (order 1.98); CN 2.576e-5, 6.441e-6,
  1.610e-6 (2.00). SP1 against the diffusion loop: 7e-13 (BDF2, BDF3, CN);
* heterogeneous SP3/SDP3 (2 groups, vacuum): BDF2 order 1.98, CN 2.07.
  Broken, the higher moments without history: CN stops converging (order
  -0.43), BDF2 drops to 1.76;
* BDF2 restart at an interior event: 3.74e-5, 8.63e-6, 2.07e-6 (2.06),
  diffusion's own numbers; broken, no restart: order 0.98;
* CN across a step event (one backward-Euler step at the restart): order
  1.98; broken, no restart: 1.00. Diffusion re-seeds F^n instead (3.31e-5
  against 4.90e-5 at T/80, both second order);
* CN on a repeated non-uniform width pattern: order 2.00; broken, the
  carried half not rescaled to the new width: order 1.00;
* adaptive BDF (T3): SP1 on garnet.time_march takes the diffusion loop's
  steps (widths to 8e-10, P(T) to 4e-12, same rejections and orders, also
  with automatic order and across an event). The startup predictor gives a
  second-order first defect (SP3 1.97, S_N 1.98); broken, order 0.97, and
  the H12 fast-neutron step fails at min_dt as before the audit fix.
"""

import numpy as np
import pytest
from scipy.linalg import expm

import test_kinetics_reference as R
from garnet import (Grid, Kinetics, Material, Model, SN, TimeControl, TransientSNSolver,
                    TransientSPNSolver, TransientSDPNSolver)
from garnet.spn_stepper import SDPNTransientStepper
from garnet.timescheme import ThetaMethod

T = R.T_END
STEADY = dict(tol_k=1e-13, tol_source=1e-12)
SOLVERS = {"sp1": (TransientSPNSolver, dict(order=0)),
           "sp3": (TransientSPNSolver, dict(order=1)),
           "sdp3": (TransientSDPNSolver, dict(order=3))}


def _spn(name, problem_at, kinetics=R.KIN, grid=R.GRID, bc="reflective"):
    cls, kw = SOLVERS[name]
    return cls(grid, problem_at, kinetics, bc=bc, device="cpu", **kw)


def _solve(name, problem_at, dt, scheme, **kw):
    return _spn(name, problem_at).solve(t_end=T, dt=dt, tol_step=1e-12, time_scheme=scheme,
                                        steady_kwargs=STEADY, **kw)


def _order(errors):
    return float(np.log2(errors[-2] / errors[-1]))


# ------------------------------------------------- exact infinite-medium kinetics
@pytest.mark.parametrize("name", ["sp1", "sp3", "sdp3"])
@pytest.mark.parametrize("scheme,errors", [
    ("bdf2", (1.203e-4, 3.069e-5, 7.753e-6)),
    ("crank-nicolson", (2.576e-5, 6.441e-6, 1.610e-6))])
def test_ramp_errors_are_the_diffusion_transients(name, scheme, errors):
    got = [abs(_solve(name, R._ramp_problem(), T / n, scheme).power[-1]
               / R.RAMP_REFERENCE - 1.0) for n in (40, 80, 160)]
    np.testing.assert_allclose(got, errors, rtol=2e-3)
    assert _order(got) == pytest.approx(2.0, abs=0.05)


@pytest.mark.parametrize("scheme", ["bdf2", "bdf3", "crank-nicolson"])
def test_sp1_equals_the_diffusion_loop(scheme):
    diffusion = R._solve(R._ramp_problem(), dt=T / 80, time_scheme=scheme)
    sp1 = _solve("sp1", R._ramp_problem(), T / 80, scheme)
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=0, atol=1e-10)


def test_two_group_bdf2_with_per_family_delayed_spectra():
    kinetics = Kinetics(velocities=[1e7, 3e5], beta=[0.0025, 0.004], decay=[0.03, 0.3],
                        chi_delayed=[[0.7, 0.3], [0.5, 0.5]])
    base, perturbed = R._two_group(), R._two_group(0.0004)
    for name in ("sp3", "sdp3"):
        result = _spn(name, R._step_problem(base, perturbed), kinetics).solve(
            t_end=T, dt=T / 80, tol_step=1e-12, time_scheme="bdf2", steady_kwargs=STEADY)
        reference = R._step_reference(base, perturbed, kinetics, result.times)
        assert result.power[-1] == pytest.approx(reference[-1], rel=1.5e-6)   # 2.25e-7


# ------------------------------------------- heterogeneous core: moments carry history
_HET_KW = dict(diffusion=[1.4, 0.4], nu_sigma_f=[0.007, 0.135], chi=[0.97, 0.03],
               sigma_s=[[0.0, 0.018], [0.0005, 0.0]])
_HET_REFL = Material(name="refl", diffusion=[1.2, 0.2], sigma_a=[0.001, 0.02],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
_HET_KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                    chi_delayed=np.array([[0.7, 0.3], [0.5, 0.5]]))
_HET_T = 0.04


def _het_ramp():
    grid = Grid(shape=(6, 1, 6), size=(60.0, 1.0, 60.0))
    mmap = np.ones(grid.shape, dtype=np.int32)
    mmap[0:4, :, 0:4] = 0
    cache = {}

    def at(t):
        key = round(float(t), 14)
        if key not in cache:
            fuel = Material(name="fuel", sigma_a=[0.010, 0.08 - 5e-4 * max(t, 0.0) / _HET_T],
                            **_HET_KW)
            cache[key] = ([fuel, _HET_REFL], mmap)
        return cache[key]
    return grid, at


def _het_power(n, scheme):
    grid, at = _het_ramp()
    return _spn("sp3", at, _HET_KIN, grid,
                [("reflective", "vacuum"), "reflective", ("reflective", "vacuum")]).solve(
        t_end=_HET_T, dt=_HET_T / n, tol_step=1e-12, time_scheme=scheme,
        steady_kwargs=STEADY).power[-1]


def test_higher_moments_carry_the_time_history(monkeypatch):
    """SP3 Crank-Nicolson on a two-group fuel/reflector core with vacuum
    faces (reference BDF2 at T/640): order 2.07. Broken, the moments j >= 1
    carried at the current U (no history): the error no longer converges
    (4.4e-5, 1.4e-4, 1.8e-4). BDF2 is 1.98 against 1.76 broken."""
    reference = _het_power(640, "bdf2")
    errors = [abs(_het_power(n, "crank-nicolson") / reference - 1.0) for n in (20, 40, 80)]
    assert _order(errors) > 1.9, errors
    real = SDPNTransientStepper._step

    def no_moment_history(self, t, n, dt):
        scheme = self._scheme
        carried = scheme.carried
        scheme.carried = lambda step: [np.concatenate([c[:1], u[1:]])
                                       for c, u in zip(carried(step), self._U)]
        try:
            return real(self, t, n, dt)
        finally:
            del scheme.carried

    monkeypatch.setattr(SDPNTransientStepper, "_step", no_moment_history)
    broken = [abs(_het_power(n, "crank-nicolson") / reference - 1.0) for n in (20, 40, 80)]
    assert _order(broken) < 1.0, broken


# -------------------------------------------------------------------- restarts
def _march(problem_at, widths, scheme, restart_before=None, name="sp1"):
    st = SDPNTransientStepper(_spn(name, problem_at), tol_step=1e-12, time_scheme=scheme,
                              steady_kwargs=STEADY)
    st.initialize(widths[0])
    for i, w in enumerate(widths):
        if i == restart_before:
            st.restart()
        st.advance(float(w))
    return st.power


def _two_segment_reference(base, first, second, t_event):
    k0, x0 = R._initial_state(base, R.KIN)
    x = expm(R._kinetics_matrix(first, R.KIN, k0) * t_event) @ x0
    x = expm(R._kinetics_matrix(second, R.KIN, k0) * (T - t_event)) @ x
    return x[0] * R.NU_SIGMA_F / k0


@pytest.mark.parametrize("scheme,first", [("bdf2", R.STEP), ("crank-nicolson", 0.0)])
def test_restart_keeps_second_order_across_an_event(scheme, first):
    base = R._one_group()
    one, two = R._one_group(first), R._one_group(R.STEP if first == 0.0 else -0.0002)
    problem = R._event_problem(base, one, two, 0.5 * T)
    reference = _two_segment_reference(base, one, two, 0.5 * T)
    errors = {restart: [abs(_march(problem, [T / n] * n, scheme, n // 2 if restart else None)
                            / reference - 1.0) for n in (80, 160, 320)]
              for restart in (True, False)}
    assert _order(errors[True]) >= 1.9, errors
    assert _order(errors[False]) < 1.1, errors          # broken: no restart
    if scheme == "bdf2":                                # = the diffusion transient's
        np.testing.assert_allclose(errors[True], (3.74e-5, 8.63e-6, 2.07e-6), rtol=5e-3)


def test_restart_through_bdf_restart_times_equals_the_stepper():
    base = R._one_group()
    problem = R._event_problem(base, R._one_group(R.STEP), R._one_group(-0.0002), 0.5 * T)
    solved = _solve("sp1", problem, T / 80, "bdf2", bdf_restart_times=[0.5 * T])
    assert solved.power[-1] == _march(problem, [T / 80] * 80, "bdf2", 40)


def test_theta_rescales_its_carried_half_to_a_new_width(monkeypatch):
    pattern = np.array([1.0, 1.6, 0.7, 1.3])

    def errors():
        out = []
        for k in (2, 4, 8):
            widths = np.tile(pattern / pattern.sum() * T / (10 * k), 10 * k)
            out.append(abs(_march(R._ramp_problem(), widths, "crank-nicolson")
                           / R.RAMP_REFERENCE - 1.0))
        return out

    good = errors()
    assert _order(good) == pytest.approx(2.0, abs=0.05)

    def no_rescale(self, step, dt):                     # broken: width ignored
        self._last = None
        self._dt = float(dt)

    monkeypatch.setattr(ThetaMethod, "prepare_step", no_rescale)
    assert _order(errors()) < 1.1


# ------------------------------------------------- graded start, model API
def test_graded_bdf3_start_reaches_third_order():
    errors = [abs(_solve("sp1", R._ramp_problem(), T / n, "bdf3", bdf_startup="graded")
                  .power[-1] / R.RAMP_REFERENCE - 1.0) for n in (20, 40, 80)]
    uniform = [abs(_solve("sp1", R._ramp_problem(), T / n, "bdf3").power[-1]
                   / R.RAMP_REFERENCE - 1.0) for n in (20, 40, 80)]
    assert _order(errors) > 2.7, errors
    assert _order(uniform) < 2.3, uniform               # the fixed-step order cap


def test_model_transient_takes_schemes_events_and_widths():
    fuel = R._one_group()
    model = Model.from_grid(R.GRID, fuel, bc="reflective", kinetics=R.KIN)
    hot = R._one_group(R.STEP)
    kw = dict(materials_at=lambda t: {"1g": hot} if t > 0.05 else {}, device="cpu",
              tol_step=1e-12, steady_kwargs=STEADY)
    result = model.transient(0.1, 0.01, method="sp3", event_times=[0.05],
                             time=TimeControl(scheme="crank-nicolson"), **kw)
    raw = _spn("sp3", lambda t: ([hot] if t > 0.05 else [fuel], None)).solve(
        t_end=0.1, dt=0.01, tol_step=1e-12, time_scheme="crank-nicolson",
        steady_kwargs=STEADY, bdf_restart_times=[0.05])
    # the event splits the schedule into a list of widths (np.diff of the step ends):
    # the same steps up to the last bit of the step times
    np.testing.assert_allclose(result.power, raw.power, rtol=1e-12, atol=0)
    widths = model.transient(0.1, [0.02, 0.03, 0.05], method="sp3",
                             time=TimeControl(scheme="bdf2"), **kw)
    np.testing.assert_allclose(widths.raw.times, [0.0, 0.02, 0.05, 0.1])


# ------------------------------------------------------------------------- S_N
SLAB = Grid(shape=(20, 1, 1), size=(500.0, 1e5, 1.0))
SN_KIN = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
T_SN = 0.1


def _sn(n, scheme, widths=None, restart=None, problem=None):
    """Power at T_SN on the slab of test_sn_bdf3_runs_to_completion. tol_step
    1e-7: the S_N inner solves stall near 6e-10 here, and the time errors
    measured are 5e-6 and larger."""
    solver = TransientSNSolver(SLAB, problem or R._ramp_problem(), SN_KIN, n_polar=2, n_azi=4,
                               acceleration="dsa")
    return solver.solve(t_end=T_SN, dt=widths if widths is not None else T_SN / n,
                        time_scheme=scheme, tol_step=1e-7,
                        bdf_restart_times=restart).power[-1]


def test_sn_crank_nicolson_with_delayed_neutrons_is_second_order():
    reference = _sn(160, "crank-nicolson")
    errors = [abs(_sn(n, "crank-nicolson") / reference - 1.0) for n in (5, 10, 20)]
    assert _order(errors) > 1.8, errors


@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson"])
def test_sn_variable_widths_keep_second_order(scheme):
    pattern = np.array([1.0, 1.6, 0.7, 1.3])
    reference = _sn(160, "crank-nicolson")
    errors = [abs(_sn(None, scheme, widths=np.tile(pattern / pattern.sum() * T_SN / k, k))
                  / reference - 1.0) for k in (4, 8, 16)]
    assert _order(errors) > 1.8, errors


# ------------------------------------------------------------- adaptive BDF (T3)
_ADAPTIVE_DIFFUSION = dict(dt=1e-3, step_solver="monolithic", multigroup_kwargs={"rtol": 1e-13})


def _adaptive_spn(name, problem_at, scheme, adaptive, kinetics=R.KIN, **kw):
    return _spn(name, problem_at, kinetics).solve(
        t_end=T, dt=1e-3, tol_step=1e-12, time_scheme=scheme, adaptive_bdf=adaptive,
        steady_kwargs=STEADY, **kw)


@pytest.mark.parametrize("scheme,adaptive", [
    ("bdf2", {"rtol": 1e-4}), ("bdf3", {"rtol": 1e-4}),
    ("bdf3", {"rtol": 1e-4, "automatic_order": True})])
def test_sp1_adaptive_takes_the_diffusion_loops_steps(scheme, adaptive):
    """SP1 on garnet.time_march.adaptive_march and diffusion on its own loop:
    the same accepted steps (60 / 39 / 38), rejections (3 / 2 / 3) and
    orders; widths to 8e-10, P(T) to 4e-12."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    diffusion = R._solve(step, time_scheme=scheme, adaptive_bdf=adaptive, **_ADAPTIVE_DIFFUSION)
    sp1 = _adaptive_spn("sp1", step, scheme, adaptive)
    assert sp1.rejected_steps == diffusion.rejected_steps
    assert list(sp1.time_orders) == list(diffusion.time_orders)
    # absolute: the last step is cut to end on T and absorbs the 8e-10 the
    # step times have drifted
    np.testing.assert_allclose(sp1.step_widths, diffusion.step_widths, rtol=0, atol=2e-9)
    assert sp1.power[-1] == pytest.approx(diffusion.power[-1], abs=1e-10)


def test_adaptive_sp3_sdp3_match_exact_kinetics():
    """Bounds of the diffusion test (adaptive BDF2 at rtol 1e-4): 9.0e-5 at
    T, 1.8e-4 over the trajectory."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    for name in ("sp3", "sdp3"):
        result = _adaptive_spn(name, step, "bdf2", {"rtol": 1e-4})
        reference = R._step_reference(R._one_group(), R._one_group(R.STEP), R.KIN, result.times)
        error = np.abs(np.asarray(result.power) / reference - 1.0)
        assert error[-1] < 2e-4 and error.max() < 4e-4, (name, error[-1], error.max())


def test_adaptive_restart_at_an_event_equals_the_diffusion_loop():
    """145 steps, the same orders, P(T) to 7e-14; a step ends on the event."""
    event = R._event_problem(R._one_group(), R._one_group(R.STEP), R._one_group(-0.0002),
                             0.5 * T)
    diffusion = R._solve(event, time_scheme="bdf2", adaptive_bdf={"rtol": 1e-4},
                         bdf_restart_times=[0.5 * T], **_ADAPTIVE_DIFFUSION)
    sp1 = _adaptive_spn("sp1", event, "bdf2", {"rtol": 1e-4}, bdf_restart_times=[0.5 * T])
    assert list(sp1.time_orders) == list(diffusion.time_orders)
    assert sp1.power[-1] == pytest.approx(diffusion.power[-1], abs=1e-10)
    assert np.any(sp1.times == 0.5 * T)


def _zero_startup_rates(monkeypatch, cls):
    real = cls.startup_rates

    def constant_predictor(self, h):                    # broken: no startup rates
        rates, source = real(self, h)
        return [0.0 * r for r in rates], source

    monkeypatch.setattr(cls, "startup_rates", constant_predictor)


def _first_local_error(name, width):
    kw = dict(t_end=width, dt=width, time_scheme="bdf2",
              adaptive_bdf={"rtol": 1.0, "max_dt": width})
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    if name == "sn":
        return TransientSNSolver(SLAB, step, R.KIN, n_polar=2, n_azi=4,
                                 acceleration="dsa").solve(tol_step=1e-7, **kw).local_errors[0]
    return _spn(name, step).solve(tol_step=1e-12, steady_kwargs=STEADY, **kw).local_errors[0]


@pytest.mark.parametrize("name", ["sp3", "sn"])
def test_startup_defect_is_second_order(name, monkeypatch):
    """The explicit-Euler startup predictor from the right-limit rates
    (S_N: the left-limit rate plus the local terms of the material jump, no
    streaming needed): halving the first width quarters the first local
    error, 2.19e-3, 5.72e-4, 1.47e-4 (1.97; S_N 1.98). Broken, the rates
    zeroed (a constant predictor): 4.8e-2, 2.5e-2, 1.3e-2 (0.97)."""
    errors = [_first_local_error(name, w) for w in (2e-3, 1e-3, 5e-4)]
    assert _order(errors) == pytest.approx(2.0, abs=0.15), errors
    from garnet.sn_stepper import SNTransientStepper
    _zero_startup_rates(monkeypatch, SNTransientStepper if name == "sn" else SDPNTransientStepper)
    broken = [_first_local_error(name, w) for w in (2e-3, 1e-3, 5e-4)]
    assert _order(broken) < 1.2, broken


def test_fast_neutron_step_is_resolved_not_rejected_to_min_dt(monkeypatch):
    """Audit H12 for SP3: 53 steps, 13 rejections, P(T) error 3.7e-5 -- the
    diffusion transient's numbers. Broken (constant startup predictor):
    'adaptive BDF error 2.5e+01 exceeds one at min_dt=1e-07 s', the audit's
    original failure."""
    fast = Kinetics(velocities=[2.2e9], beta=R.BETA, decay=R.LAM)
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))
    result = _adaptive_spn("sp3", step, "bdf2", {}, kinetics=fast)
    reference = R._step_reference(R._one_group(), R._one_group(R.STEP), fast, [T])[0]
    assert result.power[-1] == pytest.approx(reference, rel=1e-3)
    assert result.step_widths[0] < 1e-6 and len(result.step_widths) < 100
    _zero_startup_rates(monkeypatch, SDPNTransientStepper)
    with pytest.raises(RuntimeError, match="min_dt"):
        _adaptive_spn("sp3", step, "bdf2", {}, kinetics=fast)


def test_sn_adaptive_bdf_follows_its_tolerance():
    """Slab, 0.54 $ step, six families, against fixed BDF2 at T/400: rtol 1e-3
    7.3e-4 (21 steps), rtol 1e-4 1.7e-4 (43 steps, 3 rejected)."""
    step = R._step_problem(R._one_group(), R._one_group(R.STEP))

    def solve(**kw):
        return TransientSNSolver(SLAB, step, R.KIN, n_polar=2, n_azi=4, acceleration="dsa").solve(
            t_end=T_SN, time_scheme="bdf2", tol_step=1e-7, **kw)

    reference = solve(dt=T_SN / 400).power[-1]
    loose = solve(dt=1e-3, adaptive_bdf={"rtol": 1e-3})
    tight = solve(dt=1e-3, adaptive_bdf={"rtol": 1e-4})
    errors = [abs(r.power[-1] / reference - 1.0) for r in (loose, tight)]
    assert errors[1] < 3e-4 and errors[0] > 2 * errors[1], errors
    assert len(tight.step_widths) > len(loose.step_widths)
    assert tight.times[-1] == T_SN
