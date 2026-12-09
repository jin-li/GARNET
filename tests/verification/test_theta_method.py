"""The theta-method with w != 1/2 in the diffusion transient (ThetaMethod via
``time_weight``) -- before 2026-12-03 no test passed ``time_weight``, so only
Crank-Nicolson (w = 1/2) was covered.

The point-kinetics references of test_kinetics_reference (one group, six
delayed families, exact or Radau). The sharp check is the ERROR CONSTANT,
not only the order: the theta-method's leading local error is (w - 1/2) dt
u'', so on a smooth transient err(w) / err(backward Euler) -> (w - 1/2) /
(1/2). That ratio tests the flux recursion and the theta-form precursor
treatment together.

Measured 2026-12-03 (CPU; results/diffusion-refactor/theta_margins.py,
theta_restart.py), signed errors at n = 80 / 160 / 320 steps:

* smooth ramp: err(w)/err(1) = 0.2036 / 0.2018 / 0.2009 (w = 0.6),
  0.4031 / 0.4015 / 0.4008 (0.7), 0.6023 / 0.6012 / 0.6006 (0.8); order
  1.00. Broken (the theta flux with the backward-Euler precursor
  treatment): the power collapses (error -0.9995);
* equilibrium (unperturbed core, delayed neutrons): |P - 1| <= 2.2e-16 at
  w = 0.7 and 0.5; broken precursors 0.91;
* restart across a step event at t_e (equilibrium before, step after):
  err(0.7)/err(1) = 0.3929 / 0.3964 / 0.3982 with the restart re-seed of
  Psi = u + (1-w) v dt F^n; without the re-seed (Psi = u) 0.7757 / 0.7726 /
  0.7711, the same as no restart at all;
* monolithic and fixed-point steps agree to 4.3e-13; w = 1 is backward
  Euler, bit for bit.
"""

import numpy as np
import pytest
from scipy.linalg import expm

import test_kinetics_reference as K
from garnet.timescheme import ThetaMethod, TimeScheme, make_time_scheme

NS = (80, 160, 320)


def _ramp_errors(**kw):
    return np.array([K._solve(K._ramp_problem(), dt=K.T_END / n, **kw).power[-1]
                     / K.RAMP_REFERENCE - 1.0 for n in NS])


@pytest.fixture(scope="module")
def be_ramp():
    return _ramp_errors()


@pytest.mark.parametrize("w", [0.6, 0.7, 0.8])
def test_error_constant_scales_with_w_minus_one_half(w, be_ramp):
    ratio = _ramp_errors(time_weight=w) / be_ramp
    expected = (w - 0.5) / 0.5
    assert np.all(np.abs(ratio - expected) < 0.02 * expected + 1e-3), ratio
    # and converges to it: the deviation shrinks as dt does
    assert abs(ratio[-1] - expected) < abs(ratio[0] - expected)


def test_first_order_for_w_above_one_half():
    e = _ramp_errors(time_weight=0.7)
    assert np.log2(e[-2] / e[-1]) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("w", [0.7, 0.5])
def test_unperturbed_core_holds_its_steady_state(w):
    r = K._solve(lambda t: ([K._one_group()], None), dt=0.01, t_end_override=0.1,
                 time_weight=w)
    assert np.max(np.abs(r.power - 1.0)) < 1e-12


def _with_backward_euler_precursors(monkeypatch):
    for name in ("precursor_bcoef", "precursor_decayed", "precursor_update"):
        monkeypatch.setattr(ThetaMethod, name, getattr(TimeScheme, name))


def test_broken_precursor_treatment_breaks_equilibrium_and_accuracy(monkeypatch):
    _with_backward_euler_precursors(monkeypatch)
    r = K._solve(lambda t: ([K._one_group()], None), dt=0.01, t_end_override=0.1,
                 time_weight=0.7)
    assert np.max(np.abs(r.power - 1.0)) > 0.1
    assert abs(_ramp_errors(time_weight=0.7)[0]) > 0.5


def _step_event_errors(**kw):
    t_e = 0.5 * K.T_END
    base, pert = K._one_group(), K._one_group(K.STEP)
    problem_at = K._event_problem(base, base, pert, t_e)
    k0, x0 = K._initial_state(base, K.KIN)
    x_end = expm(K._kinetics_matrix(pert, K.KIN, k0) * (K.T_END - t_e)) @ x0
    ref = x_end[0] * K.NU_SIGMA_F / k0
    return np.array([K._solve(problem_at, dt=K.T_END / n, **kw).power[-1] / ref - 1.0
                     for n in NS])


def test_restart_reseeds_the_explicit_half_across_a_step_event():
    t_e = [0.5 * K.T_END]
    ratio = (_step_event_errors(time_weight=0.7, bdf_restart_times=t_e)
             / _step_event_errors(bdf_restart_times=t_e))
    assert np.all(np.abs(ratio - 0.4) < 0.01), ratio


def test_broken_restart_without_the_reseed_misses_the_error_constant(monkeypatch):
    orig = ThetaMethod.start
    monkeypatch.setattr(ThetaMethod, "start",
                        lambda self, u0, increment=None: orig(self, u0, None))
    t_e = [0.5 * K.T_END]
    ratio = (_step_event_errors(time_weight=0.7, bdf_restart_times=t_e)
             / _step_event_errors(bdf_restart_times=t_e))
    assert np.all(ratio > 0.7), ratio


def test_monolithic_and_fixed_point_steps_agree():
    kw = dict(dt=K.T_END / 80, time_weight=0.7)
    fp = K._solve(K._ramp_problem(), **kw)
    mono = K._solve(K._ramp_problem(), step_solver="monolithic", **kw)
    assert np.max(np.abs(fp.power - mono.power)) < 1e-10


def test_w_one_is_backward_euler_and_the_scheme_names():
    be = K._solve(K._ramp_problem(), dt=K.T_END / 80)
    one = K._solve(K._ramp_problem(), dt=K.T_END / 80, time_weight=1.0)
    assert np.array_equal(be.power, one.power)
    assert type(make_time_scheme("backward-euler", 1.0)) is TimeScheme
    th = make_time_scheme("backward-euler", 0.7)
    assert isinstance(th, ThetaMethod) and th.order == 1 and th.name == "theta(0.7)"
    cn = make_time_scheme("crank-nicolson", None)
    assert isinstance(cn, ThetaMethod) and cn.order == 2
    with pytest.raises(ValueError):
        ThetaMethod(0.0)
