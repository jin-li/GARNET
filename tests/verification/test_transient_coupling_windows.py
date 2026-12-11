"""Coupled neutronics <-> conduction transient: implicit vs explicit coupling
windows, for S_N, diffusion and SP3 (parametrized by ``method``).

The toy problem of garnet.benchmarks.sn_thermal_toy, from its coupled steady
state: a +1.5 % nu Sigma_f step in fuel zone 0 at t = 0+, temperature
feedback through transient conduction (heat capacity). The S_N transient
(SNTransientStepper, backward Euler, one step per coupling window) is the
first participant through the real PreciceAdapter; transient conduction
(ConductionTransientStepper) is the second, inside the in-process preCICE
stand-in of test_steady_coupling_rollback (FakeSerialParticipant):

* implicit (serial-implicit): every window iterated to a fixed point; both
  solvers rolled back to the window start before each repeated iteration;
* explicit (serial-explicit): one exchange per window; the neutronics of
  window n sees the temperature of window n-1 -- a lag of one window.

At a given window width both use the same time discretization, so their
difference is the coupling (splitting) error alone. It drifts: it grows
through the transient, because the lagged temperature feeds a wrong power
into the heat-up. And it is first order in the window: halving the window
halves it, so a short enough window makes the explicit coupling converge to
the implicit one.

Measured 2026-12-03 on a GH200 (results/sn-stepper/transient_windows.py;
the CPU run passes the same thresholds): the power jumps to 1.77 and the feedback pulls it back to
1.11 by t = 0.2 s, the fuel heats by ~1.3 K. Implicit windows take 22 / 11.4
/ 7.7 / 5.7 iterations on average at windows 0.04 / 0.02 / 0.01 / 0.005 s.
Explicit - implicit, max |dP| over the window ends: 0.41 / 0.21 / 0.12 /
0.065 (ratios 1.91, 1.83, 1.81); final max |dT|: 0.26 / 0.13 / 0.064 /
0.032 K (ratios 2.05, 2.01, 2.00). The gap is largest during the excursion
(lagged feedback: the explicit power overshoots) and does not close
afterwards (0.057 in power at the end, window 0.04). Through real preCICE
the same (tests/benchmarks/test_precice_sn_transient.py). Broken (the S_N
restore a no-op in the implicit coupling): the neutronics marches a window
per iteration.

Diffusion (SP1 through the SPN-family stepper) and SP3 on the off-centre
Cartesian toy (results/kinetics-stepper/transient_margins_methods.py, CPU):
implicit windows 19.4 / 10.7 / 7.3 / 5.5 iterations (diffusion; SP3 alike);
max |dP| 0.31 / 0.15 / 0.086 / 0.048 (SP3 0.33 / 0.17 / 0.093 / 0.052),
ratios 1.78-2.00; final |dT| 0.22 / 0.11 / 0.054 / 0.027 K, ratios 2.00-2.04;
at the end of the 0.04 s run still 0.045 in power. Broken restore: the
neutronics runs to t = 8 s instead of 0.08 s.

Diffusion through the TransientSolver itself (DiffusionTransientStepper,
results/diffusion-refactor/coupled_diffusion_margins.py): fixed windows as
above (P gap ratios 2.00 / 1.78 / 1.80, T 2.04 / 2.01 / 2.00); adaptive FTM2
inside every window (427 / 704 / 1142 / 1768 internal steps over the run):
max |dP| 0.39 / 0.24 / 0.10 / 0.052, ratios 1.67 / 2.31 / 1.95; final |dT|
0.21 / 0.10 / 0.052 / 0.026 K, ratios 2.06 / 2.00 / 1.97 -- the adaptive
steps resolve the neutronics, the coupling error stays first order in the
window.

Set GARNET_TEST_DEVICE=gpu to run the solves on the device (Slurm GPU job).
"""

import os

import numpy as np
import pytest

from garnet.benchmarks import sn_thermal_toy as toy
from garnet.coupling_backends import PreciceAdapter
from test_steady_coupling_rollback import FakeSerialParticipant

from test_steady_coupling_rollback import DEVICE, METHODS, problem  # noqa: F401

PROBLEM, FMAP = problem("sn")
T_END = 0.2
WINDOWS = (0.04, 0.02, 0.01)
# implicit: relative change of the temperature that ends a window's
# iterations. 1e-9 since 2026-12-11 (was 1e-11: the iteration counts quoted
# above were measured there; at 1e-9 a window takes about two fewer).
TOL = 1e-9
_T0 = {}


def steady_temperature(method="sn"):
    method = VARIANTS.get(method, (method, {}))[0]
    if method not in _T0:
        _T0[method] = problem(method)[0].steady_temperature()
    return _T0[method]


#: transient-only variants: the diffusion TransientSolver with adaptive FTM2
#: inside every window (the controller lands on each window end). Not
#: adaptive BDF: on this toy's insertion (nu Sigma_f stepped in both groups,
#: fast-group relaxation ~1e-7 s) it cannot start at t = 0 -- 20 consecutive
#: rejections even with min_dt = 1e-11 -- while FTM2's first steps are ~2e-9 s.
VARIANTS = {"diffusion-adaptive": ("diffusion", dict(
    t_end=T_END, time_scheme="ftm2", step_solver="monolithic",
    adaptive_ftm=dict(rtol=1e-5, min_dt=1e-11)))}
# The adaptive diffusion variant runs on the CPU only, and only with the slow
# tests (2026-12-11): its six coupled runs take ~30,000 adaptive FTM2 steps of
# a toy-sized problem, ~25 min on x86 and over an hour on the GH200, where
# each tiny solve is launch overhead. The GPU adds no coverage here: the
# other methods keep their GPU runs.
TRANSIENT_METHODS = tuple(METHODS) + tuple(
    pytest.param(name, marks=[pytest.mark.slow, pytest.mark.skipif(
        DEVICE == "gpu", reason="toy-sized adaptive FTM2 coupling: CPU only")])
    for name in VARIANTS)


def coupled_transient(t_start, scheme, window, *, t_end=T_END, tol=TOL, omega=None,
                      adapter_cls=PreciceAdapter, method="sn"):
    """Returns (neutronics, thermal, fake participant)."""
    method, options = VARIANTS.get(method, (method, {}))
    prob, fmap = problem(method)
    sn = prob.transient_stepper(t_start, **options)
    sn.initialize(window)
    th = prob.conduction_transient_stepper(t_start)
    fake = FakeSerialParticipant(th, scheme=scheme, n_windows=int(round(t_end / window)),
                                 window=window, tol=tol, omega=omega, field_map=fmap)
    adapter_cls(fake, sn, "Neutronics-Mesh", fmap, reads={"Temperature": "temperature"},
                writes={"Power": prob.transient_power_density}).run()
    return sn, th, fake


def window_power(result, window):
    """P at the window ends (adaptive marches take their own steps in between)."""
    ends = np.arange(int(round(result.times[-1] / window)) + 1) * window
    idx = [int(np.argmin(np.abs(result.times - e))) for e in ends]
    assert np.allclose(result.times[idx], ends, rtol=0, atol=1e-12)
    return result.power[idx]


def coupling_error(implicit, explicit):
    """(max over the window ends of |P_explicit - P_implicit|, final max |dT| in K,
    the |dP| trace at the window ends)."""
    window = implicit[2].window
    pi = window_power(implicit[0].result(), window)
    pe = window_power(explicit[0].result(), window)
    assert len(pi) == len(pe)
    dp = np.abs(pe - pi)
    return float(dp.max()), float(np.max(np.abs(explicit[1].temperature
                                                 - implicit[1].temperature))), dp


_RUNS = {}


def runs_for(method):
    """{window: (implicit, explicit)} for ``method``, computed once."""
    if method not in _RUNS:
        t0 = steady_temperature(method)
        _RUNS[method] = {w: (coupled_transient(t0, "implicit", w, method=method),
                             coupled_transient(t0, "explicit", w, method=method))
                         for w in WINDOWS}
    return _RUNS[method]


@pytest.mark.parametrize("method", TRANSIENT_METHODS)
def test_the_transient_is_a_coupled_one(method):
    """The insertion raises the power and the feedback acts: every fuel zone
    heats up (on the S_N core the perturbed zone most; on the off-centre
    Cartesian core the hottest zone stays the hottest) and the implicit
    windows need several iterations."""
    prob = problem(VARIANTS.get(method, (method, {}))[0])[0]
    runs = runs_for(method)
    imp = runs[WINDOWS[-1]][0]
    assert imp[0].result().power.max() > 1.2
    heat = (prob.zone_temperatures(imp[1].temperature)
            - prob.zone_temperatures(steady_temperature(method)))
    assert heat.min() > 0.0
    if method == "sn":
        assert np.argmax(heat) == toy.INSERT_ZONE
    assert min(imp[2].window_iterations) >= 3
    for (implicit, explicit) in runs.values():
        assert implicit[0].time == pytest.approx(T_END, abs=1e-12)
        assert explicit[0].time == pytest.approx(T_END, abs=1e-12)
        assert set(explicit[2].window_iterations) == {1}


@pytest.mark.parametrize("method", TRANSIENT_METHODS)
def test_the_explicit_coupling_drifts_onto_another_trajectory(method):
    """At the widest window the lagged feedback lets the explicit power
    overshoot during the excursion, and the explicit transient does not come
    back: at the end it is still off in power and the fuel is hotter -- far
    beyond the implicit windows' convergence tolerance."""
    _, et, dp = coupling_error(*runs_for(method)[WINDOWS[0]])
    assert dp.max() > 0.2                   # during the excursion
    assert dp[-1] > 0.02 and et > 0.1       # and still at the end


@pytest.mark.parametrize("method", TRANSIENT_METHODS)
def test_the_explicit_coupling_converges_at_first_order(method):
    runs = runs_for(method)
    errs = [coupling_error(*runs[w]) for w in WINDOWS]
    for (ep, et, _), (fp, ft, _) in zip(errs, errs[1:]):
        assert 1.6 < ep / fp < 2.5          # halving the window halves the gap
        assert 1.6 < et / ft < 2.5


@pytest.mark.parametrize("method", TRANSIENT_METHODS)
def test_broken_rollback_in_the_implicit_coupling_is_not_the_implicit_solution(method):
    """The neutronics stepper's restore a no-op: every coupling iteration
    marches it a window further -- far from both couplings."""
    class NoRestore(PreciceAdapter):
        def __post_init__(self):
            super().__post_init__()
            self.controller.restore = lambda label="window": None
    w, t0 = WINDOWS[0], steady_temperature(method)
    if method in VARIANTS:
        # adaptive windows: the march runs past the coupled run's horizon,
        # which the stepper refuses -- the same failure, caught earlier
        with pytest.raises(ValueError, match="beyond the horizon"):
            coupled_transient(t0, "implicit", w, t_end=2 * w, adapter_cls=NoRestore,
                              method=method)
        return
    broken = coupled_transient(t0, "implicit", w, t_end=2 * w, adapter_cls=NoRestore,
                               method=method)
    good = coupled_transient(t0, "implicit", w, t_end=2 * w, method=method)
    assert broken[0].time > 2 * w * 1.5
    assert abs(broken[0].power - good[0].power) > 1e-2
