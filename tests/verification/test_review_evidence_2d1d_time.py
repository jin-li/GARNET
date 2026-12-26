"""2D/1D transients under adaptive BDF, a graded start and adaptive windows,
which no test ran on a prism core (review 2026-12-15, section 1 "How such
gaps hide"; wave 3 group D, 2026-12-16).

The capability sweep's prism core (test_review_sn_steppers.py: a 7-hex fuel
disk, refine 2, extruded 20 cm in 2 layers, vacuum, two groups;
SN2D1D(n_polar=1, n_azi=4)), a 0.5 % rise of the fuel's thermal absorption
at t = 0, T = 20 ms, the default tol_step (1e-6):

* reference: fixed-step BDF2 at T/16, T/32, Richardson-extrapolated:
  0.6384058 (the T/32-T/64 limit is 0.6383937, 1.9e-5 away);
* adaptive BDF (rtol 1e-4 from 1 ms), fixed order BDF2 and automatic up to
  BDF3: within 5e-4 of the reference (measured at tol_step 1e-7: -8e-5 and
  +3e-5), t_end an exact step end, the orders used;
* graded BDF3 start at T/16: the first width dt (dt/T), more steps than
  T/16, the error 0.56 of uniform BDF3's (9.3e-5 against 1.66e-4); the
  same schedule given as the explicit graded_bdf_widths list is bit for bit
  the graded run, and with an event the march grades again after it;
* adaptive windows (stepper, AdaptiveWindowStepper, rtol 1e-3, two 10 ms
  windows): bit for bit the adaptive transient with restarts at the window
  ends (as documented), and near the reference.

Not a scheme property but measured on the way: at T/4 the graded BDF3 start
is WORSE than the uniform one (9.2e-3 against 4.0e-4); diffusion, SP3 and
2-D S_N on the same core give the same numbers (8.9e-3 / 4.6e-4), so it is
the stiff prompt jump on graded BDF3 steps, not a 2D/1D defect.

Bug found (wave 3 D, a strict xfail until the fix): fixed-step 2D/1D
steps on this core stalled (StepNotConverged, amplitude error ~1e-7 with the
source change ~1e-9) at widths and tolerances that neighbouring ones passed:
backward Euler at T/16 (t = 12.5 ms) with tol_step 1e-7, 1e-8, 1e-9; CN at
T/8 with 1e-7, 1e-8; uniform BDF3 at T/8 with the default 1e-6 (t = 7.5 ms).
Cause (wave 3 follow-up C, 2026-12-16): not a floor -- the whole-core
rebalance overshot. Its fixed source, mostly the thermal time source, yields
about twice the fission of a fast fission neutron (rho_f 1.90 against rho_s
0.961 at BE T/16, t = 12.5 ms), so W(delta) / Fx flipped sign every sweep
with a ratio rho_s - rho_f = -0.94: the 2-cycle switch (ratio <= -1) did not
fire and Picard needed ~300 sweeps; the same ratio (-0.63 to -0.98) made the
22-183-sweep steps at T/8. Fixed in garnet/sn_stepper.py (REFLECT_RATIO,
_relaxed_rebalance): the rebalance weight drops to the Aitken value 1/(1 - d)
and those steps take 9-17 sweeps (test_fixed_step_2d1d_converges_at_a_tight_
tolerance; the cause's guards are in test_review_2d1d_stall.py).

Broken on purpose (2026-12-16), each fails here: the adaptive error norm
forced to 0 (BDF.error_norm); graded widths replaced by uniform ones
(timescheme.graded_bdf_widths): ratio 1; the windows not restarted
(AdaptiveWindowStepper restart_windows=False): the window march is no
longer the restarted transient.
"""

import functools

import numpy as np
import pytest

from garnet import SN2D1D, AdaptiveBDF, HexLattice, Kinetics, Material, TimeControl
from garnet.timescheme import graded_bdf_widths

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
HOT = FUEL.replace(sigma_a=[0.01, 0.0805])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])
T = 0.02
RUN = dict(method="sn-2d1d", transport=SN2D1D(n_polar=1, n_azi=4), device="cpu")


@functools.lru_cache(maxsize=None)
def _core():
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL)
    lattice.extrude(20.0, 2)
    lattice.set_kinetics(KIN)
    return lattice.build()


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


def _transient(dt, time, **kw):
    return _core().transient(T, dt, materials_at=_hot, time=time, **RUN, **kw)


@functools.lru_cache(maxsize=None)
def _reference():
    p16, p32 = (_transient(T / n, TimeControl(scheme="bdf2")).power[-1] for n in (16, 32))
    return p32 + (p32 - p16) / 3.0


@pytest.mark.parametrize("automatic", [False, True])
def test_adaptive_bdf_matches_the_fixed_step_reference(automatic):
    """Measured -8e-5 (BDF2) and +3e-5 (automatic, BDF3) at tol_step 1e-7;
    bound 5e-4. Broken (error norm forced to 0): the steps grow unchecked."""
    run = _transient(1e-3, TimeControl(scheme="bdf3" if automatic else "bdf2",
                                       adaptive=AdaptiveBDF(rtol=1e-4,
                                                            automatic_order=automatic)))
    assert run.power[-1] / _reference() - 1.0 == pytest.approx(0.0, abs=5e-4)
    assert run.times[-1] == T and run.power[-1] < 0.65       # the insertion is felt
    assert max(run.time_orders) == (3 if automatic else 2)
    assert len(run.times) > 20


def test_graded_bdf3_start_beats_the_uniform_one():
    """T/16: graded 9.3e-5 against uniform 1.66e-4 from the reference;
    bound 0.75. The graded schedule is the explicit graded_bdf_widths list.
    Broken (uniform widths for the graded ones): ratio 1."""
    dt = T / 16
    uniform = _transient(dt, TimeControl(scheme="bdf3"))
    graded = _transient(dt, TimeControl(scheme="bdf3", startup="graded"))
    listed = _transient(list(graded_bdf_widths(T, dt, 3)), TimeControl(scheme="bdf3"))
    ref = _reference()
    assert abs(graded.power[-1] - ref) < 0.75 * abs(uniform.power[-1] - ref)
    widths = np.diff(graded.times)
    assert widths[0] == pytest.approx(dt * dt / T, rel=1e-12) and len(widths) > 16
    assert graded.times[-1] == pytest.approx(T, rel=1e-14)   # the widths' sum
    # bit for bit on x86-64; 9.2e-13 apart on the GH200's aarch64 CPU (full
    # run of 2026-12-26)
    np.testing.assert_allclose(listed.power, graded.power, rtol=1e-10, atol=0.0)


def test_graded_start_regrades_after_an_event():
    """BDF3 graded at T/4 with an event at 7.5 ms: the event is a step end,
    the step leaving it restarts at order one and is as narrow as the first
    one, the orders climb 1, 2, 3 again (measured [1, 2, 3, 3, 1, 2, 3, 3,
    3])."""
    run = _transient(T / 4, TimeControl(scheme="bdf3", startup="graded"), event_times=[0.0075])
    times, orders = list(run.times), list(run.time_orders)
    k = times.index(0.0075)
    assert orders[:3] == [1, 2, 3] and orders[k:k + 3] == [1, 2, 3]
    widths = np.diff(run.times)
    assert widths[k] == pytest.approx(widths[0], rel=1e-12)
    assert times[-1] == pytest.approx(T, rel=1e-14)    # 0.019999999999999997, the sum


def test_adaptive_windows_are_the_restarted_adaptive_transient():
    """Two 10 ms windows of the stepper under AdaptiveBDF(rtol=1e-3) equal
    model.transient with the same controller and an event (history
    restart) at the window end, bit for bit, and land within 3e-3 of the
    reference. Broken (windows not restarted): not equal."""
    adaptive = TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-3))
    stepper = _core().stepper(T, 1e-3, materials_at=_hot, time=adaptive, **RUN)
    stepper.advance(T / 2)
    stepper.advance(T / 2)
    windows = stepper.result()
    restarted = _transient(1e-3, adaptive, event_times=[T / 2])
    # bit for bit on x86-64; on the GH200's aarch64 CPU the accepted times
    # were 4.4e-10 apart (full run of 2026-12-26: the controller's widths
    # follow the last digits of the error estimate)
    np.testing.assert_allclose(windows.times, restarted.times, rtol=1e-7, atol=0.0)
    np.testing.assert_allclose(windows.power, restarted.power, rtol=1e-7, atol=0.0)
    assert windows.times[-1] == T and T / 2 in list(windows.times)
    assert windows.power[-1] / _reference() - 1.0 == pytest.approx(0.0, abs=3e-3)


# (scheme, steps in T, tol_step): every case that raised StepNotConverged
# before the fix (2026-12-16); most sweeps a step after it 13, 15, 17, 14, 15, 13
FORMERLY_STALLED = [("backward-euler", 16, 1e-7), ("backward-euler", 16, 1e-8),
                    ("backward-euler", 16, 1e-9), ("crank-nicolson", 8, 1e-7),
                    ("crank-nicolson", 8, 1e-8), ("bdf3", 8, 1e-6)]


@pytest.mark.parametrize("scheme, n, tol_step", FORMERLY_STALLED)
def test_fixed_step_2d1d_converges_at_a_tight_tolerance(scheme, n, tol_step):
    """Formerly a strict xfail (raises=StepNotConverged; wave 3 D): backward
    Euler at T/16 with tol_step 1e-7 to 1e-9 stalled at t = 12.5 ms (200
    sweeps, source change 3e-9, amplitude error 1.5e-7 against 4.9e-9), CN
    at T/8 with 1e-7 and 1e-8 at t = 12.5 ms, uniform BDF3 at T/8 at the
    default 1e-6 at t = 7.5 ms (T/8 and T/32 passed). Every case now runs
    in at most 17 sweeps a step (measured 2026-12-16) and agrees with the
    reference to the time error (measured +2.9e-3 BE T/16, +5.7e-4 CN T/8,
    +1.9e-3 BDF3 T/8; bound 5e-3). Broken (REFLECT_RATIO -inf, the
    relaxation off): StepNotConverged in all six, as before the fix."""
    run = _transient(T / n, TimeControl(scheme=scheme), tol_step=tol_step)
    assert run.power[-1] / _reference() - 1.0 == pytest.approx(0.0, abs=5e-3)
    assert max(run.step_iterations) <= 25
    assert run.times[-1] == pytest.approx(T, rel=1e-12)
