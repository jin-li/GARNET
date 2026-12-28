"""Time-integration fixes of the 2026-12-15 code review (garnet.time_march,
garnet.timescheme, garnet.sn2d1d_stepper): quick CPU checks.

1. Adaptive BDF with ``automatic_order=True`` crashed for S_N and 2D/1D
   (AttributeError: no ``_sch_psi``): :class:`garnet.time_march.AdaptiveMarch`
   asked the stepper for order selection before ``initialize()``, which
   creates the S_N steppers' per-field schemes -- in ``transient()`` and in
   the ``stepper()`` windows (AdaptiveWindowStepper) alike. Diffusion and
   SP_N ran, and still take the same steps bit for bit (checked on
   2026-12-15 against the code before the fix: transient and stepper, P(t)
   identical).
2. ``TimeControl(scheme="theta")`` was refused ("unknown time_scheme
   'theta'") without a weight and with ``weight=1.0``; the theta gate
   compared the raw name case-sensitively; the error listed neither
   "theta" nor "bdf1".
3. ``startup="graded"`` with BDF1/BDF2 ran uniform steps silently.
4. The 2D/1D transient accepted a graded start with adaptive BDF and
   ignored it (the other methods refuse the pair).

Measured (CPU, 2026-12-15), two groups, a 0.1 % thermal absorption drop,
adaptive BDF2 at rtol 1e-3 over 20 ms: automatic order against the fixed
order, P(T) 1.0741289 / 1.0741460 for S_N (1.6e-5 apart; a fixed-step BDF2
run at dt/10 is 1.05e-5 from the first) and 1.01420717 / 1.01420716 for
2D/1D (7.7e-9).

Breaks checked on 2026-12-15 (each fix reverted alone, the module run):
1. ``enable_order_selection()`` back before ``initialize()``: the four
   automatic-order tests fail with AttributeError '_sch_psi' (S_N and
   2D/1D, transient and stepper);
2. the former ``make_time_scheme``: the theta test fails ("unknown
   time_scheme 'theta'" for "theta" without a weight); separately, only the
   raw-name gate restored: 'THETA' with weight 0.7 is refused; weight 1.0
   given as ThetaMethod(1.0): the type check fails; the former error text:
   "theta" and "bdf1" are missing from it;
3. and 4. (the BDF1/BDF2 refusal removed; the 2D/1D refusal removed): not
   yet run with this module (stopped, to be done). Before the fixes the
   same calls returned without an error (BDF1/BDF2 graded: 5 uniform
   steps; 2D/1D graded + adaptive: the adaptive march ran), so the
   expected failure is DID NOT RAISE.
"""

import numpy as np
import pytest

from garnet import (SN, SN2D1D, AdaptiveBDF, Grid, Kinetics, Material, Model,
                    TimeControl)
from garnet.time_march import fixed_schedule
from garnet.timescheme import ThetaMethod, TimeScheme, make_time_scheme

_S0, _SA = np.array([[0.18, 0.04], [0.007, 0.27]]), np.array([0.08, 0.11])
_TOTAL = _SA + _S0.sum(axis=1)
#: consistent totals (Sigma_t = Sigma_a + sum Sigma_s): the 2D/1D step's
#: fixed point stalls on a material whose S_N and diffusion data disagree
FUEL = Material(name="fuel", diffusion=1.0 / (3.0 * _TOTAL), sigma_a=_SA,
                nu_sigma_f=[0.02, 0.04], sigma_s=_S0, total=_TOTAL, chi=[0.7, 0.3])
HOT = FUEL.replace(name="fuel", sigma_a=_SA * np.array([1.0, 0.999]))
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
T, DT = 0.02, 0.002


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


def _model(method):
    """A 2-D Model (4 x 4, 20 cm, vacuum) for every method but 2D/1D, a
    3-D one (2 x 2 x 2, 4 cm) for it; the method's transport keyword."""
    if method == "sn-2d1d":
        grid = Grid(shape=(2, 2, 2), size=(4.0, 4.0, 4.0))
        model = Model.from_grid(grid, [FUEL], np.zeros(grid.shape, int), bc="vacuum",
                                kinetics=KIN)
        return model, dict(transport=SN2D1D(n_polar=2, n_azi=4))
    model = (Model(size=(20.0, 20.0), cells=(4, 4)).fill(FUEL).set_boundary("vacuum")
             .set_kinetics(KIN))
    return model, (dict(transport=SN(n_polar=2, n_azi=4)) if method == "sn" else {})


def _adaptive(automatic):
    return TimeControl(scheme="bdf2",
                       adaptive=AdaptiveBDF(rtol=1e-3, automatic_order=automatic))


# ---------------------------------------- 1. automatic BDF order, S_N and 2D/1D
@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_automatic_bdf_order_runs_on_the_sn_steppers(method):
    """transient(): the order controller runs (its candidate errors on every
    accepted step, BDF2 reached) and lands within 1e-4 of the fixed-order
    adaptive march (1.6e-5 for S_N, 7.7e-9 for 2D/1D)."""
    model, kw = _model(method)
    runs = {automatic: model.transient(T, DT, method=method, materials_at=_hot, device="cpu",
                                       time=_adaptive(automatic), **kw)
            for automatic in (True, False)}
    auto = runs[True]
    assert len(auto.order_candidate_errors) == len(auto.times) - 1
    assert max(auto.time_orders) == 2
    assert auto.power[-1] > 1.01                    # the perturbation is felt
    assert auto.power[-1] == pytest.approx(runs[False].power[-1], rel=1e-4)


@pytest.mark.parametrize("method", ["sn", "sn-2d1d"])
def test_automatic_bdf_order_runs_in_the_stepper_windows(method):
    """stepper(): AdaptiveWindowStepper over the S_N / 2D/1D stepper. Each
    window restarts the history, so the order selected goes back to one:
    the first step of either window is BDF1, and BDF2 is reached."""
    model, kw = _model(method)
    stepper = model.stepper(T, DT, method=method, materials_at=_hot, device="cpu",
                            time=_adaptive(True), **kw)
    stepper.advance(T / 2)
    stepper.advance(T / 2)
    result = stepper.result()
    assert result.times[-1] == pytest.approx(T, rel=1e-12)
    second = int(np.flatnonzero(np.isclose(result.times, T / 2, rtol=1e-12))[0])
    assert result.time_orders[0] == 1 and result.time_orders[second] == 1
    assert max(result.time_orders) == 2
    assert len(result.order_candidate_errors) == len(result.times) - 1


# ------------------------------------------------------- 2. the "theta" scheme
def test_theta_scheme_names():
    """"theta" needs its weight; w = 1 is backward Euler (as "backward-euler"
    with weight 1); names in any case; the error lists every name."""
    with pytest.raises(ValueError, match="needs time_weight"):
        make_time_scheme("theta")
    assert type(make_time_scheme("theta", 1.0)) is TimeScheme
    for name in ("theta", "THETA", "Backward-Euler"):
        scheme = make_time_scheme(name, 0.7)
        assert isinstance(scheme, ThetaMethod) and scheme.w == 0.7
    with pytest.raises(ValueError, match="unknown time_scheme") as error:
        make_time_scheme("bdf")
    for accepted in ("backward-euler", "bdf1..bdf6", "crank-nicolson", "theta", "ftm",
                     "ftm2", "ftm-bdf2"):
        assert accepted in str(error.value), accepted
    # through the model: w = 1 is the backward-Euler march, bit for bit
    model, _ = _model("diffusion")
    be = model.transient(T, DT, materials_at=_hot, device="cpu")
    one = model.transient(T, DT, materials_at=_hot, device="cpu",
                          time=TimeControl(scheme="theta", weight=1.0))
    np.testing.assert_array_equal(one.power, be.power)
    with pytest.raises(ValueError, match="needs time_weight"):
        model.transient(T, DT, materials_at=_hot, device="cpu",
                        time=TimeControl(scheme="theta"))


# ------------------------------------------- 3. graded start, BDF1 and BDF2
@pytest.mark.parametrize("method", ["diffusion", "sp3", "sn", "sn-2d1d"])
@pytest.mark.parametrize("scheme", ["bdf1", "bdf2"])
def test_graded_start_is_refused_for_bdf1_and_bdf2(scheme, method):
    """The shared fixed schedule (garnet.time_march) refuses it before the
    t = 0 solve, for every method; BDF3 still grades."""
    with pytest.raises(ValueError, match="BDF3 and BDF4 only"):
        fixed_schedule(T, DT, scheme=make_time_scheme(scheme), startup="graded")
    model, kw = _model(method)
    with pytest.raises(ValueError, match="BDF3 and BDF4 only"):
        model.transient(T, DT, method=method, materials_at=_hot, device="cpu",
                        time=TimeControl(scheme=scheme, startup="graded"), **kw)
    widths, _ = fixed_schedule(T, DT, scheme=make_time_scheme("bdf3"), startup="graded")
    assert widths.size > round(T / DT) and widths[0] < DT


# ------------------------------- 4. 2D/1D: graded start with adaptive BDF
def test_2d1d_refuses_a_graded_start_with_adaptive_bdf():
    """As the other transients: the adaptive error control sets the start-up
    widths, so a graded start would be ignored."""
    model, kw = _model("sn-2d1d")
    with pytest.raises(ValueError, match="does not combine with adaptive control"):
        model.transient(T, DT, method="sn-2d1d", materials_at=_hot, device="cpu",
                        time=TimeControl(scheme="bdf3", startup="graded",
                                         adaptive=AdaptiveBDF(rtol=1e-3)), **kw)
