"""SP_N/SDP_N transients of a CylindricalModel (r-z), which no test ran
(review 2026-12-15, section 1 "How such gaps hide"; wave 3 group D,
2026-12-16).

A two-group r-z core (fuel cylinder r < 20 cm, 10 < z < 30 cm, in a 30 x
40 cm reflector, vacuum outside), "sp3" and "sdp2" through
``CylindricalModel.transient(method=...)``:

* the null transient stays at P = 1 (measured 7.5e-9 sp3, 6.7e-9 sdp2
  under backward Euler);
* a step in the fuel's thermal absorption (+-0.0005, +-474 pcm): after the
  prompt jump the power grows on the stable period of the one-family
  inhour equation with the STATIC reactivity of the method's own steady
  solves, omega = lambda rho / (beta - rho) (negligible Lambda: omega Lambda
  ~ 1e-5 against rho ~ 5e-3). Measured over 0.2-0.3 s at BDF2, dt 10 ms:
  -2.4e-3 relative (sp3, sdp2, rho > 0) and -1.8e-4 (rho < 0); the
  prompt-jump estimate P = beta / (beta - rho) exp(omega t) is 1.1 % above
  P(0.3 s) (0.03 % for rho < 0). The diffusion transient of the same model
  goes the same way, 0.26 % apart at 0.3 s (3.9085 sp3 against 3.9185).

Broken on purpose (2026-12-16), each fails here: the stepper's r-z metric
weight of the time source dropped (SDPNTransientStepper._src_w = None after
initialize): the null transient leaves P = 1 by 1.0; the transient run on
the x-z Cartesian metric (Grid.cylindrical_metrics -> None inside
transient(), the reference omega from the r-z steady solves): the period
misses by 10 %.
"""

import functools

import numpy as np
import pytest

from garnet import CylindricalModel, Kinetics, Material, TimeControl

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]], total=[0.24, 0.83])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]], total=[0.26, 1.11])
BETA, DECAY = 0.0065, 0.08
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[BETA], decay=[DECAY])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
PERTURBED = {"up": FUEL.replace(name="fuel", sigma_a=[0.010, 0.0795]),
             "down": FUEL.replace(name="fuel", sigma_a=[0.010, 0.0805])}


@functools.lru_cache(maxsize=None)
def _model():
    return (CylindricalModel(radius=30.0, height=40.0, cells=(6, 8)).fill(REFL)
            .add_box(FUEL, r=(0, 20), z=(10, 30)).set_kinetics(KIN))


@functools.lru_cache(maxsize=None)
def _reactivity(method, step):
    model = _model()
    k0 = model.steady(method, device="cpu", **TIGHT).k_eff
    k1 = model.with_materials({"fuel": PERTURBED[step]}).steady(method, device="cpu",
                                                                 **TIGHT).k_eff
    return (k1 - k0) / k1


@functools.lru_cache(maxsize=None)
def _step_run(method, step):
    hot = PERTURBED[step]
    return _model().transient(0.3, 0.01, method=method,
                              materials_at=lambda t: {"fuel": hot} if t > 0 else {},
                              device="cpu", tol_step=1e-11, steady_kwargs=TIGHT,
                              time=TimeControl(scheme="bdf2"))


def _period(run):
    times, power = np.asarray(run.times), np.asarray(run.power)
    i, j = int(np.argmin(abs(times - 0.2))), int(np.argmin(abs(times - 0.3)))
    return float(np.log(power[j] / power[i]) / (times[j] - times[i]))


@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_null_rz_transient_stays_critical(method):
    """Measured 7.5e-9 / 6.7e-9 off P = 1 (backward Euler, 5 ms steps).
    Broken (time source without the r-z metric): 1.0 off."""
    run = _model().transient(0.03, 0.005, method=method, device="cpu", tol_step=1e-11,
                             steady_kwargs=TIGHT)
    assert run.method == method and len(run.power) == 7
    assert np.abs(np.asarray(run.power) - 1.0).max() < 1e-7


@pytest.mark.parametrize("step", ["up", "down"])
@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_rz_step_follows_the_inhour_period(method, step):
    """The stable period after the prompt jump against the one-family
    inhour omega of the static reactivity: measured -2.4e-3 (up) and
    -1.8e-4 (down) relative, bound 1e-2; the prompt-jump estimate within 2 %
    (1.1 % / 0.03 %). Broken (x-z metric in the transient): 10 % off."""
    rho = _reactivity(method, step)
    omega = DECAY * rho / (BETA - rho)
    assert (rho > 0) == (step == "up") and 3e-3 < abs(rho) < 6e-3
    run = _step_run(method, step)
    assert _period(run) / omega - 1.0 == pytest.approx(0.0, abs=1e-2)
    jump = BETA / (BETA - rho) * np.exp(omega * 0.3)
    assert run.power[-1] / jump - 1.0 == pytest.approx(0.0, abs=2e-2)


def test_rz_sp3_and_diffusion_transients_agree_in_sign_and_size():
    """The same step through the r-z diffusion transient: P(0.3 s) 3.9185
    against SP3's 3.9085 (0.26 %; bound 2 %), and 0.5729 for both on the
    way down."""
    for step in ("up", "down"):
        sp3 = _step_run("sp3", step).power[-1]
        diffusion = _step_run("diffusion", step).power[-1]
        assert (sp3 > 1.0) == (diffusion > 1.0) == (step == "up")
        assert sp3 / diffusion - 1.0 == pytest.approx(0.0, abs=2e-2)
