"""Crank-Nicolson on non-uniform widths in the diffusion steppers (code
review 2026-12-15, wave 2 follow-up, 2026-12-16).

The theta-method carries the (1 - w) v h F^n half of each step, and the
diffusion loop's ``ThetaMethod.prepare_step`` rescales it to the new width,
so a width change needs no refusal. Both diffusion steppers refused one
anyway:

* ``DiffusionDriverStepper.advance`` (the driver of ``TransientSolver.solve``
  through ``garnet.time_march.march``): NotImplementedError "explicit
  nonuniform steps currently support BDF and FTM schemes only";
* ``DiffusionTransientStepper.advance`` (``Model.stepper`` for diffusion):
  ValueError "the theta-method carries F^n of its width".

Both are removed. The checks: on the one-group ramp of
test_kinetics_reference (Radau reference), CN on alternating 0.6h / 1.4h
widths is second order, through ``solve`` and through the stepper.

Breaks checked on 2026-12-16, each by putting the refusal back in memory
(monkeypatching ``advance`` to raise on a width change under ThetaMethod):
both tests fail with the restored error.
"""

import numpy as np
import pytest

import test_kinetics_reference as R
from garnet.diffusion_stepper import DiffusionTransientStepper
from garnet.transient import TransientSolver

NS = (40, 80, 160)


def _alternating(n):
    """n widths alternating 0.6h and 1.4h, summing to T_END exactly."""
    h = R.T_END / n
    widths = np.tile([0.6 * h, 1.4 * h], n // 2)
    widths[-1] += R.T_END - widths.sum()
    return widths


def test_cn_on_alternating_widths_is_second_order_through_solve():
    errors = [abs(R._solve(R._ramp_problem(), dt=_alternating(n),
                           time_scheme="crank-nicolson").power[-1]
                  / R.RAMP_REFERENCE - 1.0) for n in NS]
    assert R._observed_order(errors) == pytest.approx(2.0, abs=0.1)


def test_cn_on_alternating_widths_is_second_order_through_the_stepper():
    errors = []
    for n in NS:
        solver = TransientSolver(R.GRID, R._ramp_problem(), R.KIN, bc="reflective",
                                 device="cpu")
        stepper = DiffusionTransientStepper(solver, t_end=R.T_END, tol_step=1e-12,
                                            time_scheme="crank-nicolson")
        widths = _alternating(n)
        stepper.initialize(float(widths[0]))
        for w in widths:
            stepper.advance(float(w))
        assert stepper.time == pytest.approx(R.T_END, rel=1e-12)
        errors.append(abs(stepper.power / R.RAMP_REFERENCE - 1.0))
    assert R._observed_order(errors) == pytest.approx(2.0, abs=0.1)
