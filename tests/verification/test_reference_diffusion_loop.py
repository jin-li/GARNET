"""The frozen diffusion loop (garnet.reference.diffusion_loop, transient.py at
ddf4523) against the live TransientSolver, which since 2026-12-09 marches on
the shared driver (garnet.time_march over the loop's step body) and hands the
FTM family to this frozen loop. Bit for bit: FTM (routed), adaptive BDF with
automatic order (time_march.adaptive_march), fixed BDF2 and CN across an event
(time_march.march; restart and theta re-seed through the loop's hooks).
results/time-unify/step5_compare.py / step5_adaptive.py cover 20 fixed and 3
adaptive cases on two-group x-z and r-z cores."""

import numpy as np
import pytest

import test_kinetics_reference as R
from garnet.reference.diffusion_loop import TransientSolver as ReferenceSolver
from garnet.transient import TransientSolver

STEP = R._step_problem(R._one_group(), R._one_group(R.STEP))
CASES = {
    "ftm-bdf2": dict(dt=R.T_END / 40, time_scheme="ftm-bdf2"),
    "adaptive-ftm2": dict(dt=1e-3, time_scheme="ftm2", step_solver="monolithic",
                          multigroup_kwargs={"rtol": 1e-13},
                          adaptive_ftm={"rtol": 1e-4, "min_dt": 1e-10}),
    "adaptive-bdf3": dict(dt=1e-3, time_scheme="bdf3", step_solver="monolithic",
                          multigroup_kwargs={"rtol": 1e-13},
                          adaptive_bdf={"rtol": 1e-4, "automatic_order": True}),
    "bdf2-event": dict(dt=R.T_END / 40, time_scheme="bdf2",
                       bdf_restart_times=[R.T_END / 2]),
    "cn-event": dict(dt=R.T_END / 40, time_scheme="crank-nicolson",
                     bdf_restart_times=[R.T_END / 2]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_reference_loop_runs_and_equals_the_live_solver(case):
    results = [cls(R.GRID, STEP, R.KIN, bc="reflective", device="cpu").solve(
        t_end=R.T_END, tol_step=1e-12, **CASES[case]) for cls in (ReferenceSolver, TransientSolver)]
    np.testing.assert_array_equal(results[0].times, results[1].times)
    np.testing.assert_array_equal(results[0].power, results[1].power)
    reference = R._step_reference(R._one_group(), R._one_group(R.STEP), R.KIN,
                                  [R.T_END])[0]
    assert results[0].power[-1] == pytest.approx(reference, rel=5e-3)   # ftm-bdf2 at T/40: 1.0e-3
