"""The diffusion transient (:class:`~garnet.transient.TransientSolver`) as a
step-wise, checkpointable solver for coupling hosts (:mod:`garnet.rollback`,
:mod:`garnet.coupling_backends`).

``TransientSolver.solve`` runs its march as closures over one shared state
(``step_once`` = one pass of the former loop body, ``capture`` / ``restore`` =
the march state, ``set_target`` = the end of the next step); ``solve`` loops
over ``step_once`` itself, so the stepper and ``solve`` are the same code path
(a fixed-width march through the stepper is bit-identical to ``solve``).

Two modes:

* fixed steps (the default): one step per :meth:`advance`, every time scheme
  -- backward Euler, BDF (any width: variable coefficients), the
  theta-method / Crank-Nicolson (constant width), FTM / FTM2 / FTM-BDF2 --
  both step solvers (fixed point, monolithic with implicit feedback),
  batching, meshes;
* adaptive (``adaptive_bdf`` or ``adaptive_ftm``, with the coupled run's
  horizon ``t_end``): :meth:`advance` is a coupling WINDOW -- the controller
  chooses the steps inside it (rejections included) and lands exactly on
  the window end, which it treats as one more stop like an alignment time.
  So a windowed march equals ``solve`` with ``step_alignment_times`` at the
  window ends -- or, with ``restart_windows`` (the default for adaptive BDF),
  with ``bdf_restart_times`` there: partner fields held per window make the
  cross sections jump at window starts, and a BDF error estimate across a
  jump fails at any width, so the history restarts there like at an event
  (adaptive FTM's step doubling needs no restart). Restarts and alignment
  times inside (0, t_end) work as in ``solve``. The controller state
  (proposed width, rejection streak, order) is part of the checkpoint.

Graded startup drives the widths itself and stays with ``solve``; fixed-step
restarts / alignment (indexed on a precomputed schedule) too.

March state (checkpointed, :meth:`save_state`): the step count, the flux (restored
in place: it aliases the batch stack and the Krylov workspaces), fission
source, precursors and their history, the time-scheme object (its history),
controller state and all result traces, plus this stepper's clock anchoring
and inputs. Not checkpointed: fields, operators, workspaces -- a restore
invalidates the field key, so the next step rebuilds them -- and the work
counters.
"""

from __future__ import annotations

import copy
import io
import pickle

import numpy as np

from .backend import asnumpy
from .rollback import to_backend, to_host

_FIXED_ONLY_REFUSED = ("bdf_restart_times", "step_alignment_times")


class DiffusionTransientStepper:
    """One diffusion transient, advanced step by step, with checkpoints.

    solver : a :class:`~garnet.transient.TransientSolver`.
    solve_options : keyword arguments of :meth:`TransientSolver.solve`
        (tol_step, time_scheme, step_solver, rebalance, ...), except the
        schedule-driving ones (adaptive_bdf, adaptive_ftm, bdf_restart_times,
        step_alignment_times, a graded bdf_startup), refused here.
    """

    def __init__(self, solver, *, t_end: float | None = None,
                 restart_windows: bool | None = None, **solve_options):
        self.adaptive = (solve_options.get("adaptive_bdf") is not None
                         or solve_options.get("adaptive_ftm") is not None)
        if self.adaptive and t_end is None:
            raise ValueError("adaptive stepping needs the coupled run's horizon t_end")
        if not self.adaptive:
            for key in _FIXED_ONLY_REFUSED:
                if solve_options.get(key) is not None:
                    raise NotImplementedError(f"{key} with fixed steps is not supported "
                                              f"by the stepper (use solve, or adaptive)")
        if solve_options.get("bdf_startup", "uniform") != "uniform":
            raise NotImplementedError("a graded bdf_startup drives the widths: use solve")
        self.solver = solver
        self.t_end = None if t_end is None else float(t_end)
        #: adaptive BDF: restart the history at every window start (default):
        #: with partner fields held per window the cross sections jump there,
        #: and a BDF error estimate across a jump cannot pass at any width.
        #: Adaptive FTM (step doubling) needs no restart.
        self.restart_windows = (solve_options.get("adaptive_bdf") is not None
                                if restart_windows is None else bool(restart_windows))
        self.options = solve_options
        self.xp = solver.xp
        self.inputs: dict = {}
        self._provider = None
        self._march = None

    # ---- external fields ----------------------------------------------------------
    def set_problem(self, problem_at, *, with_inputs: bool = False) -> None:
        """``problem_at(t)`` or, with ``with_inputs``, ``problem_at(t, inputs)``
        (cross sections from external fields, :meth:`set_input`). Return the
        SAME objects while nothing changed (the solver rebuilds on identity)."""
        if with_inputs:
            self._provider = problem_at
            self.solver.problem_at = lambda t: self._provider(t, self.inputs)
        else:
            self.solver.problem_at = problem_at

    def set_input(self, name: str, values) -> None:
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    # ---- march ----------------------------------------------------------------------
    def initialize(self, dt: float) -> None:
        """Steady state at t = 0 (critically adjusted, P(0) = 1, precursors at
        equilibrium) and the step operators for the first width ``dt``."""
        dt = float(dt)
        t_end = self.t_end if self.adaptive else dt
        self._march = self.solver.solve(t_end=t_end, dt=dt, _march_only=True, **self.options)
        self._t_anchor, self._n_anchor, self._dt_anchor = 0.0, 0, dt
        self._windows = 0

    @property
    def time(self) -> float:
        return float(self._march.time())

    @property
    def step_count(self) -> int:
        return int(self._march.step_count()) - 1

    @property
    def power(self) -> float:
        return float(self._march.power())

    @property
    def flux(self):
        return self._march.flux()

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi_g / k0 per cell (backend array): the source
        whose (volume-weighted) sum is :attr:`power`."""
        return self._march.fission_source()

    def _target_time(self, dt):
        """End of the next step (fixed) or window (adaptive): anchor + m dt at
        a constant width (a fixed march hits n dt exactly, as solve does); a
        width change re-anchors at the current time."""
        count = self._windows if self.adaptive else self.step_count
        if dt != self._dt_anchor:
            return self.time + dt, True
        return self._t_anchor + (count - self._n_anchor + 1) * dt, False

    def advance(self, dt: float):
        """One step of width ``dt`` to ``time + dt``. Backward Euler, BDF and
        FTM accept any width; the theta-method / Crank-Nicolson only its first."""
        from .timescheme import ThetaMethod
        if self._march is None:
            raise RuntimeError("call initialize() first")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.adaptive:
            return self._advance_window(dt)
        if dt != self._dt_anchor and isinstance(self._march.scheme(), ThetaMethod):
            raise ValueError("the theta-method carries F^n of its width: no width change")
        t, reanchor = self._target_time(dt)
        t_before, n_before = self.time, self.step_count
        self._march.set_target(t, dt)
        while self.step_count == n_before:
            self._march.step_once()
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = t_before, n_before, dt
        return self.time

    def _advance_window(self, dt):
        """Adaptive: march to the window end ``time + dt`` (anchored like the
        fixed steps), the controller choosing the steps inside."""
        end, reanchor = self._target_time(dt)
        if end > self.t_end * (1 + 1e-12) + 1e-14:
            raise ValueError(f"window end {end:g} beyond the horizon t_end = {self.t_end:g}")
        t_before, n_before = self.time, self._windows
        if self.restart_windows and self._windows > 0:
            self._march.restart_now()
        self._march.set_horizon(end)
        while self.time < end - 1e-14 * max(1.0, abs(end)):
            self._march.step_once()
        self._windows += 1
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = t_before, n_before, dt
        return self.time

    # ---- checkpoints ------------------------------------------------------------------
    def save_state(self) -> dict:
        if self._march is None:
            raise RuntimeError("call initialize() first")
        return dict(march=self._march.capture(), inputs=copy.deepcopy(self.inputs),
                    clock=(self._t_anchor, self._n_anchor, self._dt_anchor, self._windows))

    def restore_state(self, snapshot: dict) -> None:
        self._march.restore(snapshot["march"])
        self.inputs = copy.deepcopy(snapshot["inputs"])
        self._t_anchor, self._n_anchor, self._dt_anchor, self._windows = snapshot["clock"]

    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        snapshot = self.save_state() if snapshot is None else snapshot
        buf = io.BytesIO()
        pickle.dump(to_host(snapshot), buf, protocol=pickle.HIGHEST_PROTOCOL)
        return buf.getvalue()

    def state_from_bytes(self, data: bytes) -> dict:
        return to_backend(pickle.loads(data), self.xp)

    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        return self._march.result()
