"""Step-wise time-dependent S_N transport with checkpoint / rollback.

:class:`SNTransientStepper` is the time loop of
:class:`~garnet.transient.TransientSNSolver` turned inside out: instead of one
``solve(t_end, dt)`` call that owns every piece of state in local variables,
the stepper keeps the march state on the object and advances it one step at a
time,

    stepper = SNTransientStepper(solver, time_scheme="backward-euler")
    stepper.initialize()                 # steady S_N state at t = 0
    stepper.advance(dt)                  # one step, to stepper.time
    snap = stepper.save_state()          # in-memory checkpoint
    stepper.advance(dt)
    stepper.restore_state(snap)          # back to the checkpoint, bit-exact

so that an *external* driver -- a preCICE participant loop or a MOOSE
``ExternalProblem`` -- can own the time loop, repeat a coupling window
(implicit coupling, fixed-point iterations) and cut a failed step. See
:mod:`garnet.rollback` for the generic controller and
:mod:`garnet.coupling_backends` for the preCICE and MOOSE adapters.

``TransientSNSolver.solve`` itself runs on this class, so the two share one
implementation: the stepper reproduces the former ``solve`` bit for bit at a
fixed step (checked on twelve configurations -- Cartesian and triangular
engines, BE/BDF2/BDF3/Crank-Nicolson, CMFD, P2, in-place material updates,
rebalance -- before and after the refactor, 2026-12-02).

What a checkpoint holds (:meth:`save_state`): the time and step counters, the
scalar and angular fluxes, the fission source, the precursor history, the
time scheme's carried-field history, the engine-held boundary/moment state,
the external input fields, and the output traces. Everything is deep-copied
(on the GPU: device copies), so a checkpoint is independent of later steps.
What it does *not* hold is the transport engine itself (operators, sweep
schedules, factorizations): those are a function of the materials and the
time-step shift, and the stepper re-synchronizes the engine to the restored
state before the next step (see :meth:`_sync_engine`).
"""

from __future__ import annotations

import copy
import io
import pickle
import time
from dataclasses import dataclass

import numpy as np

from .backend import asnumpy, synchronize


@dataclass
class StepInfo:
    """What one :meth:`SNTransientStepper.advance` did."""
    time: float              # end of the step
    dt: float
    power: float             # total fission source, P(0) = 1
    sweeps: int              # within-step fixed-point iterations
    seconds: float


class SNTransientStepper:
    """One S_N transient, advanced step by step, with checkpoints.

    Parameters
    ----------
    solver : a :class:`~garnet.transient.TransientSNSolver` -- the grid,
        kinetics, engine class and options. Its ``problem_at`` is used unless
        :attr:`problem_at` is replaced (a coupled run makes the materials a
        function of external fields, see :meth:`set_input`).
    tol_step, max_sweeps, anderson_depth, steady_kwargs, time_scheme,
    time_weight, verbose, rebalance, update_in_place : as for
        :meth:`TransientSNSolver.solve`.
    variable_dt : allow the step width to change between steps for the BDF
        schemes (variable-coefficient BDF, :meth:`BDF.prepare_step`). Backward
        Euler accepts any width without it (its only dt dependence is the
        collision shift). Off by default because the fixed-width path uses the
        exact coefficient tables, which the variable-coefficient formula
        reproduces only to round-off. The theta-method (w < 1) carries
        F^n / theta_n in its recursion and has no variable-width form here.
    """

    def __init__(self, solver, *, tol_step: float = 1e-6, max_sweeps: int = 200,
                 anderson_depth: int = 5, steady_kwargs: dict | None = None,
                 time_scheme: str = "backward-euler", time_weight: float | None = None,
                 verbose: int = 0, rebalance: bool = False,
                 update_in_place: bool = True, variable_dt: bool = False):
        from .timescheme import BDF, FrequencyTransform, TimeScheme, make_time_scheme
        self.solver = solver
        self.xp = solver.xp
        self.problem_at = solver.problem_at
        self._with_inputs = False
        self.tol_step = tol_step
        self.max_sweeps = max_sweeps
        self.anderson_depth = anderson_depth
        self.steady_kwargs = steady_kwargs
        self.verbose = verbose
        self.rebalance = rebalance
        self.update_in_place = update_in_place
        self.variable_dt = bool(variable_dt)
        kin = solver.kinetics
        self.beta = [float(b) for b in kin.beta]
        self.lam = [float(l) for l in kin.decay]
        scheme = make_time_scheme(time_scheme, time_weight)
        if isinstance(scheme, FrequencyTransform):
            raise NotImplementedError("FTM currently supports diffusion only, not S_N")
        if not scheme.is_bdf and any(b != 0.0 for b in self.beta):
            # The precursor substitution is of BDF form (see timescheme.py);
            # the theta-method carries F^n instead of past states and has no
            # matching treatment, so refuse rather than silently run a
            # mismatched-order scheme.
            raise NotImplementedError(
                f"{scheme.name} is prompt-only: its precursor treatment has "
                f"not been derived. Use time_scheme='backward-euler' or 'bdf2' "
                f"with delayed neutrons (beta != 0).")
        self.scheme = scheme
        # width changes: backward Euler always, BDF with variable_dt, else never
        self._be = type(scheme) is TimeScheme
        self._bdf = isinstance(scheme, BDF)
        self.inputs: dict = {}
        self._initialized = False

    # ---- properties ---------------------------------------------------------
    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    @property
    def power(self) -> float:
        return self._power[-1]

    @property
    def flux(self):
        """Scalar flux per group (backend arrays, the engine's cell layout)."""
        return list(self._phi)

    # ---- external fields ----------------------------------------------------
    def set_problem(self, problem_at, *, with_inputs: bool = False) -> None:
        """Replace the problem provider. ``with_inputs``: it is called as
        ``problem_at(t, inputs)`` with the external fields of
        :meth:`set_input` (a coupled run: cross sections from a temperature),
        else as ``problem_at(t)``. It returns (materials, material_map[,
        mix_material, mix_weight]) as for TransientSNSolver; return the SAME
        objects while nothing changed, or the engine is updated every step."""
        self.problem_at = problem_at
        self._with_inputs = bool(with_inputs)

    def set_input(self, name: str, values) -> None:
        """Store an external field (e.g. a temperature from the CFD side) for
        the problem provider (:meth:`set_problem` with ``with_inputs``). The
        values are copied to the host. Inputs are part of a checkpoint."""
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    def _problem_spec(self, t):
        if self._with_inputs:
            return self.solver._problem(self.problem_at(t, self.inputs))
        return self.solver._problem(self.problem_at(t))

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi_g / k0 per cell (backend array, engine cell
        layout): the fission source the power trace integrates, so its sum is
        :attr:`power`."""
        return self._S

    # ---- start ----------------------------------------------------------------
    def initialize(self, dt: float | None = None) -> None:
        """Steady S_N state at t = 0, critically adjusted (k0) and normalized
        to P(0) = 1, precursors at equilibrium. ``dt``: configure the marching
        engine for this first width now (as ``TransientSNSolver.solve`` does);
        otherwise the first :meth:`advance` does it."""
        s, xp = self.solver, self.xp
        synchronize(xp)
        self._t_start = time.perf_counter()
        prob = self._problem_spec(0.0)
        eng = s._engine(prob)
        G = self.G = eng.G
        kin = s.kinetics
        if kin.velocities.shape[-1] != G:
            raise ValueError("kinetics.velocities must have one entry per group")
        # CMFD needs face currents, which only the wavefront sweep accumulates.
        # Resolved before the (expensive) steady solve so misuse fails fast.
        can_cmfd = (getattr(eng, "T_CMFD_STEP", False)
                    and getattr(eng, "sweep_mode", "wavefront") == "wavefront")
        accel = s.step_acceleration
        if accel == "auto":
            accel = "cmfd" if can_cmfd else "none"
        elif accel == "cmfd" and not can_cmfd:
            raise ValueError(
                "step_acceleration='cmfd' needs an engine that accumulates face "
                "currents in its transient sweep (the Cartesian wavefront sweep; "
                "transient CMFD on the tri/prism mesh is Phase 3b)")
        self.accel = accel
        steady = eng.solve(**(self.steady_kwargs or dict(tol_k=1e-8, tol_source=1e-7)))
        if not steady.converged:
            raise RuntimeError(f"initial steady state did not converge: {steady}")
        self.steady = steady
        self.k0 = k0 = steady.k_eff
        self._eng, self._eng_prob, self._eng_theta = eng, prob, None
        self._sweeps_done, self._sweeps0 = 0, eng._sweep_count
        self._load_fields()
        ss, chi, scatter = self._ss, self._chi, self._scatter

        # Steady scalar flux, and its angular flux from one clean sweep of the
        # converged steady source. This psi seeds the very first time source
        # theta*psi_old; the engine owns its layout (per-cell on a Cartesian or
        # step-differenced mesh, per corner sub-volume for tri SCB) -- the
        # stepper only carries and scales it.
        phi = [xp.asarray(steady.flux[g]) for g in range(G)]
        S = self._fission_source(phi) / k0
        state = eng.t_state0()
        psi = []
        for g in range(G):
            qext = chi[g] * S
            for gf in range(G):
                sc = scatter[gf][g]
                if gf != g and sc is not None:
                    qext = qext + sc * phi[gf]
            psi_g, state[g] = eng.t_seed_psi(g, ss[g] * phi[g] + qext, state[g])
            psi.append(psi_g)
        self._phi, self._psi, self._state = phi, psi, state

        if dt is not None:
            self._dt_anchor = float(dt)
            self._configure(self._theta_for(1, float(dt)))

        scale = 1.0 / float(xp.sum(S))                  # P(0) = 1
        self._rescale(scale)
        S = S * scale
        self._S = S
        # inner-iteration count of the march only (the former loop started it
        # here, after the steady solve and the seeding sweeps)
        self._sweeps_done, self._sweeps0 = 0, self._eng._sweep_count
        self._initialized = True
        self._t, self._n = 0.0, 0
        self._t_anchor, self._n_anchor = 0.0, 0
        if dt is None:
            self._dt_anchor = None
        if s.on_step is not None:
            s.on_step(0.0, self._phi, 1.0)
        # equilibrium precursors
        self._C_hist = [[(self.beta[i] / self.lam[i]) * S for i in range(kin.n_families)]]
        self._history_limit = int(getattr(self.scheme, "max_order", 1))
        self._S_prev = S
        # Carried fields Psi (angular and its scalar integral), seeded from the
        # steady state; the scheme owns how they advance. One scheme instance
        # per field so each keeps its own history.
        self._sch_psi, self._sch_phi = self.scheme, copy.deepcopy(self.scheme)
        self._sch_psi.start(self._psi)
        self._sch_phi.start([p.copy() for p in self._phi])
        self._times, self._power, self._step_its = [0.0], [1.0], []

    # ---- engine bookkeeping -----------------------------------------------------
    def _load_fields(self):
        eng, xp, G = self._eng, self.xp, self.G
        self._ss = [xp.asarray(eng.ss_self[g]) for g in range(G)]
        self._nsf = [xp.asarray(eng.nsf[g]) for g in range(G)]
        self._chi = [xp.asarray(eng.chi[g]) for g in range(G)]
        self._scatter = [[None if sc is None else xp.asarray(sc) for sc in row]
                         for row in eng.scatter]

    def _fission_source(self, phi):
        return sum(self._nsf[g] * phi[g] for g in range(self.G))

    def _rescale(self, factor):
        for g in range(self.G):
            self._phi[g] = self._phi[g] * factor
            self._psi[g] = self._psi[g] * factor
        if hasattr(self._eng, "t_scale"):
            self._eng.t_scale(self._state, factor)

    def _shift_at_construction(self):
        return getattr(self.solver.engine_cls, "T_SHIFT_AT_CONSTRUCTION", False)

    def _rebuild(self, prob, theta):
        """A fresh marching engine for ``prob`` (with the collision shift baked
        in when the engine needs it at construction)."""
        self._sweeps_done += self._eng._sweep_count - self._sweeps0
        shift = dict(sigma_t_shift=theta) if self._shift_at_construction() else {}
        self._eng = self.solver._engine(prob, **shift)
        self._sweeps0 = self._eng._sweep_count
        self._eng_prob = prob
        self._eng_theta = None

    def _configure(self, theta):
        """Make the marching engine use the collision shift ``theta``."""
        if self._eng_theta == theta:
            return
        if self._shift_at_construction():
            self._rebuild(self._eng_prob, theta)
            self._load_fields()
        self._eng.t_setup(theta)
        self._eng_theta = list(theta)

    def _sync_engine(self, prob, theta):
        """Bring the engine to the materials ``prob`` and shift ``theta`` --
        the same sequence as the former fixed-step loop: materials first (in
        place when the engine can, else a rebuild), then the shift.

        The engine is compared with what it actually holds (``_eng_prob``,
        ``_eng_theta``), not with the previous step's problem: after a
        rollback the engine still holds the discarded step's materials, and
        comparing with the restored state's problem would skip the reload."""
        if any(a is not b for a, b in zip(prob, self._eng_prob)):
            if self.update_in_place and getattr(self._eng, "t_can_update", lambda: False)():
                self._eng.t_update_materials(*prob)
                self._eng_prob = prob
            else:
                # rebuilt with the shift it had (the former loop did the
                # same), or with the new one if it never had any
                held = self._eng_theta if self._eng_theta is not None else theta
                self._rebuild(prob, held)
                self._eng.t_setup(held)
                self._eng_theta = list(held)
            self._load_fields()
        self._configure(theta)

    def _theta_for(self, n, dt):
        """a0 theta_g, theta_g = 1/(v_g dt), in the former loop's operation
        order (a0 * (1/(v dt)), not a0/(v dt): they differ in the last bit)."""
        kin = self.solver.kinetics
        a0 = self.scheme.a0(n)
        return [a0 * (1.0 / (float(kin.velocities[g]) * dt)) for g in range(self.G)]

    # ---- one step ------------------------------------------------------------------
    def _target_time(self, dt):
        """End time of the next step. At a constant width it is anchor + m dt
        (so a fixed-step march hits n dt exactly, as the former loop did); a
        width change re-anchors at the current time."""
        if self._dt_anchor is None or dt != self._dt_anchor:
            return self._t + dt, True
        return self._t_anchor + (self._n - self._n_anchor + 1) * dt, False

    def advance(self, dt: float) -> StepInfo:
        """Advance one step of width ``dt`` to ``time + dt``.

        On failure (the within-step fixed point does not converge) a
        RuntimeError is raised and the stepper's state is undefined: restore a
        checkpoint (the coupling controllers do) before stepping again."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        s, xp, G = self.solver, self.xp, self.G
        scheme = self.scheme
        width_change = self._dt_anchor is not None and dt != self._dt_anchor
        if width_change and not (self._be or (self._bdf and self.variable_dt)):
            raise ValueError(
                f"step width changed ({self._dt_anchor:g} -> {dt:g}): only backward "
                f"Euler, or BDF with variable_dt=True, accept variable widths")
        t, reanchor = self._target_time(dt)
        n = self._n + 1
        step_t0 = time.perf_counter()
        s._cmfd_events = []
        if self._bdf and self.variable_dt:
            self._sch_psi.prepare_step(n, dt)
            self._sch_phi.prepare_step(n, dt)
        theta = self._theta_for(n, dt)
        bcoef_sum = sum(scheme.precursor_bcoef(n, self.beta, self.lam, dt))
        prob = self._problem_spec(t)
        self._sync_engine(prob, theta)
        eng = self._eng
        ss, nsf, scatter = self._ss, self._nsf, self._scatter
        kin = s.kinetics
        if kin.chi_delayed is not None:
            w_fis = [self._chi[g] - float(kin.chi_delayed[g]) * bcoef_sum for g in range(G)]
        else:
            w_fis = [self._chi[g] * (1.0 - bcoef_sum) for g in range(G)]

        # The carried Psi is fixed within the step; the time source is
        # a0*theta*Psi (its angular integral is the CMFD-level source).
        # For backward Euler these are just the previous step's psi/phi.
        psi_old = self._sch_psi.carried(n)
        phi_old = self._sch_phi.carried(n)
        decayed = scheme.precursor_decayed(n, self._C_hist, self._S_prev,
                                           self.beta, self.lam, dt)
        dsum = decayed[0]
        for d in decayed[1:]:
            dsum = dsum + d
        if kin.chi_delayed is not None:
            dsrc_g = [float(kin.chi_delayed[g]) * dsum for g in range(G)]
        else:
            dsrc_g = [self._chi[g] * dsum for g in range(G)]
        state = self._state
        tol_step = self.tol_step
        if self.accel == "cmfd":
            ctx = dict(G=G, k0=self.k0, theta=theta, ss=ss, scatter=scatter,
                       tol=min(1e-10, 0.1 * tol_step),
                       w_fis=w_fis, dsrc=dsrc_g, psi_old=psi_old,
                       state=state,
                       nsf_h=[asnumpy(nsf[g]).ravel() for g in range(G)],
                       w_fis_h=[asnumpy(w_fis[g]).ravel() for g in range(G)],
                       dsrc_h=[asnumpy(dsrc_g[g]).ravel() for g in range(G)],
                       phi_old_h=[asnumpy(p).ravel() for p in phi_old],
                       scatter_h=[[None if sc is None else asnumpy(sc).ravel()
                                   for sc in row] for row in scatter])

        from .transient import _ANDERSON_RESTART_GROWTH, _amplitude_error, _anderson_mix
        from .transient import _step_inner_floor
        # Whole-core balance for the amplitude half of the stopping test
        # (see TransientSolver.solve; audit O13). Integrated over angle the
        # per-ordinate time source theta * Psi becomes theta * phi_old, as
        # in the CMFD balance, so the sum over cells and groups needs no
        # angular flux.
        w_tot = sum(w_fis)
        fixed_total = sum(float(xp.sum(dsrc_g[g] + theta[g] * phi_old[g]))
                          for g in range(G))
        S = self._S
        rtol_floor = _step_inner_floor(fixed_total, float(xp.sum(w_tot * S)), tol_step)

        change = 1.0
        amplitude = np.inf
        change_prev = np.inf
        hist: list = []
        for sweep in range(1, self.max_sweeps + 1):
            sweep_t0 = time.perf_counter()
            rtol = (rtol_floor if sweep == 1
                    else min(1e-6, max(1e-3 * change, rtol_floor)))
            phi = self._phi
            phi_new = [None] * G
            psi_new = [None] * G
            for g in range(G):
                qext = w_fis[g] * S + dsrc_g[g]
                for gf in range(G):
                    sc = scatter[gf][g]
                    if gf != g and sc is not None:
                        src = phi_new[gf] if gf < g else phi[gf]  # Gauss-Seidel
                        qext = qext + sc * src
                p, ps, state[g] = eng.t_solve_group(
                    g, qext, psi_old[g], rtol, phi[g], state[g])
                phi_new[g] = xp.asarray(p)
                psi_new[g] = ps
            G_S = self._fission_source(phi_new) / self.k0
            delta = G_S - S
            change = float(xp.sqrt(xp.sum(delta * delta) / xp.sum(G_S**2)))
            w_delta = float(xp.sum(w_tot * delta))
            amplitude = _amplitude_error(fixed_total, w_delta)
            self._phi, self._psi = phi_new, psi_new
            denom = fixed_total - w_delta
            if self.rebalance and fixed_total > 0.0 and denom > 0.0:
                # whole-core balance pins the amplitude (TransientSolver)
                f = min(max(fixed_total / denom, 0.5), 2.0)
                G_S = G_S * f
                self._rescale(f)
                delta = G_S - S
            if self.verbose and self.verbose > 1:
                print(f"    sweep {sweep:3d}: change {change:.2e}, amplitude "
                      f"{amplitude:.2e} [{time.perf_counter() - sweep_t0:.1f} s]",
                      flush=True)
            if change < tol_step and amplitude < tol_step:
                S = G_S
                break
            if self.accel == "cmfd":
                # The coarse solve collapses the slow fission modes; on
                # fallback (non-finite/negative flux or a stalled coarse
                # fixed point) the plain Anderson iterate is used instead.
                cmfd_t0 = time.perf_counter()
                # coarse accuracy well below the current transport change
                ctx["coarse_rtol"] = max(1e-12, min(1e-6, 1e-3 * change))
                S_c = s._cmfd_step(eng, G_S, self._phi, ctx)
                if self.verbose and self.verbose > 1 and s._cmfd_events:
                    tm = getattr(eng, "t_cmfd_times", {})
                    parts = ", ".join(f"{k} {v:.1f}" for k, v in tm.items())
                    print(f"      CMFD {s._cmfd_events[-1]} "
                          f"[{time.perf_counter() - cmfd_t0:.1f} s: {parts}, gmres "
                          f"{getattr(s, '_gmres_seconds', 0.0):.1f}]", flush=True)
                    if tm:
                        tm.clear()
                if isinstance(S_c, tuple):
                    S_c, X = S_c
                    new_phi = [xp.asarray(X[g].reshape(self._phi[g].shape))
                               for g in range(G)]
                    if hasattr(eng, "t_prolong"):
                        eng.t_prolong(state, self._phi, new_phi)
                    self._phi = new_phi
                if S_c is not None:
                    S = S_c
                    hist = []      # stale pairs: the map just changed
                    change_prev = change
                    continue
            if change > _ANDERSON_RESTART_GROWTH * change_prev:
                hist = []
            change_prev = change
            hist.append((S, G_S))
            hist = hist[-self.anderson_depth:]
            S = G_S
            if len(hist) >= 2:
                S = _anderson_mix(hist, S, xp)
        else:
            raise RuntimeError(
                f"time step at t={t:g} s did not converge "
                f"({self.max_sweeps} sweeps, source change {change:.2e}, "
                f"amplitude error {amplitude:.2e})")

        # Precursors first: they must see the same step index (hence the
        # same a0) the flux solve just used. Then advance the carried fields.
        C = scheme.precursor_update(n, self._C_hist, S, self._S_prev,
                                    self.beta, self.lam, dt)
        self._C_hist = [C] + self._C_hist[:self._history_limit - 1]
        self._S_prev = S
        self._S = S
        self._sch_psi.push(self._psi)
        self._sch_phi.push(self._phi)

        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = self._t, self._n, dt
        self._t, self._n = t, n
        P = float(xp.sum(S))
        self._times.append(t)
        self._power.append(P)
        self._step_its.append(sweep)
        if s.on_step is not None:
            s.on_step(t, self._phi, P)
        if self.verbose:
            synchronize(xp)
            ev = ""
            if s._cmfd_events:
                kinds = [e[0] for e in s._cmfd_events]
                ev = (f", CMFD {kinds.count('ok')} ok / {kinds.count('source-only')} "
                      f"source-only / {kinds.count('stalled')} stalled"
                      f" / {kinds.count('negative')} negative, last {s._cmfd_events[-1]}")
            print(f"  t = {t:8.4f} s   P/P0 = {P:.6f}   ({sweep} sweeps, "
                  f"{time.perf_counter() - step_t0:.1f} s{ev})", flush=True)
        return StepInfo(time=t, dt=dt, power=P, sweeps=sweep,
                        seconds=time.perf_counter() - step_t0)

    # ---- checkpoints -------------------------------------------------------------
    _STATE_KEYS = ("_t", "_n", "_t_anchor", "_n_anchor", "_dt_anchor", "_phi", "_psi",
                   "_S", "_S_prev", "_C_hist", "_state", "_sch_psi", "_sch_phi",
                   "inputs", "_times", "_power", "_step_its")

    def save_state(self) -> dict:
        """An in-memory checkpoint of the march state (deep copy: device
        arrays are copied on the device). Restorable any number of times."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        # one deepcopy call: aliasing inside the state (the P_L registry is
        # one dict shared by every group's entry) is preserved in the copy
        snap = copy.deepcopy({k: getattr(self, k) for k in self._STATE_KEYS})
        snap["_scheme_is_psi"] = True           # self.scheme is _sch_psi
        return snap

    def restore_state(self, snap: dict) -> None:
        """Return to a checkpoint. The snapshot itself is not consumed (it is
        copied again), so one checkpoint serves every coupling iteration. The
        engine is re-synchronized lazily: the next :meth:`advance` reloads
        the materials and the shift it needs."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        snap = copy.deepcopy(snap)
        snap.pop("_scheme_is_psi", None)
        for k in self._STATE_KEYS:
            setattr(self, k, snap[k])
        self.scheme = self._sch_psi             # precursors use the psi scheme

    def state_to_bytes(self, snap: dict | None = None) -> bytes:
        """Serialize a checkpoint (default: the current state) to bytes, for a
        host that stores opaque backups (MOOSE ``Backup``, restart files).
        Device arrays are brought to the host. Only load bytes you wrote:
        the format is a pickle."""
        snap = self.save_state() if snap is None else snap
        host = _to_host(snap)
        buf = io.BytesIO()
        pickle.dump(host, buf, protocol=pickle.HIGHEST_PROTOCOL)
        return buf.getvalue()

    def state_from_bytes(self, data: bytes) -> dict:
        """Inverse of :meth:`state_to_bytes`: a checkpoint on this stepper's
        backend, ready for :meth:`restore_state`."""
        return _to_backend(pickle.loads(data), self.xp)

    # ---- results ---------------------------------------------------------------------
    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        from .transient import TransientResult
        xp = self.xp
        synchronize(xp)
        inner = self._sweeps_done + self._eng._sweep_count - self._sweeps0
        return TransientResult(
            times=np.array(self._times), power=np.array(self._power), k0=self.k0,
            steady=self.steady, flux=xp.stack(self._phi),
            precursors=xp.stack(self._C_hist[0]),
            total_inner_iterations=inner,
            solve_seconds=time.perf_counter() - self._t_start, device=self.solver.device,
            step_iterations=list(self._step_its),
        )


# ---- host <-> backend conversion of nested checkpoint structures -------------------
def _is_device_array(x):
    return type(x).__module__.split(".")[0] == "cupy"


class _DeviceArray:
    """A device array copied to the host for serialization. Tagged so that
    :func:`_to_backend` puts it back on the device and leaves the arrays the
    engine itself keeps on the host (e.g. the Cartesian sweep's incoming
    boundary fluxes) as NumPy arrays."""
    __slots__ = ("host",)

    def __init__(self, host):
        self.host = host

    def __getstate__(self):
        return self.host

    def __setstate__(self, host):
        self.host = host


def _to_host(obj, memo=None):
    """Deep copy with every CuPy array replaced by a tagged NumPy copy."""
    memo = {} if memo is None else memo
    if id(obj) in memo:
        return memo[id(obj)]
    if _is_device_array(obj):
        out = _DeviceArray(asnumpy(obj))
    elif isinstance(obj, np.ndarray):
        out = obj.copy()
    elif isinstance(obj, dict):
        out = {}
        memo[id(obj)] = out
        for k, v in obj.items():
            out[k] = _to_host(v, memo)
        return out
    elif isinstance(obj, list):
        out = []
        memo[id(obj)] = out
        out.extend(_to_host(v, memo) for v in obj)
        return out
    elif isinstance(obj, tuple):
        out = tuple(_to_host(v, memo) for v in obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        out = copy.copy(obj)
        memo[id(obj)] = out
        out.__dict__.update({k: _to_host(v, memo) for k, v in vars(obj).items()})
        return out
    else:
        out = obj
    memo[id(obj)] = out
    return out


def _to_backend(obj, xp, memo=None):
    """Inverse of :func:`_to_host`: tagged arrays go to backend ``xp`` (NumPy
    on a CPU solver), every other array stays where it was saved."""
    memo = {} if memo is None else memo
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, _DeviceArray):
        out = xp.asarray(obj.host)
    elif isinstance(obj, np.ndarray):
        out = obj
    elif isinstance(obj, dict):
        out = {}
        memo[id(obj)] = out
        for k, v in obj.items():
            out[k] = _to_backend(v, xp, memo)
        return out
    elif isinstance(obj, list):
        out = []
        memo[id(obj)] = out
        out.extend(_to_backend(v, xp, memo) for v in obj)
        return out
    elif isinstance(obj, tuple):
        out = tuple(_to_backend(v, xp, memo) for v in obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        out = copy.copy(obj)
        memo[id(obj)] = out
        out.__dict__.update({k: _to_backend(v, xp, memo) for k, v in vars(obj).items()})
        return out
    else:
        out = obj
    memo[id(obj)] = out
    return out
