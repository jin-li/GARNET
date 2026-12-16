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
import time

import numpy as np

from .backend import asnumpy, synchronize
from .kinetics_stepper import KineticsStepper, StepInfo  # noqa: F401 (StepInfo re-exported)
from .timescheme import ThetaMethod, TimeScheme


class SNTransientStepper(KineticsStepper):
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
    variable_dt : use the variable-coefficient BDF formula
        (:meth:`BDF.prepare_step`) on every step, equal widths included.
        Every scheme accepts a width change without it (since 2026-12-16):
        BDF takes the variable-coefficient formula on the steps whose
        history holds another width and the exact coefficient table while
        the widths are equal (so a constant-width march is bit for bit what
        it was); the theta-method rescales its carried explicit half to the
        new width (:meth:`ThetaMethod.prepare_step`). The two differ only in
        round-off at equal widths (BDF3 and higher; BDF1 and BDF2 agree bit
        for bit). :func:`garnet.time_march.march` sets it on a list of
        widths, as before.
    """

    # k0: the t = 0 eigenvalue every step divides the fission source by --
    # checkpointed, so a restore onto a stepper initialized from other inputs
    # continues the saved march (plan, round item 6)
    _MARCH_KEYS = ("_phi", "_psi", "_S", "_S_prev", "_C_hist", "_state", "_sch_psi",
                   "_sch_phi", "_restart_pending", "_rate_end", "_rate_end_psi", "k0")
    #: garnet.time_march.march passes the schedule's step ends (``advance(h,
    #: to=t)``), as to the diffusion stepper: the step ends exactly there, and
    #: problem_at is evaluated there (review 2.1, 2026-12-16)
    exact_targets = True
    #: with anderson_depth 1 (plain Picard), the sweeps in a row whose
    #: fission-source update reverses the previous one (cosine < -1/2) with
    #: no contraction over the period (change > 0.9 x two sweeps before),
    #: after which the step switches to Anderson over two pairs (_step)
    CYCLE_SWEEPS = 3
    #: steps that made that switch (a diagnostic, not checkpointed)
    cycle_switches = 0
    #: with the whole-core rebalance on and plain Picard, a sweep whose
    #: amplitude error W(delta) / Fx reverses sign with at least this ratio to
    #: the previous one (and contracts over the period, else it is the 2-cycle
    #: above) is a rebalance overshoot; CYCLE_SWEEPS of them in a row relax
    #: the rebalance (_step, _relaxed_rebalance)
    REFLECT_RATIO = -0.5
    #: steps whose rebalance was relaxed (a diagnostic, not checkpointed)
    rebalance_relaxations = 0

    def __init__(self, solver, *, tol_step: float = 1e-6, max_sweeps: int = 200,
                 anderson_depth: int = 5, steady_kwargs: dict | None = None,
                 time_scheme: str = "backward-euler", time_weight: float | None = None,
                 verbose: int = 0, rebalance: bool = False,
                 update_in_place: bool = True, variable_dt: bool = False,
                 initial_steady=None):
        from .timescheme import BDF, FrequencyTransform, make_time_scheme
        super().__init__(solver)
        self.tol_step = tol_step
        self.max_sweeps = max_sweeps
        self.anderson_depth = anderson_depth
        self.steady_kwargs = steady_kwargs
        # a converged steady result of the same discretization (``solver``,
        # ``raw``; see SDPNTransientStepper): no eigen solve of its own
        self.initial_steady = initial_steady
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
        self._be = type(scheme) is TimeScheme
        self._bdf = isinstance(scheme, BDF)
        # Moving fuel (garnet.precursor_drift), in the engine's cell layout:
        # (nx, ny) on the 2-D Cartesian engine (an nz = 1 grid), the grid's
        # shape on the triangular engines; an engine with another layout
        # (the 2D/1D stacked planes) gives it once built (t_drift_layout)
        if getattr(solver, "precursor_flow", None) is not None:
            self._make_drift(field_shape=self._drift_field_shape(solver.grid))

    def _drift_field_shape(self, grid):
        from .grid import Grid
        if isinstance(grid, Grid):
            if tuple(grid.shape)[-1] != 1:
                raise NotImplementedError(
                    "precursor drift with S_N on a Cartesian grid: the 2-D engine (a Grid "
                    "with nz = 1), or the 2D/1D transient (method='sn-2d1d') in 3-D")
            return tuple(grid.shape[:2])
        return None

    def _accepts_width(self, dt) -> bool:
        # Every scheme takes any width (_prepare_widths). Until 2026-12-16
        # only backward Euler did unless variable_dt was set, and model
        # steppers could not set it: a MOOSE cut-back, a rollback retry or a
        # preCICE remainder sub-step raised under BDF2 and Crank-Nicolson
        # (review 1.8).
        return True

    def _prepare_widths(self, n, dt):
        """Make both scheme copies (psi and phi) ready for step ``n`` of width
        ``dt``. ``variable_dt``: the variable-coefficient formula on every step
        (BDF.prepare_step). Otherwise BDF keeps the exact coefficient table
        while the widths the step's order reaches back over all equal ``dt``,
        and takes the variable-coefficient formula when one differs. The
        width is recorded either way (BDF.push files the prepared width), so a
        later change knows the history. The theta-method's prepare_step is
        a no-op at an unchanged width and rescales its carried half at a new
        one; backward Euler has nothing to prepare."""
        from .timescheme import BDF
        for sch in (self._sch_psi, self._sch_phi):
            if self.variable_dt or not isinstance(sch, BDF):
                sch.prepare_step(n, dt)
                continue
            if len(sch.width_history) < sch.order_at(n) - 1:
                # a history without widths: a checkpoint written before
                # 2026-12-16, when the fixed-width path filed none. Its steps
                # had the anchored width, the only one it then accepted.
                if self._dt_anchor is not None and dt != self._dt_anchor:
                    raise ValueError(
                        f"step width changed ({self._dt_anchor:g} -> {dt:g}) on a "
                        "checkpoint without step-width history (written before "
                        "2026-12-16): restore it on a stepper with variable_dt=True "
                        "and the same width, or march at its width")
                sch.prepare_uniform(n, dt)
            else:
                # equal widths: the exact table, bit for bit the former
                # fixed-width path; after a width change, the formula
                sch.prepare_step(n, dt, exact_uniform=True)

    def restart(self) -> None:
        """A discontinuity before the next step (an event: the materials jump
        there). BDF discards its history (next step at order one); the
        theta-method re-seeds its explicit half at the event's right side, as
        the diffusion transient (:meth:`_reseed_theta`)."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        self._C_hist = self._C_hist[:1]
        if isinstance(self.scheme, ThetaMethod):
            self._restart_pending = True       # re-seed F^n on the next step
        else:
            self._sch_psi.start(self._psi)
            self._sch_phi.start([p.copy() for p in self._phi])

    # ---- adaptive control (garnet.time_march) -----------------------------------------
    def error_state(self):
        """The fields of the adaptive error estimate, as in the diffusion
        transient: the scalar flux per group, then the precursors per family."""
        return list(self._phi) + list(self._C_hist[0])

    @staticmethod
    def _adopt_steady(eng, initial):
        """The steady engine and result of ``initial`` in place of ``eng``'s
        own solve, after checking they are the same discretization: the same
        engine class and device, quadrature, spatial scheme and cross-section
        fields (the engine-held flux moments of a P_L solve come with it)."""
        given, raw = getattr(initial, "solver", None), getattr(initial, "raw", None)
        if given is None or raw is None:
            raise TypeError("initial_steady must be a steady result with its eigen solver "
                            "(``solver``) and result (``raw``): a model's "
                            "steady(method, keep_solver=True)")
        if not getattr(raw, "converged", False):
            raise ValueError("initial_steady must be a converged steady result")
        if type(given) is not type(eng) or getattr(given, "xp", None) is not eng.xp:
            raise ValueError("initial_steady was solved by another S_N engine or device")
        same = (getattr(given, "scheme", None) == getattr(eng, "scheme", None)
                and getattr(given, "_aniso", False) == getattr(eng, "_aniso", False))
        for name in ("mu", "eta", "xi", "w"):
            a, b = getattr(given, name, None), getattr(eng, name, None)
            same = same and ((a is None and b is None)
                             or (a is not None and b is not None
                                 and np.array_equal(np.asarray(asnumpy(a)),
                                                    np.asarray(asnumpy(b)))))
        for name in ("st", "ss_self", "nsf", "chi"):
            same = same and all(
                np.array_equal(np.asarray(asnumpy(x)), np.asarray(asnumpy(y)))
                for x, y in zip(getattr(given, name), getattr(eng, name)))
        if not same:
            raise ValueError("initial_steady is another discretization or problem: its "
                             "quadrature, scheme or cross sections differ from the "
                             "transient's at t = 0")
        return given, raw

    def _local_rates(self, eng, phi, C):
        """The local part of (1/v) dphi_g/dt with an engine's materials:
        -sigma_t phi + self-scatter + in-scatter + prompt fission + delayed
        emission, and the fission source. Streaming (-div J) is not in it:
        it does not depend on the materials."""
        iso, st, source = self._local_terms(eng, phi, C)
        return [iso[g] - st[g] * phi[g] for g in range(self.G)], source

    def _local_terms(self, eng, phi, C):
        """(isotropic source, Sigma_t, fission source) of an engine's
        materials at the flux ``phi`` and precursors ``C``: the isotropic part
        is self-scatter + in-scatter + prompt fission + delayed emission, the
        same on every ordinate; Sigma_t without the engine's time shift."""
        xp, G, kin = self.xp, self.G, self.solver.kinetics
        st = [xp.asarray(eng.st[g]) for g in range(G)]
        shift = getattr(eng, "sigma_t_shift", None)
        if shift is not None:        # the tri engine folds the time shift into st
            st = [st[g] - float(shift[g]) for g in range(G)]
        ss = [xp.asarray(eng.ss_self[g]) for g in range(G)]
        nsf = [xp.asarray(eng.nsf[g]) for g in range(G)]
        chi = [xp.asarray(eng.chi[g]) for g in range(G)]
        source = sum(nsf[g] * phi[g] for g in range(G)) / self.k0
        beta_total = sum(self.beta)
        delayed = sum(lam * c for lam, c in zip(self.lam, C))
        rates = []
        for g in range(G):
            if kin.chi_delayed is not None:
                cd = float(kin.chi_delayed[g])
                emission = (chi[g] - cd * beta_total) * source + cd * delayed
            else:
                emission = chi[g] * ((1.0 - beta_total) * source + delayed)
            r = emission + ss[g] * phi[g]
            for gf in range(G):
                sc = eng.scatter[gf][g]
                if gf != g and sc is not None:
                    r = r + xp.asarray(sc) * phi[gf]
            extra = getattr(eng, "t_local_source", None)
            if extra is not None:         # e.g. the 2D/1D axial leakage -L_z phi
                r = r + extra(g, phi[g])
            rates.append(r)
        return rates, st, source

    def _reseed_theta(self, eng, before, dt):
        """Re-seed the theta-method at an event, as the diffusion transient:
        F^n at the event's right side, from this step's (end-of-step)
        materials -- an O(h) approximation of problem_at(t_e+), so the step
        stays second order. With no streaming apply: at fixed psi only the
        local terms jump, so per ordinate
        (1/v) dpsi_m/dt(t_e+) = (1/v) dpsi_m/dt(t_e-) + d(q_iso) - d(Sigma_t) psi_m,
        the left limit from the last step's identity a0 theta (psi - Psi)
        (0 at the steady state), and the scalar flux likewise; the increment
        over the step is v dt times that. ``before``: the local terms of the
        pre-event engine."""
        G, kin = self.G, self.solver.kinetics
        phi, psi = self._phi, self._psi
        iso_a, st_a, source = self._local_terms(eng, phi, self._C_hist[0])
        iso_b, st_b, _ = before
        inc_phi, inc_psi = [], []
        for g in range(G):
            d_iso, d_st = iso_a[g] - iso_b[g], st_a[g] - st_b[g]
            vdt = float(kin.velocities[g]) * dt
            inc_phi.append(vdt * (self._rate_end[g] + d_iso - d_st * phi[g]))
            rate = eng.t_cell_to_psi(d_iso) - eng.t_cell_to_psi(d_st) * psi[g]
            if self._rate_end_psi is not None:
                rate = rate + self._rate_end_psi[g]
            inc_psi.append(vdt * rate)
        self._sch_psi.start(list(psi), increment=inc_psi)
        self._sch_phi.start([p.copy() for p in phi], increment=inc_phi)
        self._S_prev = source

    def startup_rates(self, h):
        """``(rates, source)`` for the explicit-Euler prediction of a step of
        width ``h`` with no history (t = 0, a restart), as the diffusion
        transient's ``startup_rates``: ``rates[g]`` = (1/v_g) dphi_g/dt at the
        right limit, with the materials probed just after the current time,
        and the fission source there. S_N has no streaming apply, and
        needs none: across a material jump at fixed psi only the local terms
        change, so (1/v) dphi/dt at the right limit is the left-limit rate
        (0 at the critical steady state, else the last step's identity
        a0 theta (phi - Phi)) plus the local terms with the new materials
        minus those with the old."""
        s, xp, G, kin = self.solver, self.xp, self.G, self.solver.kinetics
        phi, C = self._phi, self._C_hist[0]
        engines = {}

        def engine(spec):
            if all(a is b for a, b in zip(spec, self._eng_prob)):
                return self._eng
            key = tuple(id(a) for a in spec)
            if key not in engines:
                engines[key] = s._engine(spec)
            return engines[key]

        before = self._problem_spec(self._t)
        after = self._problem_spec(self._t + 1e-6 * h)
        rates_after, source = self._local_rates(engine(after), phi, C)
        if all(a is b for a, b in zip(after, before)):
            jump = [0.0] * G
        else:
            rates_before, _ = self._local_rates(engine(before), phi, C)
            jump = [a - b for a, b in zip(rates_after, rates_before)]
        return [self._rate_end[g] + jump[g] for g in range(G)], source

    def enable_order_selection(self):
        """Let the adaptive controller choose the BDF order (BDF schemes)."""
        self._sch_psi.enable_order_selection()
        self._sch_phi.enable_order_selection()

    def select_order(self, order):
        self._sch_psi.select_order(order)
        self._sch_phi.select_order(order)

    # ---- properties ---------------------------------------------------------
    @property
    def flux(self):
        """Scalar flux per group (backend arrays, the engine's cell layout)."""
        return list(self._phi)

    # ---- external fields ----------------------------------------------------
    def _problem_spec(self, t):
        return self.solver._problem(self._raw_problem(t))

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
        layout = getattr(eng, "t_drift_layout", None)
        if self._drift is not None and layout is not None:
            self._drift.set_layout(*layout())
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
        drift = self._drift
        if drift is not None and s.step_acceleration == "cmfd":
            # the step CMFD's coarse balance carries a fixed delayed source;
            # "auto" keeps it for the steps whose field is at rest
            raise NotImplementedError("precursor drift does not combine with "
                                      "step_acceleration='cmfd' yet")
        self.accel = accel
        drift_hook = None
        if drift is not None and drift.moving(0.0):
            from ._kinetics import DelayedEmission
            drift_hook = drift.eigen_hook(self.beta, None, DelayedEmission(kin, G))
        if self.initial_steady is not None and drift_hook is not None:
            raise NotImplementedError(
                "initial_steady with a moving precursor field: a steady result does not "
                "carry the drift; let the stepper solve its own t = 0 state")
        if self.initial_steady is not None:
            adopt = getattr(eng, "t_adopt_steady", None)
            if adopt is not None:                       # the 2D/1D engine
                steady = adopt(self.initial_steady)
            else:
                eng, steady = self._adopt_steady(eng, self.initial_steady)
        elif drift_hook is not None:
            # The eigenproblem emits the drifting families' decay. Its CMFD
            # outer acceleration solves a coarse problem without the drift
            # (a wrong eigenpair), so this solve is plain power iteration.
            # (An engine whose acceleration carries the drift keeps it: the
            # 2D/1D engine, whose CMFD is its axial coupling.)
            keep = getattr(eng, "T_DRIFT_IN_ACCELERATION", False)
            eng.delayed_drift = drift_hook
            if not keep:
                outer, eng.outer_acceleration = eng.outer_acceleration, "power"
            try:
                from .precursor_drift import DRIFT_STEADY_TOLERANCE
                steady = eng.solve(**(self.steady_kwargs or DRIFT_STEADY_TOLERANCE))
            finally:
                if not keep:
                    eng.outer_acceleration = outer
                eng.delayed_drift = None
        else:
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
        # moving fuel: the steady source also carries the drift's emission
        extra = None if drift_hook is None else drift_hook(S)
        for g in range(G):
            qext = chi[g] * S
            if extra is not None and np.ndim(extra[g]):
                qext = qext + extra[g]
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
        self._start_clock(dt)
        # no on_step here: it sees accepted steps only, never the initial
        # state, as the diffusion transient (docs/transient_api.md; until
        # 2026-12-16 the S_N and 2D/1D steppers also called it at t = 0)
        # equilibrium precursors (moving fuel: the drifting equilibrium)
        if drift is not None and drift.moving(0.0):
            self._C_hist = [drift.initial(self.beta, S)]
        else:
            self._C_hist = [[(self.beta[i] / self.lam[i]) * S
                             for i in range(kin.n_families)]]
            if drift is not None:            # at rest: the local equilibrium
                drift.start_from(self._C_hist[0])
        self._history_limit = int(getattr(self.scheme, "max_order", 1))
        self._S_prev = S
        # Carried fields Psi (angular and its scalar integral), seeded from the
        # steady state; the scheme owns how they advance. One scheme instance
        # per field so each keeps its own history.
        self._sch_psi, self._sch_phi = self.scheme, copy.deepcopy(self.scheme)
        self._sch_psi.start(self._psi)
        self._sch_phi.start([p.copy() for p in self._phi])
        self._restart_pending = False
        # (1/v) dphi/dt per group at the current state: 0 at the critical
        # steady state; after a step, the step's own identity a0 theta (phi -
        # Phi_carried) (see startup_prediction)
        self._rate_end = [0.0] * G
        self._rate_end_psi = None                      # 0: the steady state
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

    def _theta_for(self, n, dt, scheme=None):
        """a0 theta_g, theta_g = 1/(v_g dt), in the former loop's operation
        order (a0 * (1/(v dt)), not a0/(v dt): they differ in the last bit)."""
        kin = self.solver.kinetics
        a0 = (self.scheme if scheme is None else scheme).a0(n)
        return [a0 * (1.0 / (float(kin.velocities[g]) * dt)) for g in range(self.G)]

    # ---- one step ------------------------------------------------------------------
    def _target_time(self, dt):
        """End time of the next step. At a constant width it is anchor + m dt
        (so a fixed-step march hits n dt exactly, as the former loop did); a
        width change re-anchors at the current time."""
        if self._dt_anchor is None or dt != self._dt_anchor:
            return self._t + dt, True
        return self._t_anchor + (self._n - self._n_anchor + 1) * dt, False

    def _step(self, t, n, dt):
        """One step of width ``dt`` to time ``t`` (step index ``n``)."""
        s, xp, G = self.solver, self.xp, self.G
        s._cmfd_events = []
        # A restart (event) discards the multistep history; the theta-method
        # re-seeds its explicit half at the event's right side (restart()):
        # the pre-event local terms come from the engine as it stands, before
        # it is brought to this step's materials (possibly in place).
        reseed, self._restart_pending = self._restart_pending, False
        before = (self._local_terms(self._eng, self._phi, self._C_hist[0])
                  if reseed else None)
        sch_psi, sch_phi = self._sch_psi, self._sch_phi
        scheme = sch_psi                          # precursors use the psi scheme
        self._prepare_widths(n, dt)
        theta = self._theta_for(n, dt, scheme)
        bcoef_sum = sum(scheme.precursor_bcoef(n, self.beta, self.lam, dt))
        prob = self._problem_spec(t)
        self._sync_engine(prob, theta)
        eng = self._eng
        if reseed:
            self._reseed_theta(eng, before, dt)
        ss, nsf, scatter = self._ss, self._nsf, self._scatter
        kin = s.kinetics
        if kin.chi_delayed is not None:
            w_fis = [self._chi[g] - float(kin.chi_delayed[g]) * bcoef_sum for g in range(G)]
        else:
            w_fis = [self._chi[g] * (1.0 - bcoef_sum) for g in range(G)]

        # The carried Psi is fixed within the step; the time source is
        # a0*theta*Psi (its angular integral is the CMFD-level source).
        # For backward Euler these are just the previous step's psi/phi.
        psi_old = sch_psi.carried(n)
        phi_old = sch_phi.carried(n)
        drift = self._drift
        drift_now = drift is not None and drift.needed(t, isinstance(scheme, ThetaMethod))
        if drift_now:
            # D(S) = lambda C(S) - (beta - bcoef) S, as in the diffusion step:
            # D(0) here, the whole D(S) at every sweep
            from ._kinetics import DelayedEmission
            from .timescheme import BDF
            emission = DelayedEmission(kin, G)
            removed = scheme.precursor_bcoef(n, self.beta, self.lam, dt)
            if isinstance(scheme, ThetaMethod):
                drift.prepare_step(t, None, dt, self._C_hist[0], self.beta, removed, None,
                                   theta=scheme.w, previous=(self._S_prev, self.beta))
            else:
                history = (scheme._history(self._C_hist, n) if isinstance(scheme, BDF)
                           else scheme._history(self._C_hist))
                drift.prepare_step(t, scheme.a0(n), dt, history, self.beta, removed, None)
            dsrc_g = drift.delayed(None, self._chi, emission)
        else:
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
        accel = "none" if drift_now else self.accel   # (moving fuel: no step CMFD)
        if accel == "cmfd":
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
        from .transient import _amplitude_tolerance, _step_inner_floor, _step_not_converged
        # Whole-core balance for the amplitude half of the stopping test
        # (see TransientSolver.solve; audit O13). Integrated over angle the
        # per-ordinate time source theta * Psi becomes theta * phi_old, as
        # in the CMFD balance, so the sum over cells and groups needs no
        # angular flux.
        w_tot = sum(w_fis)
        if drift_now:              # the drift's linear part in the rebalance
            w_tot = w_tot + drift.emission_weight
        fixed_total = sum(float(xp.sum(dsrc_g[g] + theta[g] * phi_old[g]))
                          for g in range(G))
        S = self._S
        # Amplitude target in units of the delayed source, as in
        # TransientSolver.solve (_amplitude_tolerance; V&V 2026-12).
        # Ported from main eac961a (TransientSNSolver.solve).
        delayed_total = sum(float(xp.sum(dsrc_g[g])) for g in range(G)
                            if np.ndim(dsrc_g[g]))
        emission_total = float(xp.sum(w_tot * S))
        amplitude_tol = _amplitude_tolerance(
            tol_step, fixed_total, delayed_total, emission_total, S.dtype)
        rtol_floor = _step_inner_floor(
            fixed_total, emission_total, tol_step, amplitude_tol)

        change = 1.0
        amplitude = np.inf
        change_prev = np.inf
        confirming = False
        anderson_used = False
        hist: list = []
        depth = self.anderson_depth
        watch = depth < 2                 # plain Picard: watch for a 2-cycle (below)
        prev_delta, reversals, changes = None, 0, []
        rebalancing = bool(self.rebalance or drift_now)
        omega, prev_w_delta, reflected = 1.0, None, []   # rebalance relaxation (below)
        for sweep in range(1, self.max_sweeps + 1):
            sweep_t0 = time.perf_counter()
            rtol = (rtol_floor if sweep == 1
                    else min(1e-6, max(1e-3 * change, rtol_floor)))
            phi = self._phi
            phi_new = [None] * G
            psi_new = [None] * G
            if drift_now:
                dsrc_g = drift.delayed(S, self._chi, emission)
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
            if rebalancing and fixed_total > 0.0 and denom > 0.0:
                # whole-core balance pins the amplitude (TransientSolver; with
                # drift always, as the diffusion step's default); omega < 1
                # once the step has detected an overshoot (below)
                f = fixed_total / denom
                if omega != 1.0:
                    f = 1.0 + omega * (f - 1.0)
                f = min(max(f, 0.5), 2.0)
                G_S = G_S * f
                self._rescale(f)
                delta = G_S - S
            if self.verbose and self.verbose > 1:
                print(f"    sweep {sweep:3d}: change {change:.2e}, amplitude "
                      f"{amplitude:.2e} [{time.perf_counter() - sweep_t0:.1f} s]",
                      flush=True)
            if change < tol_step and amplitude < amplitude_tol:
                if anderson_used and not confirming:
                    # Confirm with a clean Picard sweep, as in
                    # TransientSolver.solve and the SDP1/SDPN loops: an
                    # Anderson iterate can dip W(delta) through or near
                    # zero while the step is unconverged (bl20 S_N, dt
                    # 10 ms, tol_step 1e-8: W(delta)/Fx -1.2e-7 then
                    # -3.7e-9 against a target of 5e-9, -1.1e-8 on the
                    # next clean sweep; power error 3.7 x tol_step).
                    # A failed confirmation keeps the Anderson history,
                    # as in all the step loops (study 2026-12-05):
                    # restarting from Picard after each failed
                    # confirmation cycled for 300+ sweeps at tol_step
                    # 1e-10 on the same core.
                    # Ported from main ed10404 (TransientSNSolver.solve).
                    confirming = True
                    S = G_S
                    continue
                S = G_S
                break
            confirming = False
            if accel == "cmfd":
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
            if watch:
                # Picard (depth 1) caught in a 2-cycle: each update reverses
                # the last. On a small leaky prism core (2D/1D, the clamped
                # rebalance, dt <= 1.25 ms) it never converged (200 sweeps,
                # amplitude error 1.1); Anderson over two pairs converges in
                # 10-11 sweeps. Depth 2 for every step instead doubled the
                # sweeps of a near-critical 24-layer core (339 -> 765 over 6
                # steps; depth 3 did not converge), whose Picard updates keep
                # their direction, so it is switched on only for a step
                # whose updates reverse CYCLE_SWEEPS sweeps in a row
                # (2026-12-16).
                # A reversing update that still contracts over a period is a
                # converging oscillation, left to Picard: switching those
                # (a top-half insertion on a 4-layer 2D/1D core, tol_step
                # 1e-9) stalled Anderson at the amplitude noise level.
                changes.append(change)
                if prev_delta is not None:
                    dot = float(xp.sum(delta * prev_delta))
                    norms = float(xp.sqrt(xp.sum(delta * delta)
                                          * xp.sum(prev_delta * prev_delta)))
                    cycling = (dot < -0.5 * norms and len(changes) >= 3
                               and change > 0.9 * changes[-3])
                    reversals = reversals + 1 if cycling else 0
                    if reversals >= self.CYCLE_SWEEPS:
                        depth, watch = 2, False
                        self.cycle_switches += 1
                    # The converging oscillation of the clamped rebalance
                    # itself: W(delta) / Fx flips sign every sweep with a
                    # ratio d near -1 (the 2-cycle above is d <= -1).
                    # Measured on the prism core (2026-12-16): d -0.93 to
                    # -0.96 at BE dt 1.25 ms from t = 12.5 ms (118-181
                    # sweeps a step at tol_step 1e-6, 200 and
                    # StepNotConverged at 1e-7 to 1e-9), -0.90 to -0.98 for
                    # CN at 2.5 ms, -0.63 to -1.1 for BE, BDF2, BDF3 at
                    # 2.5 ms (22-183 sweeps; BDF3 failed at the default
                    # 1e-6); the inner solves met their rtol throughout.
                    # The weight 1 overshoots (_relaxed_rebalance: why, and
                    # the measured cure): CYCLE_SWEEPS such sweeps in a row
                    # lower it, and these steps take 9-17 sweeps. Only a
                    # reversal that contracts (not cycling) counts, so a
                    # step that reaches the 2-cycle switch and every step
                    # whose amplitude keeps its sign (24-layer FD core 339
                    # sweeps, 12-layer nodal 350, the 4-layer test core) is
                    # unchanged bit for bit (2026-12-16).
                    ratio = (w_delta / prev_w_delta
                             if prev_w_delta is not None and prev_w_delta != 0.0 else 0.0)
                    if (rebalancing and watch and len(changes) >= 3 and not cycling
                            and ratio < self.REFLECT_RATIO):
                        reflected.append(ratio)
                    else:
                        reflected = []
                    if len(reflected) >= self.CYCLE_SWEEPS:
                        if omega == 1.0:
                            self.rebalance_relaxations += 1
                        omega = self._relaxed_rebalance(omega, reflected[-2:])
                        reflected = []
                prev_delta = delta
                prev_w_delta = w_delta
            if change > _ANDERSON_RESTART_GROWTH * change_prev:
                hist = []
            change_prev = change
            hist.append((S, G_S))
            hist = hist[-depth:]
            S = G_S
            if len(hist) >= 2:
                S = _anderson_mix(hist, S, xp)
                anderson_used = True
        else:
            raise _step_not_converged(t, self.max_sweeps, change, amplitude, amplitude_tol,
                                      tol_step, fixed_total, emission_total, S.dtype)

        # Precursors first: they must see the same step index (hence the
        # same a0) the flux solve just used. Then advance the carried fields.
        if drift_now:
            C = drift.update(S)
            drift.commit(t)
        else:
            C = scheme.precursor_update(n, self._C_hist, S, self._S_prev,
                                        self.beta, self.lam, dt)
            if drift is not None:            # a field at rest: the local path
                drift.commit_static(t, C)
        self._C_hist = [C] + self._C_hist[:self._history_limit - 1]
        self._S_prev = S
        self._S = S
        self._rate_end = [theta[g] * (self._phi[g] - phi_old[g]) for g in range(G)]
        # per ordinate too, for a theta re-seed at a later event
        self._rate_end_psi = ([theta[g] * (self._psi[g] - psi_old[g]) for g in range(G)]
                              if isinstance(self.scheme, ThetaMethod) else None)
        self._sch_psi.push(self._psi)
        self._sch_phi.push(self._phi)
        return float(xp.sum(S)), sweep

    @staticmethod
    def _relaxed_rebalance(omega, ratios):
        """The rebalance weight omega (f -> 1 + omega (f - 1)) after sweeps
        whose amplitude error W(delta) / Fx changed by the per-sweep ratios
        ``ratios`` (negative: an overshoot) under the weight ``omega``.

        Why the rebalance overshoots. f = Fx / (Fx - W(delta)) gives the
        swept iterate the whole-core balance of a source in which every
        emitted neutron, fission or fixed (delayed plus the time source
        theta psi_old), yields the same fission. In the one-mode picture
        G(S) = rho_s S + rho_f Fx (emission units) the rebalanced Picard map
        has the amplitude ratio d = rho_s - omega rho_f (omega = 1: the plain
        rebalance; omega = 0: no rebalance, d = rho_s), exact (d = 0) only
        where rho_f = rho_s / omega. On the 2D/1D prism core the fixed source
        is mostly the thermal time source theta_2 phi_2 (theta_2 = 1/(v_2 dt)
        = 4e-3 at 1.25 ms), and a thermal neutron yields about twice the
        fission of a fission neutron born fast in that leaky 20 cm core.
        Measured 2026-12-16 (BE, dt 1.25 ms, t = 12.5 ms, tol_step 1e-8):
        without rebalance d = 0.961 (= rho_s), with it -0.943, so rho_f =
        1.90; omega = 0.515 below predicts d = 0.961 - 0.515 x 1.90 = -0.02,
        measured -0.022, after which the step converged in 10 more sweeps
        at the next mode's ratio (+0.26). At dt 2.5 ms (step 2): rho_s 0.975,
        d -0.74, omega 0.573, predicted -0.01, measured -0.03. d <= -1 is the
        Picard 2-cycle (CYCLE_SWEEPS, left to Anderson); -1 < d < -1/2 took
        22 to 200+ sweeps a step (_step).

        The cure. Taking rho_s = 1 (the time shift and beta take a few
        percent off the prompt multiplication), d = 1 - omega rho_f gives
        omega' = omega / (1 - d) (the Aitken weight); for rho_s < 1 the new
        ratio is (1 - rho_s) d / (1 - d) from omega = 1, still small.
        ``ratios``: the last two, whose geometric mean is the per-sweep d
        (consecutive ratios alternate, e.g. -0.926 / -0.958, a second mode
        beating with the first). Kept in [1/4, 1]: an overshoot only lowers
        the weight, and d < -3 is far outside what was measured."""
        d = -float(np.sqrt(ratios[-1] * ratios[-2])) if len(ratios) > 1 else float(ratios[-1])
        return min(max(omega / (1.0 - d), 0.25), 1.0)

    def _on_step_flux(self):
        """The scalar flux handed to ``on_step``: a private copy per group
        (the march's own arrays are the BDF history: editing them in place
        made the next Cartesian step diverge, review 2.15), in the grid
        layout as documented, (nx, ny, 1) per group for the 2-D Cartesian
        engine whose march runs on (nx, ny)."""
        shape = tuple(int(n) for n in self.solver.grid.shape)
        size = int(np.prod(shape))
        return [p.reshape(shape).copy() if p.size == size else p.copy()
                for p in self._phi]

    def _after_step(self, t, P, sweep, step_t0):
        s, xp = self.solver, self.xp
        if s.on_step is not None:
            s.on_step(t, self._on_step_flux(), P)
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

    # ---- checkpoints -------------------------------------------------------------
    def _after_restore(self):
        self.scheme = self._sch_psi             # precursors use the psi scheme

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
            # the per-step record every method's result carries (T7, 2026-12-11)
            **self._march_record(), **self._drift_traces(),
        )
