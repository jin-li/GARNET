"""The SPN / SDPN transient as a step-wise, checkpointable solver.

:class:`SDPNTransientStepper` is ``TransientSDPNSolver.solve``'s loop (also
``TransientSPNSolver``, and ``TransientSPNSolver(order=0)`` = SP1, i.e. P1 /
diffusion kinetics through the moment-block machinery) as an object a coupling
host advances step by step and rolls back (:mod:`garnet.rollback`,
:mod:`garnet.coupling_backends`). The solvers' ``solve`` delegates to it.

March state (checkpointed): the moment state U per group, the fission source
S, the precursors C, plus the clock / inputs / traces of
:class:`~garnet.kinetics_stepper.KineticsStepper`. The operators (fields,
the theta-shifted moment blocks, preconditioners, precursor elimination
weights) depend only on the materials and the step width: they are not
checkpointed but rebuilt when what they hold differs from what the next step
needs -- other materials (identity, as the former loop compared) or another
width. Backward Euler: any width is accepted (the former fixed-step loop is
the constant-width special case, reproduced bit for bit).
"""

from __future__ import annotations

import time

import numpy as np

from ._kinetics import DelayedEmission
from .backend import synchronize
from .kinetics_stepper import KineticsStepper


class SDPNTransientStepper(KineticsStepper):
    """One SPN / SDPN transient, advanced step by step, with checkpoints.

    solver : a :class:`~garnet.transient.TransientSDPNSolver` (or SPN / SDP3
        subclass) -- grid, kinetics, order, boundary conditions, linear solver.
    tol_step, max_sweeps, anderson_depth, steady_kwargs, verbose : as for
        :meth:`TransientSDPNSolver.solve`.
    """

    _MARCH_KEYS = ("_U", "_S", "_C")
    _WIDTH_HINT = "(backward Euler accepts any width)"

    def __init__(self, solver, *, tol_step: float = 1e-6, max_sweeps: int = 200,
                 anderson_depth: int = 5, steady_kwargs: dict | None = None,
                 verbose: bool = False):
        super().__init__(solver)
        self.tol_step = tol_step
        self.max_sweeps = max_sweeps
        self.anderson_depth = anderson_depth
        self.steady_kwargs = steady_kwargs
        self.verbose = verbose
        kin = solver.kinetics
        self.beta, self.lam = kin.beta, kin.decay
        self.inner_total = 0                 # all work, rolled-back steps included

    # ---- start ----------------------------------------------------------------
    def initialize(self, dt: float | None = None) -> None:
        """Steady SDPN state at t = 0 (critically adjusted, P(0) = 1, equilibrium
        precursors). ``dt``: build the step operators for this width now (as
        the former fixed-step loop did); otherwise the first advance does."""
        from .solver import SDPNEigenSolver
        from .transient import _volume_weights
        s, xp, kin = self.solver, self.xp, self.solver.kinetics
        beta, lam = self.beta, self.lam
        synchronize(xp)
        self._t_start = time.perf_counter()
        mats, mmap = self._raw_problem(0.0)
        eig_cls = type(f"_SDPN{s.order}Eig", (SDPNEigenSolver,),
                       {"_order": s.order, "_coeffs": s._coeffs, "_g_coeffs": s._g_coeffs})
        # The steady state seeds the marching state, so it must live in the
        # same (possibly symmetrized) moment basis as the transient operators.
        eig = eig_cls(s.grid, mats, mmap, bc=s.bc,
                      device="cpu" if xp is np else "gpu", dtype=s.dtype,
                      active=s.active, mask_bc=s.mask_bc,
                      symmetrize=s._symmetrize, marshak_vacuum=s.marshak_vacuum)
        G = self.G = eig.n_groups
        M = self.M = s.order + 1
        if len(kin.velocities) != G:
            raise ValueError("kinetics.velocities must have one entry per group")
        steady = eig.solve(**(self.steady_kwargs or dict(tol_k=1e-8, tol_source=1e-7)))
        if not steady.converged:
            raise RuntimeError(f"initial steady state did not converge: {steady}")
        self.steady = steady
        self.k0 = k0 = steady.k_eff
        self._vol_w = _volume_weights(s.grid, xp, s.dtype)

        fields = eig.fields
        self._w_phi = eig.ops[0].phi0_weights          # phi0 = w_phi . U
        self._w_src = eig.ops[0].src_weights           # isotropic source row weights
        tw = self._tw = eig.ops[0].time_weights        # exact time matrix / theta
        # The P0 neutron balance as a combination of the moment rows:
        # p0_row^T tw = w_phi gives it the time term theta * phi0, and in every
        # basis (plain U-form, diagonal similarity, congruence) it then carries
        # the isotropic source at weight p0_row . w_src = 1. Its whole-core sum
        # drives the amplitude half of the stopping test (audit O13).
        self._p0_row = np.linalg.solve(np.array(tw, dtype=float).T,
                                       np.array(self._w_phi, dtype=float))
        self._p0_src = float(self._p0_row @ np.array(self._w_src, dtype=float))

        state = [x.copy() for x in eig.state]          # (M, *grid) per group
        phi0 = [self._phi0_of(state[g]) for g in range(G)]
        S = fields.fission_source(phi0) / k0
        scale = 1.0 / self._total_power(S)            # P(0) = 1
        for g in range(G):
            state[g] *= scale
        S = S * scale
        self._U, self._S = state, S
        self._C = [(beta[i] / lam[i]) * S for i in range(kin.n_families)]

        # Precursor elimination with the delayed spectrum, as in
        # TransientSDP1Solver / TransientSolver (chi is the total spectrum).
        self._delayed = DelayedEmission(kin, G)
        self._fields, self._ops_prob, self._ops_dt = fields, (mats, mmap), None
        if dt is not None:
            self._build(float(dt))
        self._start_clock(dt)
        self._times, self._power, self._step_its = [0.0], [1.0], []

    # ---- helpers ---------------------------------------------------------------
    def _total_power(self, src):
        xp, vol_w = self.xp, self._vol_w
        return float(xp.sum(src if vol_w is None else src * vol_w))

    def _phi0_of(self, state_g):
        w_phi = self._w_phi
        p = w_phi[0] * state_g[0]
        for j in range(1, self.M):
            if w_phi[j] != 0.0:
                p = p + w_phi[j] * state_g[j]
        return p

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi0_g / k0 per cell (backend array): the source
        whose (volume-weighted) sum is :attr:`power`."""
        return self._S

    @property
    def flux(self):
        """Scalar flux phi0 per group (backend arrays)."""
        return [self._phi0_of(u) for u in self._U]

    def _build(self, dt):
        """Step operators for the held fields at width ``dt``: the theta-shifted
        moment blocks and the precursor elimination weights."""
        s, kin, G = self.solver, self.solver.kinetics, self.G
        beta, lam = self.beta, self.lam
        self._removed = [float(beta[i] / (1.0 + lam[i] * dt)) for i in range(kin.n_families)]
        self._w_fis = self._delayed.fission_weights(self._removed, self._fields.chi)
        self._w_tot = sum(self._w_fis)
        self._inv_vdt = [1.0 / (kin.velocities[g] * dt) for g in range(G)]
        self._ops, self._preconds = s._build_ops(self.xp, self._fields, self._inv_vdt, G)
        self._src_w = getattr(self._ops[0], "rhs_weight", None)
        self._ops_dt = dt

    def _sync(self, prob, dt):
        """Bring the operators to the materials ``prob`` and the width ``dt``,
        comparing with what they hold (after a rollback they may hold a
        discarded step's materials)."""
        from .transient import _masked_fields
        s = self.solver
        mats, mmap = prob
        if mats is not self._ops_prob[0] or mmap is not self._ops_prob[1]:
            self._fields = _masked_fields(self.xp, s.grid, mats, mmap, s.dtype, s.active)
            self._ops_prob = (mats, mmap)
            self._build(dt)
        elif self._ops_dt != dt:
            self._build(dt)

    # ---- one step ------------------------------------------------------------------
    def _step(self, t, n, dt):
        from .transient import (_amplitude_error, _amplitude_tolerance, _anderson_mix,
                                _step_inner_floor)
        xp, kin, G, M = self.xp, self.solver.kinetics, self.G, self.M
        beta, lam = self.beta, self.lam
        tol_step = self.tol_step
        self._sync(self._raw_problem(t), dt)
        fields, ops, preconds = self._fields, self._ops, self._preconds
        w_fis, w_tot, src_w, inv_vdt = self._w_fis, self._w_tot, self._src_w, self._inv_vdt
        tw, w_src, p0_row, p0_src = self._tw, self._w_src, self._p0_row, self._p0_src
        phi0_of = self._phi0_of
        state, S, C = self._U, self._S, self._C

        state_old = [x.copy() for x in state]
        dsrc = self._delayed.project(
            [(lam[i] / (1.0 + lam[i] * dt)) * C[i] for i in range(kin.n_families)],
            fields.chi)
        # Exact backward-Euler time source theta * time_weights . U_old per
        # moment row, metric-weighted on r-z grids like the operator's
        # time term and q.
        tsrc = []
        for g in range(G):
            theta = inv_vdt[g]
            rows = []
            for i in range(M):
                r = None
                for j in range(M):
                    if tw[i][j] != 0.0:
                        term = (theta * tw[i][j]) * state_old[g][j]
                        r = term if r is None else r + term
                if r is not None and src_w is not None:
                    r = r * src_w
                rows.append(r)
            tsrc.append(rows)

        # Whole-core P0 balance (see p0_row): rs weights the isotropic
        # source in it, so the delayed source and the emission take rs.
        rs = p0_src if src_w is None else p0_src * src_w
        fixed_total = 0.0
        delayed_total = 0.0
        for g in range(G):
            if np.ndim(dsrc[g]):     # a group with no delayed emission is 0.0
                delayed_total += float(xp.sum(dsrc[g] * rs))
            fixed_total += float(xp.sum(dsrc[g] * rs))
            for i in range(M):
                if tsrc[g][i] is not None and p0_row[i] != 0.0:
                    fixed_total += float(p0_row[i]) * float(xp.sum(tsrc[g][i]))
        # Amplitude target in units of the delayed source, as in
        # TransientSolver.solve (_amplitude_tolerance; V&V 2026-12).
        # Ported from main 8832b1f / eac961a (TransientSDPNSolver.solve).
        emission_total = float(xp.sum(w_tot * S * rs))
        amplitude_tol = _amplitude_tolerance(
            tol_step, fixed_total, delayed_total, emission_total, S.dtype)
        rtol_floor = _step_inner_floor(
            fixed_total, emission_total, tol_step, amplitude_tol)

        change = 1.0
        amplitude = np.inf
        confirming = False
        anderson_used = False
        hist: list = []
        for sweep in range(1, self.max_sweeps + 1):
            rtol = (rtol_floor if sweep == 1
                    else min(1e-6, max(1e-3 * change, rtol_floor)))
            phi0 = [phi0_of(state[g]) for g in range(G)]
            for g in range(G):
                # Isotropic external source into phi0 (fission + delayed +
                # in-scatter), distributed over the moment rows by the
                # first column of c^(1); each row also carries its exact
                # backward-Euler time source theta * time_weights . U_old.
                q = w_fis[g] * S + dsrc[g]
                for gf in range(G):
                    sg = fields.sigma_s[gf][g]
                    if gf != g and sg is not None:
                        q += sg * phi0[gf]
                if src_w is not None:
                    q = q * src_w
                rhs = xp.empty_like(state[g])
                for i in range(M):
                    rhs[i] = w_src[i] * q
                    if tsrc[g][i] is not None:
                        rhs[i] += tsrc[g][i]
                state[g], n_it = self.solver._linsolve(
                    ops[g].apply, rhs, state[g], ops[g].inv_diag, xp,
                    rtol=rtol, precond=preconds[g])
                self.inner_total += n_it
                phi0[g] = phi0_of(state[g])
            G_S = fields.fission_source(phi0) / self.k0
            delta = G_S - S
            change = float(xp.sqrt(xp.sum(delta * delta) / xp.sum(G_S**2)))
            amplitude = _amplitude_error(fixed_total, float(xp.sum(w_tot * delta * rs)))
            if change < tol_step and amplitude < amplitude_tol:
                if anderson_used and not confirming:
                    # Confirm with a clean Picard sweep, as in
                    # TransientSolver.solve: the Anderson iterates make
                    # W(delta) change sign, and a sweep landing on the
                    # zero crossing passed both tests while the step was
                    # unconverged (SDP3 bl20, dt 1 ms, tol_step 1e-8:
                    # W(delta)/Fx +3.7e-8, -4.2e-10, then -1.7e-8 on the
                    # next sweep; power error 2.7e-7 instead of 2.6e-8).
                    # A failed confirmation keeps the Anderson history,
                    # as in TransientSolver.solve (study 2026-12-05).
                    # Ported from main ed10404 (TransientSDPNSolver.solve).
                    confirming = True
                    S = G_S
                    continue
                S = G_S
                break
            confirming = False
            hist.append((S, G_S))
            hist = hist[-self.anderson_depth:]
            S = G_S
            if len(hist) >= 2:
                S = _anderson_mix(hist, S, xp)
                anderson_used = True
        else:
            raise RuntimeError(
                f"time step at t={t:g} s did not converge "
                f"({self.max_sweeps} sweeps, source change {change:.2e}, "
                f"amplitude error {amplitude:.2e} vs target {amplitude_tol:.1e})")

        for i in range(kin.n_families):
            C[i] = (C[i] + (dt * beta[i]) * S) / (1.0 + lam[i] * dt)
        self._S = S
        return self._total_power(S), sweep

    def _after_step(self, t, P, sweep, step_t0):
        if self.verbose:
            print(f"  t = {t:8.4f} s   P/P0 = {P:.5f}   ({sweep} sweeps)")

    # ---- results -----------------------------------------------------------------
    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        from .transient import TransientResult
        xp = self.xp
        synchronize(xp)
        return TransientResult(
            times=np.array(self._times), power=np.array(self._power), k0=self.k0,
            steady=self.steady, flux=xp.stack([self._phi0_of(u) for u in self._U]),
            precursors=xp.stack(self._C), total_inner_iterations=self.inner_total,
            # one sweep count per accepted step (main ed10404)
            step_iterations=list(self._step_its),
            solve_seconds=time.perf_counter() - self._t_start, device=self.solver.device,
        )
