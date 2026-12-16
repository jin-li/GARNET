"""The step kernel the transport transients share (refactor Stage 2).

One time step of the SP_N/SDP_N (:mod:`garnet.spn_stepper`), S_N
(:mod:`garnet.sn_stepper`) and 2D/1D (:mod:`garnet.sn2d1d_stepper`) steppers
is the same computation on different discretizations: the precursors are
eliminated from the step, the delayed (precursor) source and the
time-history source are formed, the end-of-step fission source is found by
a fixed point over group solves, and the precursors are advanced. Until
2026-12-16 each stepper carried its own copy of all of it (see
results/code-review-2026-12-15/stage2/DESIGN.md, section 1). This module
holds the shared parts:

* :class:`StepSource`: the precursor elimination weights, the delayed source
  (with or without moving fuel) and the end-of-step precursor update, every
  delayed spectrum through :class:`~garnet._kinetics.DelayedEmission` (none,
  one shared or one per family);

What stays with each stepper: its operators or engine, the time-history
source (moment rows vs angular flux) and the whole-core balance functional
(P0 row weights vs plain cell sums), the BDF width preparation (SP_N takes
the variable-coefficient formula every step, S_N the exact table while the
widths are equal) and its checkpoint keys.
"""

from __future__ import annotations

from .timescheme import BDF


class StepSource:
    """The sources of one transport stepper's steps that do not depend on
    the discretization.

    emission : the stepper's :class:`~garnet._kinetics.DelayedEmission`.
    beta, lam : the delayed fractions and decay constants per family, as the
        stepper passes them to its time scheme (their types are the
        stepper's: the scheme's arithmetic sees what it saw before).
    drift : the stepper's :class:`~garnet.precursor_drift.DriftCoupling`
        (moving fuel), or None.

    Per step: :meth:`weights` (the precursor elimination weights, which SP_N
    caches with its operators), :meth:`begin` (the delayed source and the
    total emission weight), :meth:`refresh` once per sweep (moving fuel: the
    delayed source depends on the iterate), :meth:`finish` (the end-of-step
    precursors). Nothing here is part of a checkpoint: :meth:`begin`
    rebuilds every per-step field."""

    def __init__(self, emission, beta, lam, drift=None):
        self.emission = emission
        self.beta, self.lam = beta, lam
        self.drift = drift
        self.drift_now = False
        self.dsrc = None
        self.w_tot = None
        self.chi = None

    def weights(self, scheme, n, dt, chi):
        """``(removed, w_fis)`` of step ``n`` of width ``dt``: the fraction
        of each family's new-time production not emitted within the step
        (``scheme.precursor_bcoef``, as floats) and the per-group fission
        emission weights after eliminating it,
        ``chi - sum_i chi_d,i removed_i`` (``chi``: the materials' total
        spectrum per group)."""
        removed = [float(b) for b in scheme.precursor_bcoef(n, self.beta, self.lam, dt)]
        return removed, self.emission.fission_weights(removed, chi)

    def begin(self, t, n, dt, scheme, C_hist, S_prev, chi, *, removed, w_fis,
              theta_method, rhs_weight=None):
        """Set up the step ending at ``t``: :attr:`drift_now` (the moving
        fuel's precursor transport is solved in this step), :attr:`dsrc`
        (the per-group delayed source: the decay of the carried precursors,
        or with moving fuel its part independent of the step's fission
        source) and :attr:`w_tot` (the total emission weight, the moving
        fuel's linear part included). ``rhs_weight``: the operator's source
        weight (the r-z metric of SP_N; None: 1)."""
        drift = self.drift
        self.chi = chi
        self.drift_now = drift_now = drift is not None and drift.needed(t, theta_method)
        w_tot = sum(w_fis)
        if drift_now:
            # D(S) = lambda C(S) - (beta - bcoef) S, as in the diffusion step:
            # D(0) here, the whole D(S) at every sweep (refresh)
            if theta_method:
                drift.prepare_step(t, None, dt, C_hist[0], self.beta, removed, rhs_weight,
                                   theta=scheme.w, previous=(S_prev, self.beta))
            else:
                history = (scheme._history(C_hist, n) if isinstance(scheme, BDF)
                           else scheme._history(C_hist))
                drift.prepare_step(t, scheme.a0(n), dt, history, self.beta, removed,
                                   rhs_weight)
            self.dsrc = drift.delayed(None, chi, self.emission)
            w_tot = w_tot + drift.emission_weight
        else:
            self.dsrc = self.emission.project(
                scheme.precursor_decayed(n, C_hist, S_prev, self.beta, self.lam, dt), chi)
        self.w_tot = w_tot

    def refresh(self, S):
        """The delayed source for the fission-source iterate ``S`` (moving
        fuel only; otherwise it is fixed within the step)."""
        if self.drift_now:
            self.dsrc = self.drift.delayed(S, self.chi, self.emission)

    def finish(self, t, n, dt, scheme, C_hist, S, S_prev, history_limit):
        """The precursor history after the step: the end-of-step families
        for the converged source ``S`` (with the step index the flux solve
        used), prepended to ``C_hist`` and cut to ``history_limit``."""
        drift = self.drift
        if self.drift_now:
            C = drift.update(S)
            drift.commit(t)
        else:
            C = scheme.precursor_update(n, C_hist, S, S_prev, self.beta, self.lam, dt)
            if drift is not None:            # a field at rest: the local path
                drift.commit_static(t, C)
        return [C] + C_hist[:history_limit - 1]
