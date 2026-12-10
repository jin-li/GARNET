"""The method-independent time march of the transport transients.

Every step-wise transient (:class:`~garnet.spn_stepper.SDPNTransientStepper`,
:class:`~garnet.sn_stepper.SNTransientStepper`) does one thing: advance one
step of a given width with its time scheme (:mod:`garnet.timescheme`), and
discard its multistep history on :meth:`restart`. What a whole transient adds
around that -- which widths, where the discontinuities are, how the steps
start -- is the same for every method and lives here:

* the schedule: a constant width (``t_end`` an integer multiple), an
  explicit list of widths summing to ``t_end``, or the graded BDF3/BDF4
  start (:func:`~garnet.timescheme.graded_bdf_widths`);
* restarts: each ``restart_times`` entry must be a step end; the history is
  discarded before the step *leaving* it (``problem_at(t_e)`` is the
  pre-event state), the convention of the diffusion transient.

The rules are those of :meth:`garnet.transient.TransientSolver.solve`, whose
helpers are used directly, so a schedule means the same thing for every
method. The diffusion transient keeps its own loop for now (plan, "one set of
time-integration schemes for every method"); it is the reference this march
is checked against.
"""

from __future__ import annotations

import numpy as np


def fixed_schedule(t_end, dt, *, scheme=None, restart_times=None, startup="uniform",
                   with_targets=False):
    """The widths and the restart step indices of a fixed-step march (and,
    ``with_targets``, the step end times of the schedule).

    Returns ``(widths, restart_before)``: ``widths`` a float array summing to
    ``t_end``; ``restart_before`` the set of zero-based step indices whose
    step leaves a restart time (call ``stepper.restart()`` before them).
    ``startup="graded"`` grades the start of each segment for BDF3/BDF4 (a
    scalar ``dt`` only), as ``bdf_startup="graded"`` does for diffusion.
    """
    from .timescheme import BDF, graded_bdf_widths
    from .transient import _step_schedule

    restarts = (np.empty(0) if restart_times is None
                else np.asarray(restart_times, dtype=float))
    if restarts.ndim != 1 or not np.all(np.isfinite(restarts)):
        raise ValueError("restart times must be a finite 1D sequence")
    if startup not in ("uniform", "graded"):
        raise ValueError("startup must be 'uniform' or 'graded'")
    schedule = dt
    if startup == "graded":
        if not isinstance(scheme, BDF):
            raise ValueError("a graded start-up needs a BDF time scheme")
        if scheme.max_order > 4:
            raise ValueError("a graded start-up is unstable for BDF5 and BDF6")
        if np.ndim(dt) != 0:
            raise ValueError("a graded start-up needs a scalar dt; an explicit "
                             "schedule is used as given")
        if scheme.max_order > 2:
            schedule = graded_bdf_widths(t_end, float(dt), scheme.max_order,
                                         restart_times=tuple(restarts))
    targets, widths = _step_schedule(t_end, schedule)
    restart_before = set()
    for event in restarts:
        matches = np.flatnonzero(np.isclose(targets, event, rtol=1e-12,
                                            atol=1e-14 * max(1.0, abs(event))))
        if matches.size != 1:
            raise ValueError(f"restart time {event:g} must coincide with a step end")
        if matches[0] + 1 < widths.size:
            restart_before.add(int(matches[0]) + 1)
    if with_targets:
        return np.asarray(widths, dtype=float), restart_before, np.asarray(targets, float)
    return np.asarray(widths, dtype=float), restart_before


def march(stepper, t_end, dt, *, restart_times=None, startup="uniform"):
    """Initialize ``stepper`` and march it over the fixed schedule of
    :func:`fixed_schedule`; returns ``stepper.result()``."""
    widths, restart_before = fixed_schedule(
        t_end, dt, scheme=stepper.scheme, restart_times=restart_times, startup=startup)
    if hasattr(stepper, "variable_dt") and np.unique(widths).size > 1:
        # S_N keeps the exact constant-width coefficient tables unless told
        # the widths vary (a uniform march stays bit for bit as it was)
        stepper.variable_dt = True
    stepper.initialize(float(widths[0]) if widths.size else float(np.ravel(dt)[0]))
    # a stepper that asks for them gets the schedule's exact step ends (the
    # diffusion loop's own targets, not sums of widths)
    targets = (fixed_schedule(t_end, dt, scheme=stepper.scheme, restart_times=restart_times,
                              startup=startup, with_targets=True)[2]
               if getattr(stepper, "exact_targets", False) else None)
    for i, width in enumerate(widths):
        if i in restart_before:
            stepper.restart()
        if targets is None:
            stepper.advance(float(width))
        else:
            stepper.advance(float(width), to=float(targets[i]))
    result = stepper.result()
    # the per-step record of the diffusion loop's fixed march: the widths and
    # the order each step used (the adaptive march fills its own)
    if not len(getattr(result, "step_widths", []) or []):
        result.step_widths = [float(w) for w in widths]
    if not len(getattr(result, "time_orders", []) or []) and hasattr(stepper, "_step_orders"):
        result.time_orders = list(stepper._step_orders)
    return result


_ADAPTIVE_BDF_CONTROLS = {
    "rtol", "atol", "min_dt", "max_dt", "safety", "floor", "min_factor", "max_factor",
    "max_rejections", "automatic_order", "order_hysteresis", "rejection_strategy",
    "reject_max_factor", "error_norm",
}


def adaptive_march(stepper, t_end, dt, adaptive, *, restart_times=None):
    """March ``stepper`` with the adaptive BDF controller of the diffusion
    transient (``adaptive_bdf``, the controls of :class:`garnet.AdaptiveBDF`).

    Each step is saved, advanced, and its end state (:meth:`error_state`:
    scalar flux and precursors) compared with the BDF predictor of the
    accepted history -- or, with no history (t = 0, a restart), with the
    explicit-Euler prediction from the right-limit rates
    (:meth:`startup_rates`). An error above one restores the saved state and
    retries narrower; an accepted step proposes the next width (and, with
    ``automatic_order``, the next order). Steps end exactly on the restart
    times and on ``t_end``. The algorithm, the defaults and the diagnostics
    are those of :meth:`garnet.transient.TransientSolver.solve`, so SP1 on
    this march and diffusion on its own loop take the same steps.
    """
    from .timescheme import BDF, BDFStepController

    adaptive = dict(adaptive)
    unknown = sorted(set(adaptive) - _ADAPTIVE_BDF_CONTROLS)
    if unknown:
        raise ValueError(f"unknown adaptive_bdf controls: {unknown}")
    scheme = stepper.scheme
    if not isinstance(scheme, BDF):
        raise ValueError("adaptive_bdf currently requires bdf1..bdf6")
    if np.ndim(dt) != 0:
        raise ValueError("adaptive_bdf requires a scalar initial dt")
    t_end, initial_dt = float(t_end), float(dt)
    if not np.isfinite(t_end) or t_end < 0.0 or not np.isfinite(initial_dt) or initial_dt <= 0.0:
        raise ValueError("adaptive t_end/dt must be finite and positive")
    rtol = float(adaptive.get("rtol", 1e-3))
    atol = float(adaptive.get("atol", 0.0))
    norm = adaptive.get("error_norm", "blockwise")
    if norm not in BDF.error_norms:
        raise ValueError(f"adaptive_bdf error_norm must be one of {BDF.error_norms}")
    if not np.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("adaptive_bdf rtol must be finite and positive")
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError("adaptive_bdf atol must be finite and non-negative")
    min_dt = float(adaptive.get("min_dt", max(1e-12, initial_dt * 1e-4)))
    max_dt = float(adaptive.get("max_dt", max(initial_dt, t_end if t_end > 0.0 else initial_dt)))
    if not np.isfinite(min_dt) or min_dt <= 0.0 or not np.isfinite(max_dt) or max_dt < min_dt:
        raise ValueError("adaptive_bdf min_dt/max_dt are invalid")
    max_rejections = int(adaptive.get("max_rejections", 20))
    if max_rejections < 1:
        raise ValueError("adaptive_bdf max_rejections must be positive")
    controller = BDFStepController(
        safety=adaptive.get("safety", 1.25), floor=adaptive.get("floor", 1e-6),
        min_factor=adaptive.get("min_factor", 0.2), max_factor=adaptive.get("max_factor", 5.0),
        rejection_strategy=adaptive.get("rejection_strategy", "half"),
        reject_max_factor=adaptive.get("reject_max_factor", 0.5))
    automatic = bool(adaptive.get("automatic_order", False))
    hysteresis = float(adaptive.get("order_hysteresis", 1.05))
    if not np.isfinite(hysteresis) or hysteresis < 1.0:
        raise ValueError("adaptive_bdf order_hysteresis must be finite and >= 1")
    restarts = (np.empty(0) if restart_times is None
                else np.unique(np.asarray(restart_times, dtype=float)))
    if restarts.ndim != 1 or not np.all(np.isfinite(restarts)):
        raise ValueError("restart times must be a finite 1D sequence")
    if np.any(restarts <= 0.0) or np.any(restarts >= t_end):
        raise ValueError("adaptive BDF restart times must lie inside (0, t_end)")

    def next_stop(after):
        later = restarts[restarts > after + 1e-14]
        return min(t_end, float(later[0])) if later.size else t_end

    if hasattr(stepper, "variable_dt"):
        stepper.variable_dt = True
    if automatic:
        stepper.enable_order_selection()

    width = min(initial_dt, max_dt, t_end if t_end > 0.0 else initial_dt)
    stepper.initialize(width)
    # on_step is the accepted-step commit hook (as in the diffusion loop): a
    # trial the controller rejects is restored and must never reach it. Each
    # trial's call is held and passed on only once the step is accepted.
    solver = stepper.solver
    observer = getattr(solver, "on_step", None)
    held = []
    if observer is not None:
        solver.on_step = lambda t, flux, power: held.append((t, flux, power))
    try:
        return _adaptive_loop(stepper, t_end, scheme, controller, automatic, hysteresis,
                              restarts, next_stop, min_dt, max_dt, max_rejections,
                              rtol, atol, norm, width, observer, held)
    finally:
        if observer is not None:
            solver.on_step = observer


def _adaptive_loop(stepper, t_end, scheme, controller, automatic, hysteresis, restarts,
                   next_stop, min_dt, max_dt, max_rejections, rtol, atol, norm, width,
                   observer, held):
    """The step loop of :func:`adaptive_march` (``held``: the on_step calls
    of the current trial, passed to ``observer`` on acceptance)."""
    import dataclasses

    from .timescheme import BDF

    beta = [float(b) for b in stepper.beta]
    lam = [float(x) for x in stepper.lam]
    velocities = [float(v) for v in stepper.solver.kinetics.velocities]
    keep = scheme.max_order + 1          # the degree-q predictor needs q+1 states
    own_startup = getattr(stepper, "startup_prediction", None)

    def copies(fields):
        return [f.copy() for f in fields]

    G = stepper.G
    state = copies(stepper.error_state())
    flux_hist, prec_hist = [state[:G]], [state[G:]]
    diag = dict(time_orders=[], step_widths=[], local_errors=[], order_candidate_errors=[],
                next_time_orders=[], rejected_errors=[], rejected_times=[],
                rejected_step_widths=[], rejected_time_orders=[], rejected_step_iterations=[])
    restarted, streak, startup = set(), 0, None
    next_width = width
    while stepper.time < t_end:
        # restore_state installs a copy of the checkpointed scheme: fetch it anew
        scheme = stepper.scheme
        t_start = stepper.time
        for event in restarts:
            if event not in restarted and np.isclose(t_start, event, rtol=1e-12,
                                                     atol=1e-14 * max(1.0, abs(event))):
                stepper.restart()
                state = copies(stepper.error_state())
                flux_hist, prec_hist = [state[:G]], [state[G:]]
                restarted.add(float(event))
        limit = next_stop(t_start)
        h = min(next_width, max_dt, limit - t_start)
        if h <= 0.0 or t_start + h == t_start:
            raise RuntimeError("adaptive integration produced a non-positive step")
        t = min(t_start + h, limit)
        n = stepper.step_count + 1
        q = int(scheme.order_at(n))
        # The predictions use the accepted history only, so they are formed
        # before the step (which pushes the new state into the scheme).
        if len(flux_hist) == 1 and own_startup is not None:
            # the stepper's own arithmetic (diffusion: its loop's, bit for bit)
            predicted = own_startup(h)
        elif len(flux_hist) == 1:
            if startup is None or startup[0] != t_start:
                startup = (t_start, stepper.startup_rates(h))
            rates, source = startup[1]
            predicted = ([u + (h * velocities[g]) * rates[g] for g, u in enumerate(flux_hist[0])]
                         + [c + h * (beta[i] * source - lam[i] * c)
                            for i, c in enumerate(prec_hist[0])])
        else:
            degree = q if automatic else None
            predicted = (scheme.predict_history(flux_hist, h, max_degree=degree)
                         + scheme.predict_history(prec_hist, h, max_degree=degree))
        candidates = {}
        if automatic:
            orders = {max(1, q - 1), q}
            higher = q + 1
            if higher <= scheme.max_order and scheme.history_length >= higher + 1:
                orders.add(higher)
            for c in sorted(orders - {q}):
                candidates[c] = dict(
                    predicted=(scheme.predict_history(flux_hist, h, max_degree=c)
                               + scheme.predict_history(prec_hist, h, max_degree=c)),
                    constants=scheme.error_constants(h, c))
            constants_q = (scheme.error_constants(h, q)
                           if any(c > q for c in candidates) else None)
        snapshot = stepper.save_state()
        info = stepper.advance(h, to=t)
        corrected = stepper.error_state()
        error = BDF.error_norm(corrected, predicted, rtol=rtol, atol=atol, norm=norm)
        if error > 1.0:
            diag["rejected_errors"].append(error)
            diag["rejected_times"].append(t)
            diag["rejected_step_widths"].append(h)
            diag["rejected_time_orders"].append(q)
            diag["rejected_step_iterations"].append(info.sweeps)
            streak += 1
            if streak > max_rejections:
                raise RuntimeError(f"adaptive BDF exceeded {max_rejections} consecutive "
                                   f"rejections at t={t_start:g} s")
            if h <= min_dt * (1.0 + 1e-12):
                raise RuntimeError(f"adaptive BDF error {error:.3e} exceeds one at "
                                   f"min_dt={min_dt:g} s")
            stepper.restore_state(snapshot)
            held.clear()                  # the rejected trial never reaches on_step
            next_width = max(min_dt, controller.propose(h, error, q, accepted=False))
            continue
        next_q = q
        if automatic:
            errors = {q: error}
            for c, cand in candidates.items():
                cand_pred = cand["predicted"]
                if c > q:
                    # exact ~ corrected - K_c Y_{q+1}, Y_{q+1} = (corrected -
                    # predicted_q)/(K_p + K_c), as in the diffusion transient
                    k_p_q, k_c_q = constants_q
                    w = k_c_q / (k_p_q + k_c_q)
                    cand_pred = [p + w * (u - p_q)
                                 for p, u, p_q in zip(cand_pred, corrected, predicted)]
                k_p, k_c = cand["constants"]
                errors[c] = (1.0 + k_c / k_p) * BDF.error_norm(
                    corrected, cand_pred, rtol=rtol, atol=atol, norm=norm)
            next_q, proposed = controller.choose_order(
                h, errors, q, hysteresis=hysteresis,
                max_width=max(min(max_dt, next_stop(t) - t), min_dt))
            higher = q + 1
            if higher <= scheme.max_order and higher not in errors and next_q == q:
                next_q = higher           # too little history to score q+1: ramp
            diag["order_candidate_errors"].append(errors)
            diag["next_time_orders"].append(next_q)
            stepper.select_order(next_q)
        else:
            proposed = controller.propose(h, error, q, accepted=True)
        diag["local_errors"].append(error)
        diag["step_widths"].append(h)
        diag["time_orders"].append(q)
        next_width = min(max_dt, max(min_dt, proposed))
        streak = 0
        for call in held:                 # the accepted step's on_step
            observer(*call)
        held.clear()
        state = copies(corrected)
        flux_hist.insert(0, state[:G])
        prec_hist.insert(0, state[G:])
        del flux_hist[keep:], prec_hist[keep:]
    result = stepper.result()
    return dataclasses.replace(result, time_scheme=scheme.name,
                               rejected_steps=len(diag["rejected_errors"]), **diag)
