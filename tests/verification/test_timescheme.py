"""Algebraic verification of the shared BDF history representation."""

import numpy as np
import pytest

from garnet.timescheme import BDF, BDFStepController, make_time_scheme


@pytest.mark.parametrize("order", range(1, 7))
def test_bdf_coefficients_differentiate_polynomials_exactly(order):
    """The q-step formula is exact for monomials through degree q."""
    a = np.asarray(BDF(order).coefficients(order))
    j = -np.arange(order + 1, dtype=float)
    assert np.sum(a) == pytest.approx(0.0, abs=2e-14)
    for degree in range(1, order + 1):
        got = np.sum(a * j**degree)
        expected = 1.0 if degree == 1 else 0.0
        assert got == pytest.approx(expected, abs=2e-12)


@pytest.mark.parametrize("max_order", range(1, 7))
def test_bdf_ramps_order_and_carried_field_matches_history(max_order):
    scheme = BDF(max_order)
    scheme.start([np.array(1.0)])
    accepted = [1.0]
    for step in range(1, max_order + 2):
        q = min(step, max_order)
        assert scheme.order_at(step) == q
        a = np.asarray(scheme.coefficients(step))
        expected_h = sum(-a[j] * accepted[-j] for j in range(1, q + 1))
        assert float(scheme.carried(step)[0]) == pytest.approx(
            expected_h / a[0])
        value = float(step + 1)
        scheme.push([np.array(value)])
        accepted.append(value)


@pytest.mark.parametrize("max_order", range(1, 7))
def test_bdf_precursor_elimination_preserves_equilibrium(max_order):
    """Flux and precursor histories must cancel at a critical equilibrium."""
    scheme = BDF(max_order)
    beta, lam, dt, source = [0.0065], [0.08], 0.125, 2.5
    equilibrium = beta[0] * source / lam[0]
    C_hist = [[np.array(equilibrium)]]
    for step in range(1, max_order + 3):
        bcoef = scheme.precursor_bcoef(step, beta, lam, dt)[0]
        decayed = scheme.precursor_decayed(
            step, C_hist, np.array(source), beta, lam, dt)[0]
        # The eliminated end-of-step precursor contribution removed from the
        # prompt/total fission weight is restored exactly by the history term.
        assert float(decayed) == pytest.approx(bcoef * source, abs=2e-15)
        C_new = scheme.precursor_update(
            step, C_hist, np.array(source), np.array(source),
            beta, lam, dt)
        assert float(C_new[0]) == pytest.approx(equilibrium, abs=2e-14)
        C_hist.insert(0, C_new)
        del C_hist[max_order:]


def test_bdf_names_are_publicly_resolved_and_invalid_orders_fail():
    for order in range(1, 7):
        scheme = make_time_scheme(f"bdf{order}")
        assert scheme.order == order
    with pytest.raises(ValueError, match="between 1 and 6"):
        make_time_scheme("bdf7")


def test_variable_step_bdf_coefficients_are_exact_on_nonuniform_nodes():
    widths = [0.07, 0.11, 0.04, 0.13, 0.09, 0.16]
    scheme = BDF(5)
    scheme.start([np.array(1.0)])
    accepted_widths = []
    for step, width in enumerate(widths, 1):
        scheme.prepare_step(step, width)
        q = scheme.order_at(step)
        a = np.asarray(scheme.coefficients(step))
        nodes = [0.0]
        distance = width
        for j in range(1, q + 1):
            nodes.append(-distance / width)
            if j < q:
                distance += accepted_widths[-j]
        nodes = np.asarray(nodes)
        for degree in range(q + 1):
            expected = 1.0 if degree == 1 else 0.0
            assert np.sum(a * nodes**degree) == pytest.approx(
                expected, abs=2e-10)
        scheme.push([np.array(step + 1.0)])
        accepted_widths.append(width)


def test_bdf_predictor_is_exact_for_nonuniform_polynomial_history():
    scheme = BDF(5)
    times = [0.0, 0.07, 0.18, 0.22, 0.35]

    def value(t):
        return 1.0 - 2.0*t + 0.5*t**2 + 0.25*t**3 - 0.1*t**4

    scheme.start([np.array(value(times[0]))])
    for step, (old, new) in enumerate(zip(times, times[1:]), 1):
        width = new - old
        scheme.prepare_step(step, width)
        scheme.push([np.array(value(new))])
    target_width = 0.09
    predicted = float(scheme.predict(target_width)[0])
    assert predicted == pytest.approx(value(times[-1] + target_width), abs=2e-13)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_bdf_error_constants_are_exact_on_nonuniform_nodes(order):
    """Audit O15: automatic order selection scores each candidate with these
    constants. Equal widths give the textbook K_c = beta_0/(q+1); on any grid
    the degree-q predictor misses t**(q+1) by K_p Y and the order-q corrector
    by -K_c Y, Y = dt**(q+1) (q+1)!, exactly."""
    from math import factorial
    equal = BDF(6)
    equal._dt_history = [1.0] * 6
    k_p, k_c = equal.error_constants(1.0, order)
    beta_0 = 1.0 / sum(1.0 / j for j in range(1, order + 1))
    assert k_p == pytest.approx(1.0, rel=1e-12)
    assert k_c == pytest.approx(beta_0 / (order + 1), rel=1e-10)

    widths = [0.8, 1.7, 0.6, 1.2, 2.0, 0.9]
    dt = 1.3
    scheme = BDF(6)
    scheme._dt_history = list(widths)
    k_p, k_c = scheme.error_constants(dt, order)
    times = np.concatenate(([0.0, -dt], -dt - np.cumsum(widths)))
    exact = times ** (order + 1)            # new time at 0, where y = 0
    big_y = dt ** (order + 1) * factorial(order + 1)
    past = times[1:order + 2]
    predicted = sum(exact[1 + j] * np.prod([(0.0 - x) / (past[j] - x)
                                            for x in np.delete(past, j)])
                    for j in range(order + 1))
    nodes = times[:order + 1] / dt
    vandermonde = np.array([[x ** m for x in nodes] for m in range(order + 1)])
    a = np.linalg.solve(vandermonde, np.eye(order + 1)[1])
    corrected = -np.dot(a[1:], exact[1:order + 1]) / a[0]   # y'(0) = 0
    assert -predicted / big_y == pytest.approx(k_p, rel=1e-10)
    assert corrected / big_y == pytest.approx(k_c, rel=1e-10)


def test_bdf_predictor_retains_extra_state_for_degree_max_order():
    scheme = BDF(5)
    times = [0.0, 0.02, 0.07, 0.11, 0.20, 0.31]

    def value(t):
        return 1.0 + t - 2*t**2 + 0.3*t**3 - 0.2*t**4 + 0.1*t**5

    scheme.start([np.array(value(0.0))])
    for step, (old, new) in enumerate(zip(times, times[1:]), 1):
        scheme.prepare_step(step, new - old)
        scheme.push([np.array(value(new))])
    assert len(scheme._history_u) == 6
    assert float(scheme.predict(0.08)[0]) == pytest.approx(
        value(times[-1] + 0.08), abs=2e-12)


def test_bdf_predicts_an_external_history_on_the_same_time_nodes():
    scheme = BDF(3)
    times = [0.0, 0.03, 0.08, 0.17]
    scheme.start([np.array(1.0)])
    external = [[np.array(2.0 - t + 3.0*t**2 - 0.5*t**3)]
                for t in times]
    for step, (old, new) in enumerate(zip(times, times[1:]), 1):
        scheme.prepare_step(step, new - old)
        scheme.push([np.array(new)])
    history = list(reversed(external))
    target = times[-1] + 0.06
    expected = 2.0 - target + 3.0*target**2 - 0.5*target**3
    assert float(scheme.predict_history(history, 0.06)[0]) == pytest.approx(
        expected, abs=2e-13)


def test_bdf_predictor_corrector_error_matches_published_norm():
    corrected = [np.array([2.0, -4.0]), np.array([1.0])]
    predicted = [np.array([1.8, -4.4]), np.array([1.1])]
    rtol, atol = 2e-2, 1e-3
    numerator = np.linalg.norm(np.concatenate([
        (corrected[i] - predicted[i]).ravel() for i in range(2)]))
    denominator = np.linalg.norm(np.concatenate([
        (atol + rtol * np.abs(corrected[i])).ravel() for i in range(2)]))
    assert BDF.error_norm(corrected, predicted, rtol=rtol, atol=atol) \
        == pytest.approx(numerator / denominator)


def test_blockwise_bdf_error_norm_is_per_field_and_unit_invariant():
    """Audit O11: the concatenated norm lets the field with the largest values
    in its own units decide. Blockwise applies Eq. (44) per field and takes
    the largest, so rescaling a field (P/P0 vs kelvin) cannot hide another."""
    flux_c, flux_p = np.array([2.0e8, 1.0e8]), np.array([2.0002e8, 1.0e8])
    temp_c, temp_p = np.array([600.0, 900.0]), np.array([603.0, 900.0])
    corrected, predicted = [flux_c, temp_c], [flux_p, temp_p]
    rtol = 1e-3
    per_field = [np.linalg.norm(c - p) / (rtol * np.linalg.norm(c))
                 for c, p in zip(corrected, predicted)]
    blockwise = BDF.error_norm(corrected, predicted, rtol=rtol, norm="blockwise")
    assert blockwise == pytest.approx(max(per_field))
    assert per_field[1] > 1.0 > per_field[0]           # the temperature fails
    assert BDF.error_norm(corrected, predicted, rtol=rtol) < 1.0   # but is hidden
    # Blockwise does not depend on the units of either field.
    rescaled = BDF.error_norm([1e-8 * flux_c, 1e3 * temp_c],
                              [1e-8 * flux_p, 1e3 * temp_p], rtol=rtol, norm="blockwise")
    assert rescaled == pytest.approx(blockwise, rel=1e-12)
    # One field: both norms are the published Eq. (44).
    assert BDF.error_norm([temp_c], [temp_p], rtol=rtol, norm="blockwise") \
        == BDF.error_norm([temp_c], [temp_p], rtol=rtol)
    # A zero field passes only with a zero defect.
    zero = np.zeros(2)
    assert BDF.error_norm([temp_c, zero], [temp_c, zero], rtol=rtol, norm="blockwise") == 0.0
    assert BDF.error_norm([zero], [zero + 1e-30], rtol=rtol, norm="blockwise") == np.inf
    with pytest.raises(ValueError, match="error norm"):
        BDF.error_norm([temp_c], [temp_p], rtol=rtol, norm="max")


def test_bdf_step_controller_rejects_by_half_and_bounds_growth():
    controller = BDFStepController(max_factor=4.0)
    assert controller.propose(0.08, 1.01, 5) == pytest.approx(0.04)
    assert controller.propose(0.08, np.inf, 5) == pytest.approx(0.04)
    assert controller.propose(0.08, 0.0, 5) == pytest.approx(0.32)
    # A just-passing error is conservatively reduced with safety > 1.
    assert controller.factor(1.0, 2) < 1.0


def test_bdf_step_controller_can_scale_rejection_to_the_error():
    controller = BDFStepController(rejection_strategy="error")
    assert controller.factor(1.0, 5, accepted=False) == pytest.approx(0.5)
    assert controller.factor(64.0, 5, accepted=False) == pytest.approx(0.4)
    assert controller.factor(np.inf, 5, accepted=False) == pytest.approx(0.2)


def test_bdf_automatic_order_selection_controls_prepared_recurrence():
    scheme = BDF(4)
    scheme.enable_order_selection()
    scheme.start([np.array(1.0)])
    assert scheme.order_at(1) == 1
    for step in range(1, 5):
        scheme.prepare_step(step, 0.1)
        scheme.push([np.array(1.0 + step)])
    scheme.select_order(3)
    assert scheme.order_at(5) == 3
    scheme.prepare_step(5, 0.1)
    assert len(scheme.coefficients(5)) == 4
    scheme.select_order(2)
    assert scheme.order_at(5) == 2
    with pytest.raises(ValueError, match="selected BDF order"):
        scheme.select_order(5)


def test_bdf_controller_selects_largest_width_with_hysteresis():
    controller = BDFStepController()
    order, width = controller.choose_order(
        0.01, {2: 0.5, 3: 0.05, 4: 0.8}, 3)
    proposals = {q: controller.propose(0.01, e, q)
                 for q, e in {2: 0.5, 3: 0.05, 4: 0.8}.items()}
    assert order == max(proposals, key=proposals.get)
    assert width == pytest.approx(proposals[order])

    # A negligible gain does not justify changing recurrence order.
    order, _ = controller.choose_order(
        0.01, {2: 0.2, 3: 0.2}, 2, hysteresis=100.0)
    assert order == 2


def test_bdf_controller_ranks_orders_by_defect_once_the_width_is_capped():
    """Audit O15: at max_dt both orders take the same width, so the smaller
    defect there wins, not a marginally larger proposal that cannot be used
    (the step at max_dt kept order one: 0.39 -> x1.29 beat 0.26 -> x1.25)."""
    controller = BDFStepController()
    errors = {1: 0.39, 2: 0.26}
    assert controller.choose_order(0.005, errors, 1)[0] == 1
    assert controller.choose_order(0.005, errors, 1, max_width=0.005)[0] == 2
    # Below the cap the widest proposal still decides.
    assert controller.choose_order(0.005, errors, 1, max_width=1.0)[0] == 1
    # Only orders that reach the cap compete on defect, and the hysteresis
    # still protects the current order.
    order, _ = controller.choose_order(0.005, {1: 0.39, 2: 0.37}, 1,
                                       max_width=0.005, hysteresis=1.2)
    assert order == 1


@pytest.mark.parametrize("kwargs", [
    {"safety": 1.0}, {"floor": -1.0},
    {"min_factor": 0.0}, {"max_factor": 0.5},
    {"rejection_strategy": "mystery"}, {"reject_max_factor": 1.0},
])
def test_bdf_step_controller_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        BDFStepController(**kwargs)


def _stiff_decay_error_ratio(max_order):
    """Error ratio dt = 0.05 -> 0.025 of the BDF recurrence on y' = -4 y."""
    lam, t_end = -4.0, 2.0

    def integrate(dt):
        scheme = BDF(max_order)
        y = np.array(np.exp(lam * 0.0))
        scheme.start([y])
        # Supply exact startup values here to isolate the q-step recurrence;
        # startup ramping is tested independently above. (With the scheme's
        # own uniform BDF1..BDF(q-1) start, q = 3..6 converge only at about
        # second order: ratios 3.5-5.0 here.)
        for step in range(1, max_order):
            y = np.array(np.exp(lam * step * dt))
            scheme.push([y])
        for step in range(max_order, int(round(t_end / dt)) + 1):
            a0 = scheme.a0(step)
            carried = scheme.carried(step)[0]
            y = np.array(a0 * carried / (a0 - dt * lam))
            scheme.push([y])
        return float(y)

    exact = np.exp(lam * t_end)
    return abs(integrate(0.05) - exact) / abs(integrate(0.025) - exact)


# Measured ratios 2.26, 4.18, 8.77, 18.1, 37.5, 80.4 (observed orders 1.18,
# 2.06, 3.13, 4.18, 5.23, 6.33; still pre-asymptotic from above). For q >= 2
# the bound is 0.8 * 2**q, i.e. observed order > q - 0.32, with margins
# 1.31-1.57. One order lower would give about 0.55 * 2**q:
# test_bdf_stiff_decay_gate_rejects_one_order_lower_coefficients.
STIFF_DECAY_MIN_RATIO = {1: 1.8, 2: 3.2, 3: 6.4, 4: 12.8, 5: 25.6, 6: 51.2}


@pytest.mark.parametrize("max_order", range(1, 7))
def test_bdf_converges_on_smooth_stiff_decay(max_order):
    """CPU-only manufactured ODE gate for the complete history recurrence."""
    ratio = _stiff_decay_error_ratio(max_order)
    assert ratio > STIFF_DECAY_MIN_RATIO[max_order], ratio


@pytest.mark.parametrize("max_order", range(2, 7))
def test_bdf_stiff_decay_gate_rejects_one_order_lower_coefficients(
        max_order, monkeypatch):
    """Negative control: the order-(q-1) table on the same q-step history
    gives ratios 2.21, 4.13, 8.64, 17.9, 36.9 for q = 2..6 (BDF4's 8.64
    passed the former bound of 7.0). Each falls below the gate above by a
    factor of 1.39-1.55."""
    from garnet import timescheme

    def lower_order(self, step):
        q = max(1, self.order_at(step) - 1)
        return tuple(float(a) for a in timescheme._BDF_COEFFICIENTS[q])

    monkeypatch.setattr(BDF, "coefficients", lower_order)
    ratio = _stiff_decay_error_ratio(max_order)
    assert ratio < STIFF_DECAY_MIN_RATIO[max_order] / 1.3, ratio
