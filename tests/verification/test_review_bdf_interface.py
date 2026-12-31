"""The BDF interface for exact constant-width tables (code review
2026-12-15, wave 2 follow-up, 2026-12-16).

The S_N steppers keep BDF's exact coefficient table while the widths a step
reaches back over all equal its own, and take the variable-step formula
after a width change (wave 2 B). They used to reach into BDF._prepared,
BDF._dt_history and timescheme._BDF_COEFFICIENTS for it; BDF now offers it:

* ``prepare_step(step, dt, exact_uniform=True)``: the exact table at equal
  widths, the formula otherwise (``exact_uniform=False``, the default, keeps
  the formula everywhere: the diffusion loop's recorded results use it);
* ``prepare_uniform(step, dt)``: the exact table whatever the width history
  holds (a checkpoint restored without widths);
* ``width_history``: the accepted widths, newest first, as a tuple.

Breaks checked on 2026-12-16 (in memory): exact_uniform ignored -> the BDF3
table test fails (the formula differs from the table in the last bits);
exact_uniform applied after a width change -> the variable-width test fails;
prepare_uniform delegating to prepare_step -> "insufficient accepted
step-width history".
"""

import numpy as np
import pytest

from garnet.timescheme import BDF, _BDF_COEFFICIENTS


def _march(widths, order=3, exact_uniform=False):
    """Push one state per width; returns the scheme ready for the next step."""
    b = BDF(order)
    b.start([np.zeros(1)])
    for n, w in enumerate(widths, start=1):
        b.prepare_step(n, w, exact_uniform=exact_uniform)
        b.push([np.full(1, float(n))])
    return b


def test_equal_widths_take_the_exact_table():
    for q in (2, 3, 4, 5, 6):
        widths = [0.1] * (q + 1)
        b = _march(widths, order=q, exact_uniform=True)
        n = len(widths) + 1
        b.prepare_step(n, 0.1, exact_uniform=True)
        assert b.coefficients(n) == tuple(float(a) for a in _BDF_COEFFICIENTS[q])
        # the formula agrees to round-off (and is what exact_uniform=False keeps)
        f = _march(widths, order=q)
        f.prepare_step(n, 0.1)
        np.testing.assert_allclose(f.coefficients(n),
                                   [float(a) for a in _BDF_COEFFICIENTS[q]],
                                   rtol=1e-10, atol=1e-12)


def test_a_width_change_takes_the_variable_formula():
    widths = [0.1, 0.1, 0.1, 0.05]
    b = _march(widths, exact_uniform=True)
    f = _march(widths)
    for dt in (0.05, 0.08):                  # history 0.05, 0.1: not uniform
        b.prepare_step(5, dt, exact_uniform=True)
        f.prepare_step(5, dt)
        assert b.coefficients(5) == f.coefficients(5)
        assert b.coefficients(5) != tuple(float(a) for a in _BDF_COEFFICIENTS[3])


def test_prepare_uniform_needs_no_width_history():
    b = BDF(3)
    b.start([np.zeros(1)])
    for n in (1, 2, 3):
        b.push([np.full(1, float(n))])       # states without widths
    assert b.width_history == ()
    with pytest.raises(ValueError, match="insufficient"):
        b.prepare_step(4, 0.1, exact_uniform=True)
    b.prepare_uniform(4, 0.1)
    assert b.coefficients(4) == tuple(float(a) for a in _BDF_COEFFICIENTS[3])
    b.push([np.full(1, 4.0)])
    assert b.width_history == (0.1,)          # the width is filed as usual


def test_width_history_is_a_read_only_copy():
    b = _march([0.1, 0.2, 0.3])
    h = b.width_history
    assert h == (0.3, 0.2, 0.1) and isinstance(h, tuple)
    with pytest.raises(ValueError):
        b.prepare_uniform(4, 0.0)
