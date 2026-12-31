"""Triangular SP_N/SDP_N transients beyond backward Euler (review 2026-12-15,
section 1 "How such gaps hide" and section 7; wave 3 group D, 2026-12-16).

Until now a TriReactor's ``transient(method="sp3"/"sdp2", ...)`` was tested
under backward Euler only. Here, on the HexLattice core of
test_tri_spn_transient.py (19 hexes, refine 2, a fuel disk in a reflector
ring, vacuum edge; 2-D), for "sp3" and "sdp2":

* Crank-Nicolson, BDF2 and backward Euler on a smooth absorption ramp
  converge at their orders (self-convergence at dt = T/8, T/16, T/32) and
  their Richardson limits agree with one another (three schemes, one limit),
  and with the triangular diffusion transient to the SP_N - diffusion gap;
* graded BDF3 start: third order where uniform BDF3 is capped near two;
* event_times: the step ends exactly on the event, the step leaving it
  restarts at order one, and BDF2 and CN keep second order across a
  material jump;
* adaptive BDF (fixed and automatic order) lands on the event and on t_end
  and matches the CN event limit;
* checkpoints: a model stepper (BDF2) rolled back over a discarded branch,
  and a fresh stepper restored from bytes, equal the uninterrupted march bit
  for bit; the same for the adaptive-window stepper.

Measured 2026-12-16 (CPU), sp3 / sdp2:
* ramp (sigma_a,2 of the fuel 0.080 -> 0.0794 over 40 ms), P(T) at T/8,
  T/16, T/32: CN 2.62135, 2.61490, 2.61329 (order 2.000), BDF2 order 1.82,
  BE 1.06; limits CN 2.612753, BDF2 2.612586, BE 2.614808 (sdp2: CN order
  2.000, limit 2.612689); triangular diffusion CN limit 2.6011 (0.44 %
  below). A CN reference at T/128, T/256 gives 2.6127530 (2.3e-7 from the
  T/16, T/32 Richardson limit).
* graded BDF3 (T/16, T/32, T/64) errors 1.35e-3, 1.86e-4, 2.49e-5 (orders
  2.86, 2.90) against uniform 1.67e-3, 2.90e-4, 5.30e-5 (2.52, 2.45); the
  triangular diffusion transient gives the same numbers to 2 digits.
* event (sigma_a,2 0.080 -> 0.0795 for t > 12 ms, T = 30 ms, T/10, T/20,
  T/40): BDF2 order 2.10, CN 4.4 (limit 2.4249786, sdp2 2.4250350).
* adaptive BDF rtol 1e-4 from 1 ms, event at 12 ms: 49 steps, P(T) 1.3e-4
  from the CN limit (fixed BDF2), 44 steps and 5.4e-5 (automatic, BDF3).

Broken on purpose (2026-12-16, each fails its test here):
* CN as theta 0.55 (make_time_scheme): ramp order 1.38;
* BDF2 capped at order one (BDF.order_at): ramp order 1.06, and its
  Richardson limit misses CN's;
* graded widths replaced by uniform ones (timescheme.graded_bdf_widths):
  the graded run is the uniform one;
* no history restart at the event (SDPNTransientStepper.restart a no-op):
  event orders 1.16 (BDF2) and 1.05 (CN);
* the event dropped from the schedule (model.transient_schedule without
  events): 0.0137 is not a step end;
* adaptive error norm forced to 0 (BDF.error_norm): 5 steps, P(T) 10.7 %
  off;
* checkpoint without the scheme's history ("_scheme" out of _STATE_KEYS):
  rollback 0.71 and fresh restore 0.38 off; precursors zeroed in the
  snapshot: 0.60 off (kept below as a negative control); the adaptive
  march's next width not checkpointed: rollback 1.1e-2 off, the fresh
  restore takes another number of steps.
"""

import functools

import numpy as np
import pytest

from garnet import AdaptiveBDF, HexLattice, Kinetics, Material, TimeControl
from garnet.backend import asnumpy

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                total=[0.24, 0.83])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]], total=[0.26, 1.11])
HOT = FUEL.replace(name="fuel", sigma_a=[0.010, 0.0795])
WRONG = FUEL.replace(name="fuel", sigma_a=[0.010, 0.0810])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
METHODS = ["sp3", "sdp2"]

T_RAMP = 0.04                       # the smooth ramp's horizon
T_EVENT, EVENT = 0.03, 0.012        # the jump's horizon and (on-grid) event


@functools.lru_cache(maxsize=None)
def _core():
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .set_kinetics(KIN).build())


@functools.lru_cache(maxsize=None)
def _steady(method):
    return _core().steady(method, device="cpu", keep_solver=True, **TIGHT)


_RAMP = {}


def _ramp(t):
    """sigma_a,2 of the fuel down 0.0006 linearly over [0, T_RAMP]: data
    continuous at t = 0, so CN keeps its second order. Cached Materials
    (the solver rebuilds its operators on a new object)."""
    key = round(max(float(t), 0.0), 14)
    if key not in _RAMP:
        _RAMP[key] = {"fuel": FUEL.replace(
            sigma_a=[0.010, 0.080 - 0.0006 * min(key / T_RAMP, 1.0)])}
    return _RAMP[key]


def _jump(t):
    return {"fuel": HOT} if t > EVENT else {}


def _transient(method, t_end, dt, materials_at, time, **kw):
    if method != "diffusion":
        kw.setdefault("initial_steady", _steady(method))
    else:
        kw.setdefault("steady_kwargs", TIGHT)
    return _core().transient(t_end, dt, method=method, materials_at=materials_at,
                             device="cpu", tol_step=1e-11, time=time, **kw)


@functools.lru_cache(maxsize=None)
def _ramp_powers(method, scheme, ns=(8, 16, 32), startup=None):
    return tuple(float(_transient(method, T_RAMP, T_RAMP / n, _ramp,
                                  TimeControl(scheme=scheme, startup=startup)).power[-1])
                 for n in ns)


@functools.lru_cache(maxsize=None)
def _event_powers(method, scheme, ns=(10, 20, 40)):
    return tuple(float(_transient(method, T_EVENT, T_EVENT / n, _jump,
                                  TimeControl(scheme=scheme), event_times=[EVENT]).power[-1])
                 for n in ns)


def _order(p):
    """Observed order of three values at halving widths."""
    return float(np.log2(abs((p[0] - p[1]) / (p[1] - p[2]))))


def _limit(p, order):
    return p[2] + (p[2] - p[1]) / (2.0 ** order - 1.0)


# =============================================================== schemes
ORDERS = {"backward-euler": (0.9, 1.25), "crank-nicolson": (1.9, 2.1), "bdf2": (1.7, 2.3)}


@pytest.mark.parametrize("scheme", list(ORDERS))
@pytest.mark.parametrize("method", METHODS)
def test_schemes_converge_at_their_order(method, scheme):
    """Self-convergence on the ramp (measured BE 1.06, CN 2.000, BDF2 1.82
    for both methods). Broken: CN as theta 0.55 gives 1.38; BDF2 capped at
    order one gives 1.06."""
    p = _ramp_powers(method, scheme)
    lo, hi = ORDERS[scheme]
    assert lo <= _order(p) <= hi, (p, _order(p))
    assert p[-1] > 2.5                                  # the ramp is felt


@pytest.mark.parametrize("method", METHODS)
def test_three_schemes_one_limit_and_the_diffusion_trend(method):
    """Each scheme's Richardson limit (at its formal order) is closer to CN's
    than 0.15 of that scheme's own finest error: measured BE 1.1e-3 / 3.8e-2,
    BDF2 1.7e-4 / 2.1e-3. Broken (BDF2 capped at order one): the "BDF2" limit
    at order two is 2.5e-2 off, the bound 5.7e-3. The SP_N limit sits 0.44 %
    above the triangular diffusion one (an independent transient: SP_N and
    diffusion differ by their k only through the transport correction)."""
    ref = _limit(_ramp_powers(method, "crank-nicolson"), 2)
    for scheme, order in (("backward-euler", 1), ("bdf2", 2)):
        p = _ramp_powers(method, scheme)
        assert abs(_limit(p, order) - ref) < 0.15 * abs(p[-1] - ref), (scheme, p, ref)
    diffusion = _limit(_ramp_powers("diffusion", "crank-nicolson"), 2)
    assert 0.0 < ref / diffusion - 1.0 < 0.01, (ref, diffusion)


def test_graded_bdf3_start_is_third_order():
    """sp3, BDF3 at T/16, T/32, T/64 against the CN limit (2.3e-7 from a
    T/128-T/256 CN reference): graded orders 2.86, 2.90, uniform 2.52,
    2.45; the graded error at T/64 is 0.47 of the uniform one. Broken
    (graded widths replaced by uniform ones): the graded run is the uniform
    one (errors 1.67e-3, 2.91e-4, 5.31e-5: order 2.45, ratio 1)."""
    ref = _limit(_ramp_powers("sp3", "crank-nicolson"), 2)
    ns = (16, 32, 64)
    uniform = np.abs(np.subtract(_ramp_powers("sp3", "bdf3", ns), ref))
    graded = np.abs(np.subtract(_ramp_powers("sp3", "bdf3", ns, "graded"), ref))
    assert np.log2(graded[1] / graded[2]) >= 2.7, graded
    assert np.log2(uniform[1] / uniform[2]) <= 2.6, uniform   # the case needs grading
    assert graded[2] < 0.6 * uniform[2], (graded, uniform)
    run = _transient("sp3", T_RAMP, T_RAMP / 16, _ramp, TimeControl(scheme="bdf3",
                                                                    startup="graded"))
    widths = np.diff(run.times)
    assert len(widths) > 16 and widths[0] < 0.5 * T_RAMP / 16
    # the graded schedule ends at its widths' sum, 0.04000000000000001
    assert run.times[-1] == pytest.approx(T_RAMP, rel=1e-14)


# =============================================================== events
@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson"])
@pytest.mark.parametrize("method", METHODS)
def test_event_restart_keeps_second_order(method, scheme):
    """A material jump at an on-grid event (T/10, T/20, T/40): measured
    orders BDF2 2.10, CN 4.4 (both methods). Broken (no history restart at
    the event): 1.16 and 1.05."""
    p = _event_powers(method, scheme)
    assert _order(p) >= 1.8, p
    assert p[-1] > 2.3


@pytest.mark.parametrize("method", METHODS)
def test_event_step_ends_are_exact(method):
    """An off-grid event (13.7 ms, dt 3 ms): a step ends on it exactly, the
    materials are read there before the jump, and the step leaving it is
    BDF1 (the restart). Broken (the model's schedule without the event): 13.7
    ms is no step end."""
    seen = []

    def jump(t):
        seen.append(t)
        return {"fuel": HOT} if t > 0.0137 else {}
    run = _transient(method, T_EVENT, 0.003, jump, TimeControl(scheme="bdf2"),
                     event_times=[0.0137])
    times = list(run.times)
    assert 0.0137 in times and 0.0137 in seen
    k = times.index(0.0137)
    assert run.time_orders[k] == 1 and run.time_orders[k - 1] == 2
    assert times[-1] == T_EVENT


# =============================================================== adaptive BDF
@functools.lru_cache(maxsize=None)
def _event_limit(method):
    p = _event_powers(method, "crank-nicolson")
    return p[2] + (p[2] - p[1]) / 3.0


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_adaptive_bdf_matches_the_cn_limit(method, automatic):
    """AdaptiveBDF(rtol=1e-4) from 1 ms with the event at 12 ms (BDF2 fixed,
    or BDF3 with automatic order): P(T) within 5e-4 of the CN event limit
    (measured 1.3e-4 and 5.4e-5), the event and t_end exact step ends, the
    step leaving the event at order one. Broken (error norm forced to 0): 5
    steps, 0.107 off."""
    scheme = "bdf3" if automatic else "bdf2"
    run = _transient(method, T_EVENT, 1e-3, _jump,
                     TimeControl(scheme=scheme,
                                 adaptive=AdaptiveBDF(rtol=1e-4, automatic_order=automatic)),
                     event_times=[EVENT])
    assert run.power[-1] / _event_limit(method) - 1.0 == pytest.approx(0.0, abs=5e-4)
    times = list(run.times)
    assert EVENT in times and times[-1] == T_EVENT
    assert run.time_orders[times.index(EVENT)] == 1
    assert max(run.time_orders) == (3 if automatic else 2)
    assert 20 < len(times) < 120


# =============================================================== checkpoints
def _branch(t, inputs):
    """HOT after t = 0; the discarded branch (input "wrong") reads WRONG."""
    if "wrong" in inputs:
        return {"fuel": WRONG}
    return {"fuel": HOT} if t > 0 else {}


def _stepper(method, adaptive=False):
    time = TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-3) if adaptive else None)
    return _core().stepper(0.03, 0.002, method=method, materials_at=_branch, with_inputs=True,
                           device="cpu", time=time, tol_step=1e-11, initial_steady=_steady(method))


def _distance(a, b):
    ra, rb = a.result(), b.result()
    if len(ra.power) != len(rb.power):
        return np.inf
    return max(float(np.max(np.abs(np.subtract(ra.times, rb.times)))),
               float(np.max(np.abs(np.subtract(ra.power, rb.power)))),
               float(np.max(np.abs(asnumpy(ra.flux) - asnumpy(rb.flux)))),
               float(np.max(np.abs(asnumpy(ra.precursors) - asnumpy(rb.precursors)))))


def _round_trip(method, adaptive=False, width=0.002, edit=None):
    """(rolled back, restored fresh) distances to the uninterrupted march of
    four widths: two widths, a checkpoint as bytes, two on the discarded
    branch, the restore, two more."""
    a = _stepper(method, adaptive)
    for _ in range(2):
        a.advance(width)
    snap = a.save_state()
    data = a.state_to_bytes(snap if edit is None else edit(snap))
    a.set_input("wrong", [1.0])
    for _ in range(2):
        a.advance(width)
    a.restore_state(a.state_from_bytes(data))
    for _ in range(2):
        a.advance(width)
    b = _stepper(method, adaptive)
    for _ in range(4):
        b.advance(width)
    c = _stepper(method, adaptive)
    c.restore_state(c.state_from_bytes(data))
    for _ in range(2):
        c.advance(width)
    assert len(b.result().times) >= 5 and b.result().power[-1] > 1.5
    return _distance(a, b), _distance(c, b)


@pytest.mark.parametrize("method", METHODS)
def test_bdf2_checkpoint_round_trip_is_bit_identical(method):
    """BDF2 model stepper: rollback over a discarded branch (other
    materials) and a fresh stepper restored from bytes equal the
    uninterrupted march exactly. Broken (the scheme's history not in the
    checkpoint): 0.71 / 0.38."""
    assert _round_trip(method) == (0.0, 0.0)


def test_a_checkpoint_without_precursors_misses():
    """Negative control: the same round trip with the precursors zeroed in
    the snapshot misses by 0.60."""
    def zero_precursors(snap):
        snap["_C_hist"] = [[c * 0.0 for c in snap["_C_hist"][0]]] + snap["_C_hist"][1:]
        return snap
    rolled, fresh = _round_trip("sp3", edit=zero_precursors)
    assert rolled > 1e-2 and fresh > 1e-2


def test_adaptive_window_checkpoint_round_trip_is_bit_identical():
    """sp3 adaptive BDF2 windows of 5 ms (AdaptiveWindowStepper): the same
    identities with the controller's state in the checkpoint. Broken (the
    next width not checkpointed): rollback 1.1e-2 off, the fresh restore
    another number of steps."""
    assert _round_trip("sp3", adaptive=True, width=0.005) == (0.0, 0.0)
