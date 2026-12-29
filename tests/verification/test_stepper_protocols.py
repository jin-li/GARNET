"""The transient stepper contract (garnet.protocols) on every stepper class,
built on tiny models through the public model API (``Model.stepper``).

Cases: diffusion (fixed steps; adaptive BDF windows), SP3 and SDP1
(SDPNTransientStepper), S_N on a 4x4 Cartesian model and on a 2-D
TriReactor (SNTransientStepper), 2D/1D on a 3x3x3 model
(SN2D1DTransientStepper), an adaptive SP3 stepper
(AdaptiveWindowStepper over SDPNTransientStepper), and the lower-level
DiffusionDriverStepper (what garnet.time_march drives for diffusion).

Each case marches three steps of widths 0.003, 0.006, 0.001 s (BDF2, the
fuel's thermal absorption +0.6 % after the first step) to the targets
0.003, 0.009, 0.01 s, which the float sums of the widths miss in the last
bit (0.003 + 0.006 = 0.009000000000000001; 0.009 + 0.001 =
0.009999999999999998). Checked:

* conformance: ``isinstance`` against the runtime-checkable protocols and
  the keyword-only ``to=None`` of ``advance`` (garnet.protocols.takes_exact_target);
* ``advance(dt, to=t)`` ends exactly at t (stepper time, result times and
  on_step times, bit for bit);
* ``on_step``: no call at t = 0, one call per accepted step at its time;
  the flux it receives is a private copy (writing to it changes nothing,
  bit for bit; arrays kept from step 1 are not overwritten by later steps);
* checkpoint: the state written after step 1 (``state_to_bytes``), read
  into a FRESH stepper (``state_from_bytes`` / ``restore_state``), marches
  steps 2-3 bit-identical to the uninterrupted march; an in-memory
  ``save_state`` / ``restore_state`` retry of steps 2-3 too.

Known non-conformances are xfail(strict=True) with the gap as the reason
(see garnet/protocols.py): the diffusion stepper and the adaptive window
stepper have no ``advance(..., to=)`` (and say so: ``exact_targets`` false,
checked); the window stepper's ``flux`` (and the coupling members) reach
``isinstance`` only through ``__getattr__``.

Breaks (negative controls) were run on 2026-12-16 in a scratch process
calling this module's helpers with the defect monkeypatched in memory;
each test's docstring records its break and the outcome.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from garnet import (SN, SN2D1D, AdaptiveBDF, HexLattice, Kinetics, Material, Model,
                    TimeControl)
from garnet import protocols as P
from garnet.backend import asnumpy

WIDTHS = (0.003, 0.006, 0.001)
TARGETS = (0.003, 0.009, 0.01)
T_EVENT = 0.003            # the perturbation acts on steps 2 and 3
T_END = 0.01


# ---- tiny models (after results/code-review-2026-12-15/capability_sweep.py) ----------
class Toy:
    """Two-group fuel / reflector and one delayed family."""

    def __init__(self):
        self.fuel = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                             nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                             chi=[1.0, 0.0])
        self.fuel_hot = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.0805],
                                 nu_sigma_f=[0.006, 0.13],
                                 sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
        self.refl = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                             nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
        self.kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                                 chi_delayed=[1.0, 0.0])

    def materials_at(self, t):
        return {"fuel": self.fuel_hot} if t > T_EVENT else {}


def build_geometry(key, toy):
    fuel, refl, kin = toy.fuel, toy.refl, toy.kinetics
    if key == "cart2d":
        m = (Model(size=(40.0, 40.0), cells=(4, 4)).fill(refl)
             .add_box(fuel, x=(0, 30), y=(0, 30))
             .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum")))
        return m.set_kinetics(kin)
    if key == "cart3d":
        m = (Model(size=(40.0, 40.0, 40.0), cells=(3, 3, 3)).fill(refl)
             .add_box(fuel, x=(0, 30), y=(0, 30)).set_boundary("vacuum"))
        return m.set_kinetics(kin)
    if key == "tri2d":
        lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, fuel)
        lattice.set_kinetics(kin)
        return lattice.build()
    raise KeyError(key)


#: case -> geometry, method, transport, adaptive, the class Model.stepper
#: returns, and whether advance takes to= (the ExactTargetStepper contract)
CASES = {
    "diffusion": dict(geometry="cart2d", method="diffusion",
                      cls="DiffusionTransientStepper", to=False),
    "diffusion-adaptive": dict(geometry="cart2d", method="diffusion", adaptive=True,
                               cls="DiffusionTransientStepper", to=False),
    "sp3": dict(geometry="cart2d", method="sp3", cls="SDPNTransientStepper", to=True),
    "sdp1": dict(geometry="cart2d", method="sdp1", cls="SDPNTransientStepper", to=True),
    "sn-cart": dict(geometry="cart2d", method="sn", transport=SN(n_polar=1, n_azi=4),
                    cls="SNTransientStepper", to=True),
    "sn-tri": dict(geometry="tri2d", method="sn", transport=SN(n_polar=1, n_azi=4),
                   cls="SNTransientStepper", to=True),
    "sn-2d1d": dict(geometry="cart3d", method="sn-2d1d",
                    transport=SN2D1D(n_polar=1, n_azi=4),
                    cls="SN2D1DTransientStepper", to=True),
    "sp3-window": dict(geometry="cart2d", method="sp3", adaptive=True,
                       cls="AdaptiveWindowStepper", to=False),
}
NAMES = list(CASES)

NO_TO = ("advance(dt) has no keyword-only to= (and no exact_targets): a step "
         "cannot be told to end on an event or t_end exactly")
FORWARDED = ("flux, set_input, inputs, solver, fission_rate_density reach the "
             "inner stepper through __getattr__, which isinstance (getattr_static, "
             "Python >= 3.12) does not see")


def _xfail(reason, **kw):
    return pytest.mark.xfail(strict=True, reason=reason, **kw)


def _cases(gaps):
    """NAMES as params, the case in ``gaps`` marked xfail(strict) with its reason."""
    return [pytest.param(n, marks=_xfail(gaps[n])) if n in gaps else n for n in NAMES]


# ---- building and marching --------------------------------------------------------------
class Lab:
    """The models of the module (built once) and their reference marches."""

    def __init__(self):
        self.toy = Toy()
        self._models = {}
        self._refs = {}

    def model(self, key):
        if key not in self._models:
            self._models[key] = build_geometry(key, self.toy)
        return self._models[key]

    def stepper(self, name, on_step=None):
        """A fresh, initialized stepper of case ``name`` (Model.stepper)."""
        case = CASES[name]
        adaptive = (AdaptiveBDF(rtol=1e-2, min_dt=1e-6, max_dt=0.006)
                    if case.get("adaptive") else None)
        kw = dict(method=case["method"], device="cpu", materials_at=self.toy.materials_at,
                  time=TimeControl(scheme="bdf2", adaptive=adaptive))
        if case.get("transport") is not None:
            kw["transport"] = case["transport"]
        if on_step is not None:
            kw["solver_kwargs"] = {"on_step": on_step}
        return self.model(case["geometry"]).stepper(T_END, WIDTHS[0], **kw)

    def reference(self, name):
        """The uninterrupted march of case ``name`` with a passive recorder and
        the bytes checkpoint written after step 1 (cached)."""
        if name not in self._refs:
            self._refs[name] = reference_march(self, name)
        return self._refs[name]


def flux_numpy(flux):
    return np.stack([np.array(asnumpy(f), dtype=float, copy=True) for f in flux])


class Recorder:
    """An on_step observer: the times, powers, the received arrays (kept as
    they are) and copies of them taken at the call. ``mutate``: then write
    to the received arrays (x 2, in place)."""

    def __init__(self, mutate=False):
        self.mutate = mutate
        self.times, self.powers, self.kept, self.copies = [], [], [], []

    def __call__(self, t, flux, power):
        self.times.append(float(t))
        self.powers.append(float(power))
        self.kept.append(flux)
        self.copies.append(flux_numpy(flux))
        if self.mutate:
            for f in flux:
                f *= 2.0


def step(stepper, name, i):
    """Step i (0-based) of the march: to the exact target where the stepper
    takes to=, else by the width alone."""
    if CASES[name]["to"]:
        stepper.advance(WIDTHS[i], to=TARGETS[i])
    else:
        stepper.advance(WIDTHS[i])
    return (float(stepper.time), float(stepper.power), flux_numpy(stepper.flux))


def reference_march(lab, name):
    rec = Recorder()
    stepper = lab.stepper(name, on_step=rec)
    calls_at_init = len(rec.times)
    states = [step(stepper, name, 0)]
    blob = stepper.state_to_bytes()
    states += [step(stepper, name, i) for i in (1, 2)]
    return SimpleNamespace(stepper=stepper, rec=rec, calls_at_init=calls_at_init,
                           states=states, blob=blob, result=stepper.result())


def same_states(a, b):
    """(time, power, flux) per step, bit for bit; the first difference."""
    for i, ((ta, pa, fa), (tb, pb, fb)) in enumerate(zip(a, b)):
        if ta != tb or pa != pb or fa.shape != fb.shape or not np.array_equal(fa, fb):
            gap = float(np.max(np.abs(fa - fb))) if fa.shape == fb.shape else np.inf
            return False, (f"step {i}: time {ta!r} vs {tb!r}, power {pa!r} vs {pb!r}, "
                           f"max |dflux| {gap:.3e}")
    return len(a) == len(b), f"{len(a)} vs {len(b)} states"


# ---- the checks (called by the tests and by the negative-control script) ---------------
def check_exact_targets(ref):
    # the targets are not the float sums of the widths: the check can fail
    assert TARGETS[0] + WIDTHS[1] != TARGETS[1] and TARGETS[1] + WIDTHS[2] != TARGETS[2]
    times = [s[0] for s in ref.states]
    assert times == list(TARGETS), times
    assert list(np.asarray(ref.result.times, float)) == [0.0, *TARGETS]
    assert ref.rec.times == list(TARGETS)


def check_on_step_calls(ref):
    assert ref.calls_at_init == 0, "on_step was called at t = 0 (initialize)"
    accepted = [float(t) for t in np.asarray(ref.result.times, float)[1:]]
    assert ref.rec.times == accepted, (ref.rec.times, accepted)
    assert ref.rec.powers == [float(p) for p in np.asarray(ref.result.power, float)[1:]]
    assert ref.rec.times[0] > 0.0


def check_on_step_copies(ref, mutated, rec):
    ok, why = same_states(ref.states, mutated)
    assert ok, f"writing to the on_step flux changed the march: {why}"
    assert rec.times == ref.rec.times
    # the arrays the passive recorder kept from each step still hold that step
    for kept, snap in zip(ref.rec.kept, ref.rec.copies):
        assert np.array_equal(flux_numpy(kept), snap), "a kept on_step array was overwritten"
    # and the march moved (else keeping a live array could not show)
    assert not np.array_equal(ref.rec.copies[0], ref.rec.copies[-1])


def restored_march(lab, name, blob, read=None):
    """A fresh stepper restored from ``blob`` (after step 1); steps 2-3, then
    an in-memory retry of them. ``read``: replaces state_from_bytes (breaks)."""
    fresh = lab.stepper(name)
    snap = (read or fresh.state_from_bytes)(blob)
    fresh.restore_state(snap)
    t1 = float(fresh.time)
    memory = fresh.save_state()
    first = [step(fresh, name, i) for i in (1, 2)]
    fresh.restore_state(memory)
    retry = [step(fresh, name, i) for i in (1, 2)]
    return t1, first, retry, fresh.result()


def check_restored(ref, t1, first, retry, result):
    assert t1 == ref.states[0][0]
    ok, why = same_states(ref.states[1:], first)
    assert ok, f"restored into a fresh stepper: {why}"
    ok, why = same_states(ref.states[1:], retry)
    assert ok, f"in-memory retry: {why}"
    assert np.array_equal(np.asarray(result.power), np.asarray(ref.result.power))
    assert np.array_equal(np.asarray(result.times), np.asarray(ref.result.times))


# ---- tests ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lab():
    return Lab()


def test_negative_controls_of_isinstance():
    """isinstance against a protocol misses a member that is absent and
    accepts a stand-in that has them all (it checks presence only), and
    takes_exact_target reads the signature: the conformance tests below are
    not vacuous."""
    members = dict(time=0.0, power=1.0, flux=[], initialize=lambda dt: None,
                   advance=lambda dt: None, restart=lambda: None, result=lambda: None)
    assert isinstance(SimpleNamespace(**members), P.TransientStepper)
    for missing in members:
        partial = {k: v for k, v in members.items() if k != missing}
        assert not isinstance(SimpleNamespace(**partial), P.TransientStepper), missing

    class Positional:
        def advance(self, dt, to=None): ...

    class KeywordOnly:
        def advance(self, dt, *, to=None): ...

    class Required:
        def advance(self, dt, *, to): ...

    assert P.takes_exact_target(KeywordOnly())
    assert not P.takes_exact_target(Positional())
    assert not P.takes_exact_target(Required())
    assert not isinstance(SimpleNamespace(k_eff=1.0, flux=None), P.EigenPair)


@pytest.mark.parametrize("name", NAMES)
def test_model_stepper_class(lab, name):
    """Model.stepper returns the documented class for each case."""
    assert type(lab.reference(name).stepper).__name__ == CASES[name]["cls"]


# Fork: before Python 3.12 isinstance uses hasattr, sees them, and the case passes
@pytest.mark.parametrize("name", _cases({"sp3-window": FORWARDED}
                                        if sys.version_info >= (3, 12) else {}))
def test_transient_and_checkpointable_protocols(lab, name):
    """The core, checkpoint and coupling protocols (isinstance).

    Break: ``restart`` deleted from SDPNTransientStepper (sp3),
    SNTransientStepper (sn-2d1d) and DiffusionTransientStepper (diffusion),
    ``state_to_bytes`` from StateCheckpointMixin (sp3) and
    DiffusionTransientStepper (diffusion), one at a time (delattr on the
    class): isinstance False, the test fails in all five."""
    stepper = lab.reference(name).stepper
    assert isinstance(stepper, P.TransientStepper)
    assert isinstance(stepper, P.CheckpointableStepper)
    assert isinstance(stepper, P.CoupledStepper)
    assert isinstance(stepper, P.Checkpointable) and isinstance(stepper, P.Steppable)


@pytest.mark.parametrize("name", _cases({"diffusion": NO_TO, "diffusion-adaptive": NO_TO,
                                         "sp3-window": NO_TO}))
def test_exact_target_signature(lab, name):
    """ExactTargetStepper: ``exact_targets`` true and ``advance(dt, *, to=None)``.

    Break: KineticsStepper.advance replaced by ``advance(self, dt, to=None)``
    (``to`` positional) or by ``advance(self, dt)``: the test fails for sp3
    and sn-cart in both (takes_exact_target False)."""
    stepper = lab.reference(name).stepper
    assert isinstance(stepper, P.ExactTargetStepper)
    assert getattr(stepper, "exact_targets", False) is True
    assert P.takes_exact_target(stepper)


@pytest.mark.parametrize("name", NAMES)
def test_march_asks_to_only_where_advance_takes_it(lab, name):
    """``garnet.time_march._takes_targets`` (whether march() passes ``to=``)
    is True exactly for the steppers whose ``advance`` takes ``to=``. The
    adaptive window stepper forwarded the inner stepper's
    ``exact_targets = True`` until 2026-12-16 (march() would have called its
    ``advance(dt, to=...)``: a TypeError); it now says False itself.

    Break: ``AdaptiveWindowStepper.exact_targets`` deleted (the forwarded
    True again): the test fails for sp3-window (2026-12-16)."""
    from garnet.time_march import _takes_targets
    assert _takes_targets(lab.reference(name).stepper) is CASES[name]["to"]


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=_xfail(NO_TO, raises=TypeError)) if not CASES[n]["to"]
             else n for n in NAMES])
def test_advance_to_lands_exactly(lab, name):
    """``advance(dt, to=t)`` ends at t bit for bit (stepper time, result
    times, on_step times), where ``time + dt`` misses it in the last bit.

    Break: KineticsStepper.advance wrapped to drop ``to`` (the step ends at
    time + dt): fails for sp3, sdp1, sn-cart, sn-tri, sn-2d1d with times
    [0.003, 0.009000000000000001, 0.010000000000000002] (a miss of 1 ulp,
    which a tolerance would hide)."""
    if not CASES[name]["to"]:
        stepper = lab.stepper(name)
        stepper.advance(WIDTHS[0], to=TARGETS[0])        # raises TypeError: the gap
    check_exact_targets(lab.reference(name))


@pytest.mark.parametrize("name", NAMES)
def test_on_step_after_accepted_steps_only(lab, name):
    """No on_step call at t = 0; one per accepted step, at its time, with its
    power (adaptive cases: every accepted inner step, none for a rejection).

    Break: ``initialize`` of SDPNTransientStepper, SNTransientStepper (and
    so the 2D/1D one), DiffusionTransientStepper and AdaptiveWindowStepper
    wrapped to call ``solver.on_step(0.0, flux, 1.0)`` after it (the S_N /
    2D/1D / SDP_N behaviour before 2026-12-16): fails with "on_step was
    called at t = 0" in all eight cases."""
    check_on_step_calls(lab.reference(name))


@pytest.mark.parametrize("name", NAMES)
def test_on_step_flux_is_a_private_copy(lab, name):
    """Writing to the flux on_step receives (x 2 in place, every step)
    leaves the march bit-identical; the arrays kept from step 1 still hold
    step 1 after steps 2-3.

    Break: ``solver.on_step`` replaced after the build by a wrapper passing
    the march's live arrays (diffusion: ``stepper.flux``; S_N and 2D/1D:
    ``stepper._phi``; SDP_N: the moment-0 rows of ``stepper._U``; window:
    its inner stepper's): fails in all eight cases -- six on the bit
    comparison (max |dflux| 0.17 to 5.1 right after step 1), sn-cart by
    StepNotConverged at t = 0.009 and diffusion-adaptive by the controller's
    RuntimeError (error 1.1e2 at min_dt): the doubled live flux wrecks the
    march."""
    ref = lab.reference(name)
    rec = Recorder(mutate=True)
    stepper = lab.stepper(name, on_step=rec)
    mutated = [step(stepper, name, i) for i in range(3)]
    check_on_step_copies(ref, mutated, rec)


@pytest.mark.parametrize("name", NAMES)
def test_checkpoint_round_trip_into_fresh_stepper(lab, name):
    """state_to_bytes after step 1 -> a fresh stepper's state_from_bytes /
    restore_state: steps 2-3 bit-identical to the uninterrupted march, and
    an in-memory save_state / restore_state retry of steps 2-3 as well.

    Break: the snapshot read from bytes perturbed (every float array of it
    x (1 + 2**-40) in place, 9 to 21 arrays) before restore_state: fails in
    all eight cases at step 2, the power off by 6e-13 to 2.3e-12 and the
    flux by 1e-13 to 6e-12 -- caught only because the comparison is bit for
    bit."""
    ref = lab.reference(name)
    check_restored(ref, *restored_march(lab, name, ref.blob))


# ---- the lower-level diffusion driver (garnet.time_march's stepper) -----------------------
def driver_march(lab, drop_to=False):
    from garnet.diffusion_stepper import DiffusionDriverStepper
    host = lab.reference("diffusion").stepper
    driver = DiffusionDriverStepper(host.solver, host.options)
    driver.initialize(WIDTHS[0])

    def go(i):
        if drop_to:
            driver.advance(WIDTHS[i])
        else:
            driver.advance(WIDTHS[i], to=TARGETS[i])
        return (float(driver.time), float(driver.power),
                flux_numpy(driver._march.flux()))

    states = [go(0)]
    memory = driver.save_state()
    states += [go(1), go(2)]
    driver.restore_state(memory)
    retry = [go(1), go(2)]
    return driver, states, retry


def test_diffusion_driver_stepper(lab):
    """DiffusionDriverStepper: a MarchDriver with the exact-target advance;
    advance(dt, to=t) lands on t bit for bit; an in-memory retry of steps
    2-3 is bit-identical.

    Break: DiffusionDriverStepper.advance wrapped to drop ``to`` (the step
    ends at time + dt): the test fails on the times."""
    driver, states, retry = driver_march(lab)
    assert isinstance(driver, P.MarchDriver)
    assert P.takes_exact_target(driver) and driver.exact_targets is True
    assert not isinstance(driver, P.TransientStepper)        # no flux: not a host's stepper
    assert [s[0] for s in states] == list(TARGETS)
    ok, why = same_states(states[1:], retry)
    assert ok, why


@pytest.mark.parametrize("name", [n for n in NAMES if CASES[n]["cls"] != "DiffusionTransientStepper"
                                  and n != "sp3-window"])
def test_transport_steppers_are_march_drivers(lab, name):
    """The transport steppers are what garnet.time_march drives directly.
    (No break of its own: the isinstance mechanism is broken in
    test_transient_and_checkpointable_protocols and
    test_negative_controls_of_isinstance.)"""
    assert isinstance(lab.reference(name).stepper, P.MarchDriver)


# ---- the engines behind the steppers ----------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_engine_protocols(lab, name):
    """The transient solver, the t = 0 eigen result and the transient result
    of every case conform; the 2D/1D t = 0 result is an EigenPair whose
    report fields are forwarded from ``.raw`` (which is an EigenReport).
    (No break of its own: an EigenPair missing ``converged`` is refused in
    test_negative_controls_of_isinstance.)"""
    ref = lab.reference(name)
    stepper = ref.stepper
    inner = getattr(stepper, "inner", stepper)
    assert isinstance(inner.solver, P.TransientSolver)
    assert isinstance(ref.result, P.TransientResultLike)
    steady = ref.result.steady
    assert isinstance(steady, P.EigenPair)
    report = steady.raw if CASES[name]["method"] == "sn-2d1d" else steady
    assert isinstance(report, P.EigenReport)
    if CASES[name]["method"] == "diffusion":
        assert isinstance(lab.model("cart2d")._eigen_solver("diffusion", "cpu"), P.EigenSolver)
    elif CASES[name]["method"] in ("sp3", "sdp1"):
        assert isinstance(lab.model("cart2d")._eigen_solver(CASES[name]["method"], "cpu"),
                          P.EigenSolver)
    else:
        assert isinstance(inner._eng, P.EigenSolver)
