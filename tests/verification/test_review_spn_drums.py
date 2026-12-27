"""SP_N/SDP_N transients, steppers and quasi-static runs on drum cores
(review 2026-12-15, section 1 item 1).

Until 2026-12-16 every SP_N/SDP_N transient, stepper and quasi-static run
refused a volume mix (``mix_material``/``mix_weight``), i.e. every
HexLattice with control drums, although the steady SP_N solvers take it. The
model now hands ``problem_at`` (two arrays, or four with the mix) to the
SP_N/SDP_N transient, whose stepper builds its Fields with the mix
(``garnet.spn_stepper.problem_arrays``).

The core: a 2-group hex lattice (pitch 10 cm, refine 2), fuel disk, reflector
ring with six drums (absorber arc 90 deg between r 3.5 and 4.5 cm), drums at
30 deg; 36 cells carry the mix. Drums turned in to 0 deg: static step
-0.85 $ in SP3 (k 0.851716 -> 0.847723).

Each check was seen to fail on purpose (2026-12-16; the broken variants are
the ``test_broken_*`` cases, which assert the failure):

* null transient: the step fields built without the mix (the eigen state
  with it) swing between -1.8 and 0.91 (max |P - 1| 2.8) against the
  tolerance 1e-7;
* k0: the mix dropped from problem_at gives k0 0.870773 against the steady
  0.851716 (1,900 pcm);
* drum insertion: the stepper's operator cache compared only the materials
  and the map (as before 2026-12-16), so the rotated drum was never seen:
  P(0.1 s) = 1 - 4e-9 against 0.5762 (quasi-static 0.5762);
* a two-array ``at`` without the model's mix (no default in
  _model_transport.transient_solver, measured by hand, not a test case):
  k0 0.870773.
"""

import numpy as np
import pytest

import garnet.spn_stepper as spn_stepper
import garnet.transient as transient_module
from garnet import (PWR_TWO_GROUP, HexLattice, Kinetics, Material, Model, QuasiStatic,
                    TimeControl)

REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
SITES = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def _lattice(angle):
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in SITES:
        lattice.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, angle)
    return lattice


@pytest.fixture(scope="module")
def drums():
    """The core at 30 deg and the same lattice turned in to 0 deg."""
    out = _lattice(30.0).build().set_kinetics(KIN)
    turned = _lattice(0.0).build()
    assert out.mix_material is not None and (out.mix_material >= 0).sum() == 36
    assert np.array_equal(out.material_map, turned.material_map)
    return out, turned


def _fresh_copies(core):
    """at(t) with NEW mix arrays at every call: the stepper rebuilds its
    fields every step, so the null run checks the rebuild path too."""
    mats, cells = core.materials, core.material_map
    mix, weight = core.mix_material, core.mix_weight
    return lambda t: (mats, cells, mix.copy(), weight.copy())


def _insertion(core, turned):
    """at(t): the drums at 30 deg at t = 0, turned in to 0 deg after."""
    mats, cells = core.materials, core.material_map
    start = (mats, cells, core.mix_material, core.mix_weight)
    end = (mats, cells, turned.mix_material, turned.mix_weight)
    return lambda t: start if t <= 0.0 else end


def _null(core, method, at=None):
    result = core.transient(0.02, 0.005, method=method, at=at, steady_kwargs=TIGHT,
                            tol_step=1e-10)
    return result, core.steady(method, **TIGHT).k_eff


# ------------------------------------------------------------ null transients, k0
@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_null_transient_on_a_drum_core_stays_at_one(drums, method):
    """P = 1 to 1e-7 (measured 4.9e-9 sp3, 9.4e-10 sdp2; every order sp1-sp7,
    sdp1-sdp3 within 1e-8, 2026-12-16), k0 the steady SP_N k of the mixed
    core exactly, on the model's own problem and with a fresh mix array at
    every step."""
    core, _ = drums
    for at in (None, _fresh_copies(core)):
        result, k = _null(core, method, at)
        assert np.abs(np.asarray(result.power) - 1.0).max() < 1e-7
        assert float(result.k0) == pytest.approx(k, abs=1e-12)
        assert result.method == method


def test_null_transient_on_a_drum_prism_and_a_mixed_cartesian_model(drums):
    """Prisms (3 layers; 2.1e-12) and Model.from_grid with a mix (3.9e-10)."""
    prism = _lattice(30.0).extrude(40.0, 3, boundary="vacuum").build().set_kinetics(KIN)
    base = (Model(size=(80.0, 80.0), cells=(16, 16)).fill(REFL)
            .add_box(PWR_TWO_GROUP, x=(10.0, 70.0), y=(10.0, 70.0)).set_boundary("vacuum"))
    mix, weight = np.full(base.grid.shape, -1), np.zeros(base.grid.shape)
    mix[6:9, 6:9], weight[6:9, 6:9] = 2, 0.3
    cart = Model.from_grid(base.grid, base.materials + [ABS], base._map, bc="vacuum",
                           mix_material=mix, mix_weight=weight, kinetics=KIN)
    for model in (prism, cart):
        result, k = _null(model, "sp3")
        assert np.abs(np.asarray(result.power) - 1.0).max() < 1e-7
        assert float(result.k0) == pytest.approx(k, abs=1e-12)


def test_a_two_array_at_keeps_the_model_mix(drums):
    """at(t) of two arrays keeps the model's mix, as diffusion does."""
    core, _ = drums
    mats, cells = core.materials, core.material_map
    result, k = _null(core, "sp3", lambda t: (mats, cells))
    assert float(result.k0) == pytest.approx(k, abs=1e-12)


def test_boundary_factors_in_problem_at_are_refused(drums):
    """A fifth entry (diffusion's bcf) used to be dropped silently."""
    core, _ = drums
    spec = (core.materials, core.material_map, core.mix_material, core.mix_weight)
    with pytest.raises(NotImplementedError, match="bcf"):
        core.transient(0.01, 0.005, method="sp3", at=lambda t: spec + ({"x": 1.0},))


# ------------------------------------------------------------ a drum rotation
def test_drum_insertion_full_quasi_static_and_stepper_agree(drums):
    """Drums turned in at t = 0+ (-0.85 $ static step). Full SP3 transient
    (dt 5 ms) against quasi-static SP3 (dt 2.5 ms, shape every 10 ms) at
    0.1 s: 0.576204 against 0.576158 (8e-5; full dt 10 / 5 / 2.5 ms:
    0.5762045 / 0.5762040 / 0.5762039). Prompt-jump estimate from the two
    steady k: beta/(beta - rho) = 0.540 (diffusion run: 0.549, its k is
    1,400 pcm lower). The model stepper (sp3, 10 steps of 10 ms) equals the
    transient at the same widths bit for bit. 2026-12-16."""
    core, turned = drums
    at = _insertion(core, turned)
    full = core.transient(0.1, 0.005, method="sp3", at=at, steady_kwargs=TIGHT,
                          tol_step=1e-9)
    qs = core.transient(0.1, 0.0025, method="sp3", at=at, steady_kwargs=TIGHT,
                        time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)))
    p_full, p_qs = float(np.asarray(full.power)[-1]), float(np.asarray(qs.power)[-1])
    assert qs.method == "sp3"
    assert abs(p_full - p_qs) < 1e-3 * p_qs
    k_in = core.steady("sp3", **TIGHT).k_eff
    k_out = turned.set_kinetics(KIN).steady("sp3", **TIGHT).k_eff
    rho = 1.0 / k_in - 1.0 / k_out
    assert rho < -0.5 * 0.0065                          # a sizeable negative step
    jump = 0.0065 / (0.0065 - rho)
    assert abs(p_full - jump) < 0.15 * jump

    coarse = core.transient(0.1, 0.01, method="sp3", at=at, steady_kwargs=TIGHT,
                            tol_step=1e-9)
    stepper = core.stepper(0.1, 0.01, at=at, method="sp3", steady_kwargs=TIGHT,
                           tol_step=1e-9)
    powers = [1.0]
    for _ in range(10):
        stepper.advance(0.01)
        powers.append(stepper.power)
    np.testing.assert_array_equal(np.asarray(powers), np.asarray(coarse.power))
    assert powers[-1] < 0.7


# ------------------------------------------------------------ broken on purpose
def _no_mix_fields(xp, grid, materials, material_map, dtype, active, **kwargs):
    kwargs.pop("mix_material", None)
    kwargs.pop("mix_weight", None)
    return _MASKED_FIELDS(xp, grid, materials, material_map, dtype, active, **kwargs)


_MASKED_FIELDS = transient_module._masked_fields
_PROBLEM_ARRAYS = spn_stepper.problem_arrays


def _materials_only_sync(self, prob, dt, n, scheme):
    """The operator cache before 2026-12-16: the materials and map only."""
    prob = _PROBLEM_ARRAYS(prob)
    if prob[0] is not self._ops_prob[0] or prob[1] is not self._ops_prob[1]:
        mats, cells, mix, weight = prob
        self._fields = _MASKED_FIELDS(self.xp, self.solver.grid, mats, cells,
                                      self.solver.dtype, self.solver.active,
                                      mix_material=mix, mix_weight=weight)
        self._ops_prob = prob
        self._build(dt, n, scheme)
    elif self._ops_key != (dt, scheme.a0(n)):
        self._build(dt, n, scheme)


def test_broken_step_fields_without_the_mix_drift(drums, monkeypatch):
    """Without the mix in the step fields the null transient is a large
    reactivity step: the power drifts off 1 by more than 0.1, or (since the
    non-positive step refusal, rb-0/rb-2, 2026-12-27; fulltest3) the first
    step converges to a negative fission source (-1.8 at 5 ms) and is
    refused. Either way the break is seen."""
    monkeypatch.setattr(transient_module, "_masked_fields", _no_mix_fields)
    core, _ = drums
    try:
        result, _ = _null(core, "sp3", _fresh_copies(core))
    except transient_module.StepNotConverged as exc:
        assert "non-physical fission source" in str(exc)
        return
    assert np.abs(np.asarray(result.power) - 1.0).max() > 0.1


def test_broken_mix_dropped_from_problem_at_moves_k0(drums, monkeypatch):
    monkeypatch.setattr(spn_stepper, "problem_arrays",
                        lambda spec: _PROBLEM_ARRAYS(spec)[:2] + (None, None))
    core, _ = drums
    result, k = _null(core, "sp3")
    assert abs(float(result.k0) - k) > 0.01


def test_broken_operator_cache_misses_the_rotation(drums, monkeypatch):
    monkeypatch.setattr(spn_stepper.SDPNTransientStepper, "_sync", _materials_only_sync)
    core, turned = drums
    full = core.transient(0.1, 0.01, method="sp3", at=_insertion(core, turned),
                          steady_kwargs=TIGHT, tol_step=1e-9)
    assert abs(float(np.asarray(full.power)[-1]) - 1.0) < 1e-6
